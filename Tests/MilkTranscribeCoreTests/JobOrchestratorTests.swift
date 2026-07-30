import Foundation
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

/// 假後端：不碰 GPU，驗證 orchestrator 的狀態機、事件流與落地。
struct MockBackend: TranscriptionBackend {
    let location: ComputeLocation = .local
    var shouldFail = false

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: true,
            modelId: "milk-transcribe-tests/transcriber@abc123",
            needsDownload: false)
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            if shouldFail {
                continuation.finish(throwing: MilkTranscribeError.engineReturnedNoResult)
                return
            }
            continuation.yield(.progress(fraction: 0.5, detail: "mock"))
            let midpoint = chunk.durationSeconds / 2
            let segments = [
                MossSegment(start: 0, end: midpoint, speakerLabel: "S01", text: "你好，開始訪談"),
                MossSegment(
                    start: midpoint, end: chunk.durationSeconds,
                    speakerLabel: "S02", text: "好的沒問題"),
            ]
            continuation.yield(.partial(segments: segments))
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments,
                        fullText: "你好，開始訪談 好的沒問題",
                        language: "zh",
                        stats: EngineStats(totalTokens: 42),
                        modelId: "milk-transcribe-tests/transcriber@abc123"
                    )))
            continuation.finish()
        }
    }
}

/// 假後端：記下收到的 `options.prompt`，用來驗證 orchestrator 有把場景 hotword 注入。
final class PromptCapturingBackend: TranscriptionBackend, @unchecked Sendable {
    let location: ComputeLocation = .local
    private let lock = NSLock()
    private var _prompt: String?

    var capturedPrompt: String? {
        lock.lock()
        defer { lock.unlock() }
        return _prompt
    }

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: true,
            modelId: "milk-transcribe-tests/transcriber@abc123",
            needsDownload: false)
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        lock.lock()
        _prompt = options.prompt
        lock.unlock()
        return AsyncThrowingStream { continuation in
            let segments = [
                MossSegment(
                    start: 0, end: chunk.durationSeconds,
                    speakerLabel: "S01", text: "測試")
            ]
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments, fullText: "測試", language: "zh",
                        stats: EngineStats(totalTokens: 1),
                        modelId: "milk-transcribe-tests/transcriber@abc123")))
            continuation.finish()
        }
    }
}

@Suite("JobOrchestrator", .timeLimit(.minutes(1)))
struct JobOrchestratorTests {

    private func makeEnvironment(backend: any TranscriptionBackend) throws -> (
        services: MilkTranscribeServices, temp: URL
    ) {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-orch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        let database = try AppDatabase.inMemory()
        let services = MilkTranscribeServices(
            database: database,
            transcriptionBackend: backend,
            dataDirectory: temp)
        return (services, temp)
    }

    @Test("完整流程：queued→decoding→transcribing→done，資料落地")
    func fullPipeline() async throws {
        let (services, temp) = try makeEnvironment(backend: MockBackend())
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)

        let stream = await services.events.subscribe()
        let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, title: "測試錄音")

        var states: [JobRecord.State] = []
        var sawPartial = false
        var transcriptId: String?
        loop: for await event in stream {
            guard event.concerns(jobId: jobId) else { continue }
            switch event {
            case .stateChanged(_, let state, _): states.append(state)
            case .partialSegmentsReset:
                break
            case .partialSegments(_, let segments):
                sawPartial = true
                #expect(segments.count == 2)
            case .completed(_, let rid, let tid):
                #expect(rid == recordingId)
                transcriptId = tid
                break loop
            case .failed(_, let message):
                Issue.record("不應失敗：\(message)")
                break loop
            // 溢位時 partial preview 沒有 DB 可回查，只能丟掉手上的 preview 重新累積。
            case .resync:
                sawPartial = false
            case .progress, .summaryToken: continue
            }
        }

        #expect(states.contains(.decoding))
        #expect(states.contains(.transcribing))
        #expect(states.contains(.done))
        #expect(sawPartial)

        // job 終態
        let job = try await services.jobs.fetch(id: jobId)
        #expect(job?.state == .done)
        #expect(job?.progress == 1.0)
        #expect(job?.finishedAt != nil)

        // recording 更新（音訊副本、時長、active transcript）
        let recording = try await services.recordings.fetch(id: recordingId)
        #expect(recording?.title == "測試錄音")
        #expect(
            FileManager.default.fileExists(
                atPath: services.managedAudio.audioURL(for: recordingId).path))
        #expect(
            FileManager.default.fileExists(
                atPath: services.managedAudio.peaksURL(for: recordingId).path))
        #expect(abs((recording?.durationSeconds ?? 0) - 1.0) < 0.02)
        #expect(recording?.activeTranscriptId == transcriptId)

        // segments 落地（charCount 已預算）
        let tid = try #require(transcriptId)
        let segments = try await services.transcripts.segments(transcriptId: tid)
        #expect(segments.count == 2)
        #expect(segments[0].idx == 0)
        #expect(segments[0].localSpeakerLabel == "S01")
        #expect(segments[0].textRaw == "你好，開始訪談")
        #expect(segments[0].charCount == 6)
        #expect(segments[1].localSpeakerLabel == "S02")

        // 統計
        let overview = try await services.stats.overview()
        #expect(overview.recordingCount == 1)
        #expect(overview.totalCharCount == segments.map(\.charCount).reduce(0, +))
    }

    /// 後處理的 chain 只存在於記憶體佇列時，任何「事後重建」（重試、重開 app）
    /// 都只能從 kind 猜——而「清除後處理」的空 chain 會被猜成預設 chain，
    /// 語意剛好相反。chain 必須落地在 payload。
    @Test("後處理 job 把 chain 存進 payload，空 chain 也要如實保存")
    func postprocessChainPersisted() async throws {
        let (services, temp) = try makeEnvironment(backend: MockBackend())
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 0.5)
        let (transcribeJobId, recordingId) = try await services.orchestrator
            .enqueueTranscription(fileURL: source, chain: [])
        _ = try await services.orchestrator.waitUntilFinished(jobId: transcribeJobId)

        // 具名 chain 原樣保存
        let applyId = try await services.orchestrator.enqueuePostprocess(
            recordingId: recordingId, chain: ["opencc_s2twp", "pangu"])
        let applyJob = try #require(try await services.jobs.fetch(id: applyId))
        let applyPayload = try JSONDecoder().decode(
            PostprocessJobPayload.self,
            from: Data(try #require(applyJob.payload).utf8))
        #expect(applyPayload.chain == ["opencc_s2twp", "pangu"])
        #expect(applyPayload.sourceArtifactId == nil)

        // 空 chain（＝清除後處理結果）不能被還原成預設 chain
        let clearId = try await services.orchestrator.enqueuePostprocess(
            recordingId: recordingId, chain: [])
        let clearJob = try #require(try await services.jobs.fetch(id: clearId))
        let clearPayload = try JSONDecoder().decode(
            PostprocessJobPayload.self,
            from: Data(try #require(clearJob.payload).utf8))
        #expect(clearPayload.chain.isEmpty)
    }

    @Test("引擎失敗 → job failed＋事件")
    func engineFailure() async throws {
        let (services, temp) = try makeEnvironment(
            backend: MockBackend(shouldFail: true))
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 0.5)

        let stream = await services.events.subscribe()
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(fileURL: source)

        var failedMessage: String?
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            switch event {
            case .failed(_, let message):
                failedMessage = message
                break loop
            case .completed:
                Issue.record("不應完成")
                break loop
            default: continue
            }
        }

        #expect(failedMessage != nil)
        let job = try await services.jobs.fetch(id: jobId)
        #expect(job?.state == .failed)
        #expect(job?.error != nil)
    }

    @Test("waitUntilFinished 收到 canceled 終態後立即回傳")
    func waitUntilFinishedReturnsCanceledJob() async throws {
        let (services, temp) = try makeEnvironment(backend: MockBackend())
        defer { try? FileManager.default.removeItem(at: temp) }

        let job = JobRecord(kind: .export)
        try await services.jobs.insert(job)
        let waiter = Task {
            try await services.orchestrator.waitUntilFinished(jobId: job.id)
        }

        await Task.yield()
        try await services.jobs.updateState(id: job.id, state: .canceled)
        await services.events.publish(
            .stateChanged(jobId: job.id, state: .canceled, stage: nil))

        let finished = try await waiter.value
        #expect(finished.state == .canceled)
        #expect(finished.finishedAt != nil)
    }

    @Test("啟動恢復只處理 session cutoff 以前的未完成任務")
    func recoveryHonorsSessionCutoff() async throws {
        let (services, temp) = try makeEnvironment(backend: MockBackend())
        defer { try? FileManager.default.removeItem(at: temp) }

        let cutoff = Date()
        let stale = JobRecord(
            kind: .identify,
            state: .identifying,
            createdAt: cutoff.addingTimeInterval(-1))
        let currentSession = JobRecord(
            kind: .identify,
            state: .queued,
            createdAt: cutoff.addingTimeInterval(1))
        try await services.jobs.insert(stale)
        try await services.jobs.insert(currentSession)

        await services.orchestrator.recoverInterruptedJobs(
            createdBefore: cutoff)

        #expect(try await services.jobs.fetch(id: stale.id)?.state == .failed)
        #expect(
            try await services.jobs.fetch(id: currentSession.id)?.state
                == .queued)
    }

    @Test("來源檔不存在 → enqueue 直接丟錯")
    func missingFile() async throws {
        let (services, temp) = try makeEnvironment(backend: MockBackend())
        defer { try? FileManager.default.removeItem(at: temp) }

        await #expect(throws: MilkTranscribeError.self) {
            _ = try await services.orchestrator.enqueueTranscription(
                fileURL: temp.appendingPathComponent("ghost.wav"))
        }
    }

    @Test("場景 hotword 詞彙表被注入到 engine 的 options.prompt")
    func hotwordInjection() async throws {
        let backend = PromptCapturingBackend()
        let (services, temp) = try makeEnvironment(backend: backend)
        defer { try? FileManager.default.removeItem(at: temp) }

        let scene = CollectionRecord(name: "工作")
        try await services.collections.insert(scene)
        try await services.vocabulary.add(collectionId: scene.id, term: "易用性評估")
        try await services.vocabulary.add(collectionId: scene.id, term: "京都", pinned: true)

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)

        let stream = await services.events.subscribe()
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, title: "測試", collectionId: scene.id)
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            switch event {
            case .completed: break loop
            case .failed(_, let message):
                Issue.record("不應失敗：\(message)")
                break loop
            default: continue
            }
        }

        let prompt = try #require(
            backend.capturedPrompt, "orchestrator 應把 hotword prompt 注入")
        #expect(prompt.contains("Hotwords:"))
        #expect(prompt.contains("易用性評估"))
        #expect(prompt.contains("京都"))
    }

    @Test("沒有詞彙的場景 → 不注入 prompt（維持模型預設）")
    func noHotwordNoPrompt() async throws {
        let backend = PromptCapturingBackend()
        let (services, temp) = try makeEnvironment(backend: backend)
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)

        let stream = await services.events.subscribe()
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, title: "測試")
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            switch event {
            case .completed: break loop
            case .failed(_, let message):
                Issue.record("不應失敗：\(message)")
                break loop
            default: continue
            }
        }

        #expect(backend.capturedPrompt == nil)
    }
}
