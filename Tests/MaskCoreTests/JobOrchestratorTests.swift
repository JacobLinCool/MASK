import Foundation
import Testing

@testable import MaskCore
@testable import MaskData

/// 假引擎：不碰 GPU，驗證 orchestrator 的狀態機、事件流與落地。
struct MockEngine: TranscriptionEngine {
    var shouldFail = false

    func transcribe(
        audioURL: URL, durationSeconds: Double, options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            if shouldFail {
                continuation.finish(throwing: MaskError.engineReturnedNoResult)
                return
            }
            continuation.yield(.progress(fraction: 0.5, detail: "mock"))
            let segments = [
                MossSegment(start: 0.0, end: 1.2, speakerLabel: "S01", text: "你好，開始訪談"),
                MossSegment(start: 1.2, end: 2.0, speakerLabel: "S02", text: "好的沒問題"),
            ]
            continuation.yield(.partial(segments: segments))
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments,
                        fullText: "你好，開始訪談 好的沒問題",
                        language: "zh",
                        stats: EngineStats(totalTokens: 42)
                    )))
            continuation.finish()
        }
    }
}

/// 假引擎：記下收到的 `options.prompt`，用來驗證 orchestrator 有把場景 hotword 注入。
final class PromptCapturingEngine: TranscriptionEngine, @unchecked Sendable {
    private let lock = NSLock()
    private var _prompt: String?

    var capturedPrompt: String? {
        lock.lock()
        defer { lock.unlock() }
        return _prompt
    }

    func transcribe(
        audioURL: URL, durationSeconds: Double, options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        lock.lock()
        _prompt = options.prompt
        lock.unlock()
        return AsyncThrowingStream { continuation in
            let segments = [
                MossSegment(start: 0.0, end: 1.0, speakerLabel: "S01", text: "測試")
            ]
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments, fullText: "測試", language: "zh",
                        stats: EngineStats(totalTokens: 1))))
            continuation.finish()
        }
    }
}

@Suite("JobOrchestrator")
struct JobOrchestratorTests {

    private func makeEnvironment(engine: any TranscriptionEngine) throws -> (
        services: MaskServices, temp: URL
    ) {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mask-orch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        let database = try AppDatabase.inMemory()
        let services = MaskServices(database: database, engine: engine, dataDirectory: temp)
        return (services, temp)
    }

    @Test("完整流程：queued→decoding→transcribing→done，資料落地")
    func fullPipeline() async throws {
        let (services, temp) = try makeEnvironment(engine: MockEngine())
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
            guard event.jobId == jobId else { continue }
            switch event {
            case .stateChanged(_, let state, _): states.append(state)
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
        #expect(recording?.storedAudioPath != nil)
        #expect(recording?.peaksPath != nil)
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

    @Test("引擎失敗 → job failed＋事件")
    func engineFailure() async throws {
        let (services, temp) = try makeEnvironment(engine: MockEngine(shouldFail: true))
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

    @Test("來源檔不存在 → enqueue 直接丟錯")
    func missingFile() async throws {
        let (services, temp) = try makeEnvironment(engine: MockEngine())
        defer { try? FileManager.default.removeItem(at: temp) }

        await #expect(throws: MaskError.self) {
            _ = try await services.orchestrator.enqueueTranscription(
                fileURL: temp.appendingPathComponent("ghost.wav"))
        }
    }

    @Test("場景 hotword 詞彙表被注入到 engine 的 options.prompt")
    func hotwordInjection() async throws {
        let engine = PromptCapturingEngine()
        let (services, temp) = try makeEnvironment(engine: engine)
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

        let prompt = try #require(engine.capturedPrompt, "orchestrator 應把 hotword prompt 注入")
        #expect(prompt.contains("Hotwords:"))
        #expect(prompt.contains("易用性評估"))
        #expect(prompt.contains("京都"))
    }

    @Test("沒有詞彙的場景 → 不注入 prompt（維持模型預設）")
    func noHotwordNoPrompt() async throws {
        let engine = PromptCapturingEngine()
        let (services, temp) = try makeEnvironment(engine: engine)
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

        #expect(engine.capturedPrompt == nil)
    }
}
