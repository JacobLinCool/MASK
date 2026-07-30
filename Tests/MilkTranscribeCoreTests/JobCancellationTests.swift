import Foundation
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

/// 記錄「後端真的被呼叫了幾次」——取消的時序只能靠觀察真實狀態，不能靠固定 sleep。
private actor HangGate {
    private var startedCount = 0

    func markStarted() { startedCount += 1 }
    func started() -> Int { startedCount }
}

/// 卡住的後端：`options.prompt` 是哨兵值時無限等待，只有取消才出得來。
///
/// 這是「取消到底有沒有真的落地」的唯一誠實測法——用會立刻回傳的 mock 測取消，
/// 測到的其實是「job 剛好在取消前就跑完了」。
/// 用 prompt 當開關（而不是「第一個 chunk」之類的計數）是為了讓「誰會卡住」由測試
/// **明確指定**：計數式開關在「第一個 job 根本沒走到後端」時會把卡住的責任轉嫁給
/// 下一個 job，測試就會因為自己的 fixture 而掛住。
private struct HangingBackend: TranscriptionBackend {
    static let hangSentinel = "MILK_TRANSCRIBE_TEST_HANG"
    let location: ComputeLocation = .local
    let gate: HangGate

    /// `applyingHotwords` 只在 `prompt == nil` 時才注入，所以哨兵值一定活到後端。
    static var hangingOptions: TranscriptionOptions {
        TranscriptionOptions(prompt: hangSentinel)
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
        let shouldHang = options.prompt == Self.hangSentinel
        return AsyncThrowingStream { continuation in
            let task = Task {
                await gate.markStarted()
                if shouldHang {
                    // 醒不來的等待；離開的唯一途徑是被取消。
                    try? await Task.sleep(for: .seconds(3600))
                    continuation.finish(throwing: CancellationError())
                    return
                }
                let segments = [
                    MossSegment(
                        start: 0, end: chunk.durationSeconds,
                        speakerLabel: "S01", text: "沒被卡住的 job")
                ]
                continuation.yield(
                    .finished(
                        TranscriptionResult(
                            segments: segments,
                            fullText: "沒被卡住的 job",
                            modelId: "milk-transcribe-tests/transcriber@abc123")))
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

/// 直接丟出指定錯誤的後端——用來驗證終態分類，而不是驗證取消本身。
private struct ThrowingBackend: TranscriptionBackend {
    let location: ComputeLocation = .local
    let error: any Error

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
        AsyncThrowingStream { $0.finish(throwing: error) }
    }
}

@Suite("任務取消", .serialized, .timeLimit(.minutes(1)))
struct JobCancellationTests {

    private func makeEnvironment(
        backend: any TranscriptionBackend
    ) throws -> (services: MilkTranscribeServices, temp: URL) {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-cancel-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: temp, withIntermediateDirectories: true)
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: backend,
            dataDirectory: temp)
        return (services, temp)
    }

    /// 輪詢直到條件成立。取消的時序問題只能靠觀察真實狀態，不能靠固定 sleep。
    @discardableResult
    private func poll(
        _ description: Comment,
        timeout: Duration = .seconds(20),
        _ condition: @Sendable () async throws -> Bool
    ) async throws -> Bool {
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: timeout)
        while clock.now < deadline {
            if try await condition() { return true }
            try await Task.sleep(for: .milliseconds(10))
        }
        Issue.record("輪詢逾時：\(description)")
        return false
    }

    @Test("執行中的 job 可以被取消：終態為 canceled、error 保持 nil")
    func cancelRunningJob() async throws {
        let gate = HangGate()
        let (services, temp) = try makeEnvironment(
            backend: HangingBackend(gate: gate))
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, options: HangingBackend.hangingOptions, chain: [])
        try await poll("job 應該真的開始跑（卡在後端裡）") {
            await gate.started() > 0
        }

        // 停止鈕拿得到 jobId。
        let active = try await services.activeJob(
            recordingId: try #require(
                try await services.jobs.fetch(id: jobId)?.recordingId))
        #expect(active?.id == jobId)

        let outcome = try await services.cancelJob(id: jobId)
        #expect(
            outcome == .cancellationRequested,
            "執行中的 job 只能送出取消請求；終態由那個 task 自己寫")

        let finished = try await services.orchestrator.waitUntilFinished(jobId: jobId)
        #expect(finished.state == .canceled)
        #expect(
            finished.error == nil,
            "取消不是錯誤——寫進 error 會在 UI 上變成紅字假錯誤")
        #expect(finished.finishedAt != nil)
        #expect(try await services.jobs.fetch(id: jobId)?.state == .canceled)
    }

    @Test("取消的終態必須自己寫進 DB，不能靠 waitUntilFinished 幫忙補")
    func cancellationPersistsTerminalStateWithoutAWaiter() async throws {
        let gate = HangGate()
        let (services, temp) = try makeEnvironment(
            backend: HangingBackend(gate: gate))
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, options: HangingBackend.hangingOptions, chain: [])
        try await poll("job 應該真的開始跑") { await gate.started() > 0 }
        try await services.cancelJob(id: jobId)

        // 這裡刻意**不**呼叫 waitUntilFinished：它在 bus/DB 分歧時會當場補寫，
        // 剛好把「終態根本沒寫進去」這個 bug 蓋掉。真實路徑都沒有那個補寫者——
        // App 只訂閱事件，agent 走的是 `poll GET /v1/jobs/{id}`。
        // 終態寫入是在**已被取消的 task** 裡執行的，而 GRDB 的非同步存取遵守
        // task cancellation：不做成不可取消，這一列會永遠停在非終態。
        try await poll("取消的 job 必須自己收斂成終態") {
            try await services.job(id: jobId)?.state.isTerminal == true
        }
        let job = try #require(try await services.job(id: jobId))
        #expect(job.state == .canceled)
        #expect(job.error == nil)
        #expect(job.finishedAt != nil)
        #expect(
            try await services.unfinishedJobs().contains { $0.id == jobId } == false,
            "沒收斂的 job 會一直出現在未完成清單裡，下次開機還會被誤標成 failed")
    }

    @Test("取消釋放 lane：同 lane 排隊中的下一個 job 跑得起來")
    func cancelReleasesLane() async throws {
        let gate = HangGate()
        let (services, temp) = try makeEnvironment(
            backend: HangingBackend(gate: gate))
        defer { try? FileManager.default.removeItem(at: temp) }

        let first = temp.appendingPathComponent("first.wav")
        let second = temp.appendingPathComponent("second.wav")
        try makeTestWav(at: first, seconds: 1.0)
        try makeTestWav(at: second, seconds: 1.0)

        let (blockedJobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: first, options: HangingBackend.hangingOptions, chain: [])
        try await poll("第一個 job 應該佔住 localCompute lane") {
            await gate.started() > 0
        }
        // 不同錄音，但 localCompute lane 容量是 1 → 只能排隊。
        let (queuedJobId, queuedRecordingId) =
            try await services.orchestrator.enqueueTranscription(
                fileURL: second, chain: [])
        #expect(try await services.jobs.fetch(id: queuedJobId)?.state == .queued)

        try await services.cancelJob(id: blockedJobId)
        _ = try await services.orchestrator.waitUntilFinished(jobId: blockedJobId)

        // lane 必須是在 task 真的收斂完之後才放掉——放早了，新 job 會在舊 job
        // 還握著 GPU 狀態時搶進同一條 lane。
        let finished = try await services.orchestrator.waitUntilFinished(
            jobId: queuedJobId)
        #expect(finished.state == .done, "取消沒有釋放 lane → 這裡會永遠等不到終態")
        let recording = try await services.recordings.fetch(id: queuedRecordingId)
        let transcriptId = try #require(recording?.activeTranscriptId)
        #expect(
            try await services.transcripts.segments(transcriptId: transcriptId)
                .isEmpty == false)
    }

    @Test("dispatch 空窗期取消：enqueue 之後立刻取消也不會漏掉")
    func cancelImmediatelyAfterEnqueue() async throws {
        let gate = HangGate()
        let (services, temp) = try makeEnvironment(
            backend: HangingBackend(gate: gate))
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, options: HangingBackend.hangingOptions, chain: [])

        // 不 yield：這裡打的正是「已 active、但 handle 還沒記下來」的空窗。
        let outcome = try await services.cancelJob(id: jobId)
        #expect(
            outcome == .canceled || outcome == .cancellationRequested,
            "空窗期的取消不得靜默失效（回 notFound 但 job 照跑）")

        let finished = try await services.orchestrator.waitUntilFinished(jobId: jobId)
        #expect(finished.state.isTerminal)
        #expect(finished.state == .canceled)

        // lane 沒洩漏：後面的 job 仍跑得起來。
        let next = temp.appendingPathComponent("next.wav")
        try makeTestWav(at: next, seconds: 1.0)
        let (nextJobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: next, chain: [])
        #expect(
            try await services.orchestrator.waitUntilFinished(jobId: nextJobId).state
                == .done)
    }

    @Test("排隊中的 job 取消後立刻是終態；重複取消回 alreadyFinished")
    func cancelQueuedJob() async throws {
        let gate = HangGate()
        let (services, temp) = try makeEnvironment(
            backend: HangingBackend(gate: gate))
        defer { try? FileManager.default.removeItem(at: temp) }

        let first = temp.appendingPathComponent("first.wav")
        let second = temp.appendingPathComponent("second.wav")
        try makeTestWav(at: first, seconds: 1.0)
        try makeTestWav(at: second, seconds: 1.0)
        let (blockedJobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: first, options: HangingBackend.hangingOptions, chain: [])
        try await poll("第一個 job 應該佔住 lane") { await gate.started() > 0 }
        let (queuedJobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: second, chain: [])

        #expect(try await services.cancelJob(id: queuedJobId) == .canceled)
        let canceled = try #require(try await services.jobs.fetch(id: queuedJobId))
        #expect(canceled.state == .canceled)
        #expect(canceled.error == nil)
        #expect(try await services.cancelJob(id: queuedJobId) == .alreadyFinished)
        #expect(try await services.cancelJob(id: "no-such-job") == .notFound)

        try await services.cancelJob(id: blockedJobId)
        _ = try await services.orchestrator.waitUntilFinished(jobId: blockedJobId)
    }

    @Test("job.error 永遠不會是字面的 CancellationError")
    func cancellationErrorNeverReachesTheUser() async throws {
        let (services, temp) = try makeEnvironment(
            backend: ThrowingBackend(error: CancellationError()))
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, chain: [])
        let finished = try await services.orchestrator.waitUntilFinished(jobId: jobId)

        let message = finished.error ?? ""
        #expect(
            !message.contains("CancellationError"),
            "使用者看到 Swift 型別名代表 describe() 漏接了這條路")
        #expect(message == String(localized: "已取消"))
    }

    @Test("URLError.cancelled 是連線問題，不得被誤判成使用者取消")
    func remoteDisconnectIsNotUserCancellation() async throws {
        let (services, temp) = try makeEnvironment(
            backend: ThrowingBackend(error: URLError(.cancelled)))
        defer { try? FileManager.default.removeItem(at: temp) }

        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 1.0)
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, chain: [])
        let finished = try await services.orchestrator.waitUntilFinished(jobId: jobId)

        #expect(
            finished.state == .failed,
            """
            伺服器切斷連線被記成「使用者取消」→ 使用者按不到重試、也看不到真正的錯誤。\
            終態分類必須用 Task.isCancelled，不能用 `catch is CancellationError`。
            """)
        #expect(finished.error != nil)
    }

    @Test("waitUntilFinished 的不變式：DB 落後時仍回傳終態 record")
    func waitUntilFinishedAlwaysReturnsTerminalRecord() async throws {
        let gate = HangGate()
        let (services, temp) = try makeEnvironment(
            backend: HangingBackend(gate: gate))
        defer { try? FileManager.default.removeItem(at: temp) }

        // DB 停在 running，只有 bus 說 failed——這是持久化故障時的分歧。
        let job = JobRecord(kind: .export, state: .transcribing)
        try await services.jobs.insert(job)
        let waiter = Task {
            try await services.orchestrator.waitUntilFinished(jobId: job.id)
        }
        // 訂閱發生在 waiter 自己的 task 裡；`await Task.yield()` 不保證它已經跑到
        // subscribe()，事件會整批掉、waiter 永久掛住（而 `await task.value` 不吃
        // cancellation，連 .timeLimit 都救不回來）。輪詢訂閱數才是確定性的同步點。
        try await poll("waiter 應該已經訂閱 bus") {
            await services.events.subscriberCount > 0
        }
        await services.events.publish(
            .failed(jobId: job.id, message: "引擎爆炸"))
        try await poll("waiter 應該已經把分歧補寫回 DB") {
            try await services.job(id: job.id)?.state.isTerminal == true
        }

        let finished = try await waiter.value
        #expect(finished.state.isTerminal)
        #expect(finished.state == .failed)
        #expect(finished.error == "引擎爆炸")
        // 分歧一律往 bus 的版本修：DB 應該已被當場補寫。
        #expect(try await services.jobs.fetch(id: job.id)?.state == .failed)
    }
}

@Suite("JobEventBus 溢位", .timeLimit(.minutes(1)))
struct JobEventBusOverflowTests {

    @Test("訂閱者 buffer 溢位後會先收到 .resync，之後的事件照常送達")
    func overflowEmitsResync() async throws {
        let bus = JobEventBus()
        let stream = await bus.subscribe()

        // buffer 是 bufferingNewest(256)：發超過上限且完全不消費，必定丟事件。
        for index in 0..<400 {
            await bus.publish(
                .progress(jobId: "job", fraction: Double(index) / 400, detail: nil))
        }
        await bus.publish(.completed(jobId: "job", recordingId: "r", transcriptId: "t"))

        var sawResync = false
        var sawCompletedAfterResync = false
        for await event in stream {
            switch event {
            case .resync:
                sawResync = true
            case .completed:
                sawCompletedAfterResync = sawResync
            default:
                continue
            }
            if sawCompletedAfterResync { break }
        }
        #expect(sawResync, "丟了事件卻不說 → 訂閱者永遠不知道自己漏了什麼")
        #expect(sawCompletedAfterResync, "resync 之後的事件必須照常送達")
    }

    @Test(".resync 對每個 concerns(jobId:) 都成立——溢位時無從得知丟掉的是誰的")
    func resyncConcernsEverySubscriber() async throws {
        #expect(JobEvent.resync.jobId == nil)
        #expect(JobEvent.resync.concerns(jobId: "any"))
        #expect(
            JobEvent.progress(jobId: "a", fraction: 0.5, detail: nil)
                .concerns(jobId: "a"))
        #expect(
            !JobEvent.progress(jobId: "a", fraction: 0.5, detail: nil)
                .concerns(jobId: "b"))
    }
}
