import Foundation
import Synchronization
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

/// 記錄呼叫的 mock 引擎：map 回傳固定短筆記、reduce 回傳固定摘要。
private final class RecordingSummaryEngine: SummaryEngine, Sendable {
    let engineName = "mock"
    let isAvailable: Bool
    let preferredInputCharacterLimit: Int
    private let callsBox = Mutex<[(instructions: String, inputLength: Int)]>([])

    init(isAvailable: Bool = true, preferredInputCharacterLimit: Int = 1600) {
        self.isAvailable = isAvailable
        self.preferredInputCharacterLimit = preferredInputCharacterLimit
    }

    func generate(instructions: String, input: String) async throws -> String {
        callsBox.withLock { $0.append((instructions, input.count)) }
        if instructions == SummaryTemplate.mapInstructions {
            return "- 甲：重點（原長 \(input.count)）"
        }
        return "# 摘要\n\n## 重點\n- 完成"
    }

    var calls: [(instructions: String, inputLength: Int)] {
        callsBox.withLock { $0 }
    }
    var mapCallCount: Int {
        calls.filter { $0.instructions == SummaryTemplate.mapInstructions }.count
    }
    var reduceCallCount: Int {
        calls.filter { $0.instructions != SummaryTemplate.mapInstructions }.count
    }
}

private func makeSegments(count: Int, textLength: Int) -> [SegmentRecord] {
    (0..<count).map { index in
        SegmentRecord(
            id: "s\(index)", transcriptId: "t", idx: index,
            startTime: Double(index * 5), endTime: Double(index * 5 + 4),
            textRaw: String(repeating: "話", count: textLength),
            localSpeakerLabel: index % 2 == 0 ? "S01" : "S02")
    }
}

@Suite("Summarizer", .timeLimit(.minutes(1)))
struct SummarizerTests {

    @Test("短逐字稿：跳過 map、單次 reduce")
    func shortTranscript() async throws {
        let engine = RecordingSummaryEngine()
        let summarizer = Summarizer(engine: engine)
        let output = try await summarizer.summarize(
            template: .tldr,
            segments: makeSegments(count: 5, textLength: 20),
            speakerNames: [:],
            title: "短會議")
        #expect(output.contains("重點"))
        #expect(engine.mapCallCount == 0)
        #expect(engine.reduceCallCount == 1)
        // reduce 輸入含標題
        #expect(engine.calls.last!.inputLength > "短會議".count)
    }

    @Test("長逐字稿：切塊 map 後 reduce，塊長不超過上限")
    func longTranscript() async throws {
        let engine = RecordingSummaryEngine()
        let summarizer = Summarizer(engine: engine, chunkCharacterLimit: 600)
        let progressBox = Mutex<[Double]>([])
        _ = try await summarizer.summarize(
            template: .meetingMinutes,
            segments: makeSegments(count: 40, textLength: 60),
            speakerNames: [:],
            title: "長會議",
            progress: { fraction, _ in progressBox.withLock { $0.append(fraction) } })
        let progressReports = progressBox.withLock { $0 }

        #expect(engine.mapCallCount >= 4)
        #expect(engine.reduceCallCount == 1)
        // 每個 map 輸入都在上限附近以內（行不拆，允許單行超長的邊界）
        for call in engine.calls where call.instructions == SummaryTemplate.mapInstructions {
            #expect(call.inputLength <= 700)
        }
        #expect(!progressReports.isEmpty)
        #expect(progressReports.allSatisfy { $0 >= 0 && $0 <= 1 })
    }

    @Test("語者名替換進逐字稿行")
    func speakerNamesInjected() {
        var segments = makeSegments(count: 2, textLength: 5)
        segments[0].clusterId = "c1"
        let lines = Summarizer.transcriptLines(
            segments: segments, speakerNames: ["c1": "王小明"])
        #expect(lines[0].contains("王小明："))
        #expect(lines[1].contains("S02："))
        #expect(lines[0].hasPrefix("[0:00]"))
    }

    @Test("指紋：內容變動即改變")
    func fingerprint() {
        let a = makeSegments(count: 3, textLength: 10)
        var b = a
        b[1].textCurrent = "改過的字"
        b[1].textCurrentIsEdited = true
        let fpA = Summarizer.fingerprint(transcriptId: "t", segments: a)
        let fpB = Summarizer.fingerprint(transcriptId: "t", segments: b)
        #expect(fpA != fpB)
        #expect(fpA == Summarizer.fingerprint(transcriptId: "t", segments: a))
    }

    @Test("大 context 引擎：塊大小跟隨引擎宣告、中長逐字稿單次直出")
    func engineDrivenChunkSize() async throws {
        // 40 段×60 字 ≈ 3000+ 字元：小引擎（1600）要切塊，大引擎（12000）單次直出
        let segments = makeSegments(count: 40, textLength: 60)

        let bigEngine = RecordingSummaryEngine(preferredInputCharacterLimit: 12_000)
        let bigSummarizer = Summarizer(engine: bigEngine)
        #expect(bigSummarizer.chunkCharacterLimit == 12_000)
        _ = try await bigSummarizer.summarize(
            template: .tldr, segments: segments, speakerNames: [:], title: "中長會議")
        #expect(bigEngine.mapCallCount == 0, "大 context 應整篇直出、跳過 map")
        #expect(bigEngine.reduceCallCount == 1)

        let smallEngine = RecordingSummaryEngine()
        _ = try await Summarizer(engine: smallEngine).summarize(
            template: .tldr, segments: segments, speakerNames: [:], title: "中長會議")
        #expect(smallEngine.mapCallCount >= 2, "小 context 應走 map-reduce")
    }

    @Test("reduce 串流：onStream 收到含思考的逐塊文字、回傳值已剝除")
    func streamingReduceStripsThinking() async throws {
        /// 自訂串流：先吐思考再吐答案。
        final class ThinkingEngine: SummaryEngine, Sendable {
            let engineName = "think-mock"
            let isAvailable = true
            func generate(instructions: String, input: String) async throws -> String {
                "- 筆記"
            }
            func generateStream(
                instructions: String, input: String, thinking: Bool
            ) -> AsyncThrowingStream<String, Error> {
                AsyncThrowingStream { continuation in
                    #expect(thinking)
                    for chunk in ["<think>", "先想一下重點", "</think>", "# 摘要\n", "- 完成"] {
                        continuation.yield(chunk)
                    }
                    continuation.finish()
                }
            }
        }

        let streamedBox = Mutex<String>("")
        let output = try await Summarizer(engine: ThinkingEngine()).summarize(
            template: .tldr,
            segments: makeSegments(count: 3, textLength: 10),
            speakerNames: [:],
            title: "t",
            onStream: { chunk in streamedBox.withLock { $0 += chunk } })

        // UI 看得到思考、存檔內容沒有思考
        let streamed = streamedBox.withLock { $0 }
        #expect(streamed.contains("<think>先想一下重點</think>"))
        #expect(output == "# 摘要\n- 完成")
        #expect(!output.contains("think"))
    }

    @Test("stripThinking：完整、多段與隱式開頭")
    func stripThinking() {
        #expect(Summarizer.stripThinking("<think>abc</think>答案") == "答案")
        #expect(Summarizer.stripThinking("答案沒思考") == "答案沒思考")
        #expect(
            Summarizer.stripThinking("<think>a</think>中<think>b</think>後") == "中後")
        // 隱式開頭（模板把 <think> 放在 prompt 裡，如 Bonsai-27B）
        #expect(
            Summarizer.stripThinking("Here's a thinking process...</think>\n## 答案")
                == "## 答案")
    }

    @Test("引擎不可用 → 明確錯誤")
    func unavailableEngine() async {
        let summarizer = Summarizer(engine: RecordingSummaryEngine(isAvailable: false))
        await #expect(throws: MilkTranscribeError.self) {
            _ = try await summarizer.summarize(
                template: .tldr,
                segments: makeSegments(count: 3, textLength: 10),
                speakerNames: [:],
                title: "x")
        }
    }
}

@Suite("摘要 pipeline 整合", .timeLimit(.minutes(1)))
struct SummarizeJobTests {

    private struct QuickBackend: TranscriptionBackend {
        let location: ComputeLocation = .local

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
                let midpoint = chunk.durationSeconds / 2
                continuation.yield(
                    .finished(
                        TranscriptionResult(
                            segments: [
                                MossSegment(
                                    start: 0, end: midpoint,
                                    speakerLabel: "S01", text: "我們決定下週上線"),
                                MossSegment(
                                    start: midpoint, end: chunk.durationSeconds,
                                    speakerLabel: "S02", text: "好，我來準備部署"),
                            ],
                            fullText: "",
                            modelId: "milk-transcribe-tests/transcriber@abc123")))
                continuation.finish()
            }
        }
    }

    @Test("重複 enqueue 去重＋重啟清理殭屍任務")
    func dedupeAndRecovery() async throws {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-dedupe-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)

        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: QuickBackend(),
            summaryEngine: RecordingSummaryEngine(),
            dataDirectory: temp)
        let wav = temp.appendingPathComponent("in.wav")
        try makeTestWav(at: wav, seconds: 0.5)

        let stream = await services.events.subscribe()
        let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
            fileURL: wav, chain: [])
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break loop }
            if case .failed = event { break loop }
        }

        // 連按三次「生成」→ 同一個任務
        let first = try await services.orchestrator.enqueueSummarize(
            recordingId: recordingId, template: .tldr)
        let second = try await services.orchestrator.enqueueSummarize(
            recordingId: recordingId, template: .tldr)
        #expect(first == second)
        // 不同模板是不同任務
        let other = try await services.orchestrator.enqueueSummarize(
            recordingId: recordingId, template: .meetingMinutes)
        #expect(other != first)

        // 模擬上個 session 留下的殭屍任務 → recover 標記失敗
        let zombie = JobRecord(
            kind: .postprocess, recordingId: recordingId, state: .postprocessing)
        try await services.jobs.insert(zombie)
        // （等佇列中的任務跑完，避免 recover 誤殺進行中任務的測試噪音）
        while let unfinished = try? await services.jobs.unfinished(),
            unfinished.contains(where: { $0.id == first || $0.id == other })
        {
            try await Task.sleep(for: .milliseconds(20))
        }
        await services.orchestrator.recoverInterruptedJobs()
        let recovered = try await services.jobs.fetch(id: zombie.id)
        #expect(recovered?.state == .failed)
        #expect(recovered?.error?.contains("重新啟動") == true)
    }

    @Test("summarize job：生成、落地、指紋、覆蓋")
    func endToEnd() async throws {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-sum-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)

        let engine = RecordingSummaryEngine()
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: QuickBackend(),
            summaryEngine: engine,
            dataDirectory: temp)
        let wav = temp.appendingPathComponent("in.wav")
        try makeTestWav(at: wav, seconds: 0.5)

        // 轉錄
        let stream = await services.events.subscribe()
        let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
            fileURL: wav, chain: [])
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break loop }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop
            }
        }

        // 生成摘要
        let stream2 = await services.events.subscribe()
        let summarizeJobId = try await services.orchestrator.enqueueSummarize(
            recordingId: recordingId, template: .meetingMinutes)
        loop2: for await event in stream2 {
            guard event.jobId == summarizeJobId else { continue }
            if case .completed = event { break loop2 }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop2
            }
        }

        let saved = try await services.summaries.fetch(
            recordingId: recordingId, template: SummaryTemplate.meetingMinutes.rawValue)
        #expect(saved?.content.contains("摘要") == true)
        #expect(saved?.engine == "mock")
        #expect(saved?.transcriptFingerprint.isEmpty == false)

        // 重新生成：覆蓋而非累積
        let stream3 = await services.events.subscribe()
        let again = try await services.orchestrator.enqueueSummarize(
            recordingId: recordingId, template: .meetingMinutes)
        loop3: for await event in stream3 {
            guard event.jobId == again else { continue }
            if case .completed = event { break loop3 }
            if case .failed = event { break loop3 }
        }
        let all = try await services.summaries.list(recordingId: recordingId)
        #expect(all.count == 1)
    }
}
