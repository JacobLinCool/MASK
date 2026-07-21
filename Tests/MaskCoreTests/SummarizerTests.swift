import Foundation
import Synchronization
import Testing

@testable import MaskCore
@testable import MaskData

/// 記錄呼叫的 mock 引擎：map 回傳固定短筆記、reduce 回傳固定摘要。
private final class RecordingSummaryEngine: SummaryEngine, Sendable {
    let engineName = "mock"
    let isAvailable: Bool
    private let callsBox = Mutex<[(instructions: String, inputLength: Int)]>([])

    init(isAvailable: Bool = true) {
        self.isAvailable = isAvailable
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

@Suite("Summarizer")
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
        b[1].textEdited = "改過的字"
        let fpA = Summarizer.fingerprint(transcriptId: "t", segments: a)
        let fpB = Summarizer.fingerprint(transcriptId: "t", segments: b)
        #expect(fpA != fpB)
        #expect(fpA == Summarizer.fingerprint(transcriptId: "t", segments: a))
    }

    @Test("引擎不可用 → 明確錯誤")
    func unavailableEngine() async {
        let summarizer = Summarizer(engine: RecordingSummaryEngine(isAvailable: false))
        await #expect(throws: MaskError.self) {
            _ = try await summarizer.summarize(
                template: .tldr,
                segments: makeSegments(count: 3, textLength: 10),
                speakerNames: [:],
                title: "x")
        }
    }
}

@Suite("摘要 pipeline 整合")
struct SummarizeJobTests {

    private struct QuickEngine: TranscriptionEngine {
        func transcribe(
            audioURL: URL, durationSeconds: Double, options: TranscriptionOptions
        ) -> AsyncThrowingStream<EngineEvent, Error> {
            AsyncThrowingStream { continuation in
                continuation.yield(
                    .finished(
                        TranscriptionResult(
                            segments: [
                                MossSegment(start: 0, end: 2, speakerLabel: "S01", text: "我們決定下週上線"),
                                MossSegment(start: 2, end: 4, speakerLabel: "S02", text: "好，我來準備部署"),
                            ], fullText: "")))
                continuation.finish()
            }
        }
    }

    @Test("summarize job：生成、落地、指紋、覆蓋")
    func endToEnd() async throws {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mask-sum-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)

        let engine = RecordingSummaryEngine()
        let services = MaskServices(
            database: try AppDatabase.inMemory(),
            engine: QuickEngine(),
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
