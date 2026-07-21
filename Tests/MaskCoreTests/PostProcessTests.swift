import Foundation
import Testing

@testable import MaskCore
@testable import MaskData

@Suite("PanguStep")
struct PanguStepTests {

    @Test("CJK 與英數之間補空格")
    func basicSpacing() {
        #expect(PanguStep.spaced("我用MacBook Pro跑MLX") == "我用 MacBook Pro 跑 MLX")
        #expect(PanguStep.spaced("版本2更新") == "版本 2 更新")
        #expect(PanguStep.spaced("café很好喝") == "café 很好喝")
    }

    @Test("已有空格不重複、標點不動")
    func idempotent() {
        let spaced = "我用 MacBook Pro 跑 MLX"
        #expect(PanguStep.spaced(spaced) == spaced)
        #expect(PanguStep.spaced("你好，world！") == "你好，world！")  // 全形標點相鄰不加
        #expect(PanguStep.spaced("純中文不變") == "純中文不變")
        #expect(PanguStep.spaced("pure English 123") == "pure English 123")
        #expect(PanguStep.spaced("") == "")
    }
}

@Suite("OpenCCStep")
struct OpenCCStepTests {

    @Test("s2twp：簡體轉正體＋台灣用語")
    func s2twp() throws {
        let step = OpenCCStep()
        #expect(try step.process("让我找一下软件") == "讓我找一下軟體")
        #expect(try step.process("网络很卡") == "網路很卡")
        #expect(try step.process("这是一个用户体验访谈") == "這是一個使用者體驗訪談")
    }

    @Test("t2s：正體轉簡體")
    func t2s() throws {
        let step = OpenCCStep(direction: .traditionalToSimplified)
        #expect(try step.process("讓我找一下") == "让我找一下")
    }
}

@Suite("PostProcessRegistry")
struct PostProcessRegistryTests {

    @Test("parseChain：預設、none、逗號清單")
    func parseChain() {
        #expect(PostProcessRegistry.parseChain(nil) == PostProcessRegistry.defaultChain)
        #expect(PostProcessRegistry.parseChain("") == PostProcessRegistry.defaultChain)
        #expect(PostProcessRegistry.parseChain("none") == [])
        #expect(
            PostProcessRegistry.parseChain("opencc_s2twp, pangu") == ["opencc_s2twp", "pangu"])
    }

    @Test("未知 step id 被忽略")
    func unknownStep() {
        let steps = PostProcessRegistry.steps(for: ["pangu", "no_such_step"])
        #expect(steps.count == 1)
        #expect(steps[0].id == "pangu")
    }

    @Test("streamingSteps：快速步驟保留、LLM 步驟排除")
    func streamingFilter() async {
        let steps = PostProcessRegistry.streamingSteps(
            for: ["opencc_s2twp", "pangu", "fm_format"])
        #expect(steps.map(\.id) == ["opencc_s2twp", "pangu"])

        let output = await PostProcessRegistry.apply(steps, to: "我们用MLX做软件")
        #expect(output == "我們用 MLX 做軟體")
    }
}

@Suite("後處理 pipeline 整合")
struct PostprocessPipelineTests {

    /// 回傳簡體＋中英相鄰文字的假引擎（含 partial 事件，模擬轉錄途中逐段輸出）。
    private struct SimplifiedMockEngine: TranscriptionEngine {
        func transcribe(
            audioURL: URL, durationSeconds: Double, options: TranscriptionOptions
        ) -> AsyncThrowingStream<EngineEvent, Error> {
            AsyncThrowingStream { continuation in
                let segments = [
                    MossSegment(start: 0, end: 1, speakerLabel: "S01", text: "我们用MLX做软件"),
                    MossSegment(start: 1, end: 2, speakerLabel: "S02", text: "网络需要优化"),
                ]
                continuation.yield(.partial(segments: [segments[0]]))
                continuation.yield(.partial(segments: [segments[1]]))
                continuation.yield(
                    .finished(TranscriptionResult(segments: segments, fullText: "")))
                continuation.finish()
            }
        }
    }

    @Test("轉錄後自動套用預設 chain：s2twp＋pangu")
    func autoChainOnTranscribe() async throws {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mask-pp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)

        let services = MaskServices(
            database: try AppDatabase.inMemory(),
            engine: SimplifiedMockEngine(),
            dataDirectory: temp)
        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 0.5)

        let stream = await services.events.subscribe()
        let (jobId, _) = try await services.orchestrator.enqueueTranscription(fileURL: source)

        var transcriptId: String?
        var partialTexts: [String] = []
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            switch event {
            case .partialSegments(_, let segments):
                partialTexts.append(contentsOf: segments.map(\.text))
            case .completed(_, _, let tid):
                transcriptId = tid
                break loop
            case .failed(_, let message):
                Issue.record("不應失敗：\(message)")
                break loop
            default: continue
            }
        }

        // 轉錄途中的逐段顯示就已套用快速 chain（正體＋盤古之白）
        #expect(partialTexts == ["我們用 MLX 做軟體", "網路需要最佳化"])

        let tid = try #require(transcriptId)
        let segments = try await services.transcripts.segments(transcriptId: tid)
        #expect(segments[0].textRaw == "我们用MLX做软件")
        #expect(segments[0].textProcessed == "我們用 MLX 做軟體")
        #expect(segments[1].textProcessed == "網路需要最佳化")  // twp：優化→最佳化
        #expect(segments[0].displayText == "我們用 MLX 做軟體")

        // transcript 記錄了 chain
        let transcript = try await services.transcripts.fetchTranscript(id: tid)
        #expect(transcript?.postprocessChain?.contains("opencc_s2twp") == true)
    }

    @Test("enqueuePostprocess 重跑不同 chain；空 chain 清除")
    func rerunAndClear() async throws {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mask-pp2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)

        let services = MaskServices(
            database: try AppDatabase.inMemory(),
            engine: SimplifiedMockEngine(),
            dataDirectory: temp)
        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 0.5)

        let stream = await services.events.subscribe()
        // 跳過自動後處理
        let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, chain: [])

        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break loop }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop
            }
        }

        var recording = try await services.recordings.fetch(id: recordingId)
        var segments = try await services.transcripts.segments(
            transcriptId: recording!.activeTranscriptId!)
        #expect(segments[0].textProcessed == nil)

        // 重跑 pangu-only chain
        let stream2 = await services.events.subscribe()
        let ppJobId = try await services.orchestrator.enqueuePostprocess(
            recordingId: recordingId, chain: ["pangu"])
        loop2: for await event in stream2 {
            guard event.jobId == ppJobId else { continue }
            if case .completed = event { break loop2 }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop2
            }
        }

        recording = try await services.recordings.fetch(id: recordingId)
        segments = try await services.transcripts.segments(
            transcriptId: recording!.activeTranscriptId!)
        #expect(segments[0].textProcessed == "我们用 MLX 做软件")  // 只加空格、未轉繁

        // 空 chain 清除
        let stream3 = await services.events.subscribe()
        let clearJobId = try await services.orchestrator.enqueuePostprocess(
            recordingId: recordingId, chain: [])
        loop3: for await event in stream3 {
            guard event.jobId == clearJobId else { continue }
            if case .completed = event { break loop3 }
            if case .failed = event { break loop3 }
        }
        segments = try await services.transcripts.segments(
            transcriptId: recording!.activeTranscriptId!)
        #expect(segments[0].textProcessed == nil)
    }
}
