import Foundation
import Testing

@testable import MaskCore
@testable import MaskData

@Suite("CodexSummaryBridge")
struct CodexSummaryBridgeTests {
    private func fixture() async throws -> (
        bridge: CodexSummaryBridge,
        jobs: JobRepository,
        summaries: SummaryRepository,
        recording: RecordingRecord,
        transcript: TranscriptRecord
    ) {
        let database = try AppDatabase.inMemory()
        let recording = RecordingRecord(title: "產品週會", sourceType: .file)
        try await RecordingRepository(database).insert(recording)
        let transcript = TranscriptRecord(recordingId: recording.id, engine: "test")
        let segments = [
            SegmentRecord(
                transcriptId: transcript.id, idx: 0, startTime: 0, endTime: 2,
                textRaw: "我們下週發布", localSpeakerLabel: "S01"),
            SegmentRecord(
                transcriptId: transcript.id, idx: 1, startTime: 2, endTime: 4,
                textRaw: "我負責最後測試", localSpeakerLabel: "S02"),
        ]
        try await TranscriptRepository(database).insertTranscript(transcript, segments: segments)
        let bus = JobEventBus()
        return (
            CodexSummaryBridge(database: database, bus: bus),
            JobRepository(database),
            SummaryRepository(database),
            recording,
            transcript)
    }

    @Test("一次性 token 保護 context，deep link 使用官方 threads/new 格式")
    func capabilityAndDeepLink() async throws {
        let fixture = try await fixture()
        let launch = try await fixture.bridge.start(
            recordingId: fixture.recording.id, template: .meetingMinutes)

        await #expect(throws: CodexSummaryBridgeError.unauthorized) {
            _ = try await fixture.bridge.context(jobId: launch.jobId, token: "wrong")
        }
        let context = try await fixture.bridge.context(
            jobId: launch.jobId, token: launch.capabilityToken)
        #expect(context.recordingTitle == "產品週會")
        #expect(context.transcript.count == 2)
        #expect(context.transcript[0].contains("S01：我們下週發布"))

        let link = try #require(
            launch.deepLink(baseURL: URL(string: "http://127.0.0.1:27121")!))
        #expect(link.scheme == "codex")
        #expect(link.host == "threads")
        #expect(link.path == "/new")
        let prompt = try #require(
            URLComponents(url: link, resolvingAgainstBaseURL: false)?
                .queryItems?.first(where: { $0.name == "prompt" })?.value)
        #expect(prompt.contains("/v1/codex/summary-jobs/\(launch.jobId)/context"))
        #expect(prompt.contains(launch.capabilityToken))
        #expect(prompt.contains("不要回傳隱藏推理"))
    }

    @Test("進度落到 job，完成後摘要落庫且 token 立即失效")
    func progressAndCompletion() async throws {
        let fixture = try await fixture()
        let launch = try await fixture.bridge.start(
            recordingId: fixture.recording.id, template: .tldr)

        try await fixture.bridge.reportProgress(
            jobId: launch.jobId,
            token: launch.capabilityToken,
            update: CodexSummaryProgress(fraction: 0.42, detail: "整理大綱"))
        let running = try await fixture.jobs.fetch(id: launch.jobId)
        #expect(running?.state == .postprocessing)
        #expect(running?.progress == 0.42)
        #expect(running?.stage == "整理大綱")

        try await fixture.bridge.complete(
            jobId: launch.jobId,
            token: launch.capabilityToken,
            completion: CodexSummaryCompletion(content: "## 重點\n- 下週發布"))

        let done = try await fixture.jobs.fetch(id: launch.jobId)
        #expect(done?.state == .done)
        #expect(done?.progress == 1)
        let summary = try await fixture.summaries.fetch(
            recordingId: fixture.recording.id, template: SummaryTemplate.tldr.rawValue)
        #expect(summary?.engine == "Codex")
        #expect(summary?.content.contains("下週發布") == true)
        #expect(summary?.transcriptFingerprint.isEmpty == false)

        await #expect(throws: CodexSummaryBridgeError.sessionNotFound(launch.jobId)) {
            _ = try await fixture.bridge.context(
                jobId: launch.jobId, token: launch.capabilityToken)
        }
    }
}
