import Foundation
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

/// 簡體輸出的假後端：轉正體是看得見的變化，可以用文字本身分辨
/// 「人工的」與「這次跑出來的機器結果」。
private struct SimplifiedTextBackend: TranscriptionBackend {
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
            let segments = [
                MossSegment(
                    start: 0, end: midpoint,
                    speakerLabel: "S01", text: "我们用软件"),
                MossSegment(
                    start: midpoint, end: chunk.durationSeconds,
                    speakerLabel: "S02", text: "网络需要优化"),
            ]
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments,
                        fullText: "",
                        modelId: "milk-transcribe-tests/transcriber@abc123")))
            continuation.finish()
        }
    }
}

@Suite("文字層 manualOverride", .serialized, .timeLimit(.minutes(1)))
struct ManualOverrideTextTests {

    private struct Fixture {
        var services: MilkTranscribeServices
        var temp: URL
        var recordingId: String
        var transcriptId: String
        var segmentIds: [String]
    }

    /// 轉錄一段簡體逐字稿（不跑後處理），回傳可直接編修的 fixture。
    private func makeFixture() async throws -> Fixture {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-text-override-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: temp, withIntermediateDirectories: true)
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: SimplifiedTextBackend(),
            dataDirectory: temp)
        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 0.5)

        let (jobId, recordingId) = try await services.orchestrator
            .enqueueTranscription(fileURL: source, chain: [])
        _ = try await services.orchestrator.waitUntilFinished(jobId: jobId)
        let recording = try #require(try await services.recordings.fetch(id: recordingId))
        let transcriptId = try #require(recording.activeTranscriptId)
        let segments = try await services.transcripts.segments(transcriptId: transcriptId)
        return Fixture(
            services: services,
            temp: temp,
            recordingId: recordingId,
            transcriptId: transcriptId,
            segmentIds: segments.map(\.id))
    }

    private func runPostprocess(
        _ fixture: Fixture,
        chain: [String],
        sourceArtifactId: String? = nil,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws -> String {
        let jobId = try await fixture.services.runPostprocess(
            recordingId: fixture.recordingId,
            chain: chain,
            sourceArtifactId: sourceArtifactId,
            manualOverride: manualOverride)
        let finished = try await fixture.services.orchestrator.waitUntilFinished(
            jobId: jobId)
        if finished.state == .failed {
            Issue.record(Comment(rawValue: finished.error ?? "postprocess failed"))
        }
        return jobId
    }

    private func segments(_ fixture: Fixture) async throws -> [SegmentRecord] {
        try await fixture.services.transcripts.segments(
            transcriptId: fixture.transcriptId)
    }

    @Test("preserve：人工編修過的句子跑完自動後處理仍是人工文字")
    func postprocessPreservesHumanEdit() async throws {
        let fixture = try await makeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.temp) }

        try await fixture.services.setSegmentText(
            segmentId: fixture.segmentIds[0], text: "我親手打的字")
        _ = try await runPostprocess(fixture, chain: ["opencc_s2twp"])

        let after = try await segments(fixture)
        #expect(
            after[0].textCurrent == "我親手打的字",
            "隱含的自動流程覆寫了人工編修——這正是這次改動要消滅的東西")
        #expect(after[0].textCurrentIsEdited)
        #expect(after[0].displayText == "我親手打的字")
        // 沒被人工碰過的句子照常吃到自動結果。
        #expect(after[1].textCurrent == "網路需要最佳化")
        #expect(!after[1].textCurrentIsEdited)
    }

    @Test("preserve：還原人工編修拿到的是這次的機器文字，不是未轉正體的 textRaw")
    func undoAfterPreservingPostprocessLandsOnFreshMachineText() async throws {
        let fixture = try await makeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.temp) }

        try await fixture.services.setSegmentText(
            segmentId: fixture.segmentIds[0], text: "我親手打的字")
        _ = try await runPostprocess(fixture, chain: ["opencc_s2twp"])

        // 還原：預期落在「這次 run 產出的純機器版本」，不是 root 的簡體原文。
        try await fixture.services.setSegmentText(
            segmentId: fixture.segmentIds[0], text: nil)
        let restored = try await segments(fixture)
        #expect(
            restored[0].textCurrent == "我們用軟體",
            "把 overlay 折進 step 的輸出 → 還原會一路走回 root，簡體字跑回來")
        #expect(!restored[0].textCurrentIsEdited)
        #expect(restored[0].textRaw == "我们用软件")
    }

    @Test("preserve：「回到原始轉錄」保留人工編修")
    func clearingPostprocessKeepsHumanEdit() async throws {
        let fixture = try await makeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.temp) }

        _ = try await runPostprocess(fixture, chain: ["opencc_s2twp"])
        try await fixture.services.setSegmentText(
            segmentId: fixture.segmentIds[0], text: "我親手打的字")

        // 空 chain＝回到原始轉錄。preserve 時它是「原始轉錄＋保留我的編修」。
        _ = try await runPostprocess(fixture, chain: [])
        let after = try await segments(fixture)
        #expect(after[0].textCurrent == "我親手打的字")
        #expect(after[0].textCurrentIsEdited)
        #expect(after[1].textCurrent == "网络需要优化", "其餘句子回到未處理的原文")
    }

    @Test("overwrite：人工文字被覆寫，但仍可從處理歷程切回")
    func postprocessOverwriteIsRecoverableFromLineage() async throws {
        let fixture = try await makeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.temp) }

        try await fixture.services.setSegmentText(
            segmentId: fixture.segmentIds[0], text: "我親手打的字")
        let humanArtifactId = try #require(
            try await fixture.services.activeArtifactId(
                transcriptId: fixture.transcriptId))
        let footprint = try await fixture.services.manualFootprint(
            recordingId: fixture.recordingId)
        #expect(footprint.editedSegmentCount == 1, "確認對話框的數字要講真話")
        #expect(footprint.hasTextEdits)

        _ = try await runPostprocess(
            fixture, chain: ["opencc_s2twp"], manualOverride: .overwrite)

        var after = try await segments(fixture)
        #expect(after[0].textCurrent == "我們用軟體", "使用者明示確認過的重跑必須真的生效")
        #expect(!after[0].textCurrentIsEdited)

        // 這是原則 (1) 對使用者的承諾：捨棄的版本仍在處理歷程裡，隨時可以切回。
        let lineage = try await fixture.services.textArtifacts(
            transcriptId: fixture.transcriptId)
        #expect(lineage.contains { $0.id == humanArtifactId && $0.kind == .humanEdit })
        try await fixture.services.selectTextArtifact(
            transcriptId: fixture.transcriptId, artifactId: humanArtifactId)
        after = try await segments(fixture)
        #expect(after[0].textCurrent == "我親手打的字")
        #expect(after[0].textCurrentIsEdited)

        // 救回之後不變式 T0 重新成立：下一次 preserve 的重跑會再次保留它。
        _ = try await runPostprocess(fixture, chain: ["opencc_s2twp"])
        after = try await segments(fixture)
        #expect(after[0].textCurrent == "我親手打的字")
        #expect(after[0].textCurrentIsEdited)
    }

    // MARK: - policy 必須落盤（斷言 DB 欄位，不是斷言呼叫）

    @Test("enqueuePostprocess 不傳參數時，run 的 manualOverride 落盤為 preserve")
    func defaultPostprocessRunIsPreserve() async throws {
        let fixture = try await makeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.temp) }

        let jobId = try await runPostprocess(fixture, chain: ["pangu"])
        let run = try #require(
            try await fixture.services.artifacts
                .runs(transcriptId: fixture.transcriptId)
                .first { $0.jobId == jobId })
        #expect(run.manualOverride == .preserve)
        #expect(run.baseActiveArtifactId != nil)

        let overwriteJobId = try await runPostprocess(
            fixture, chain: ["pangu"], manualOverride: .overwrite)
        let overwriteRun = try #require(
            try await fixture.services.artifacts
                .runs(transcriptId: fixture.transcriptId)
                .first { $0.jobId == overwriteJobId })
        #expect(overwriteRun.manualOverride == .overwrite)
    }

    @Test("轉錄流程內建的後處理是 preserve")
    func inlinePostprocessDuringTranscriptionIsPreserve() async throws {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-inline-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        try FileManager.default.createDirectory(
            at: temp, withIntermediateDirectories: true)
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: SimplifiedTextBackend(),
            dataDirectory: temp)
        let source = temp.appendingPathComponent("input.wav")
        try makeTestWav(at: source, seconds: 0.5)

        // chain 非空 → 轉錄 job 內部會直接呼叫 PostProcessingPipeline.apply。
        let (jobId, recordingId) = try await services.orchestrator
            .enqueueTranscription(fileURL: source, chain: ["opencc_s2twp"])
        _ = try await services.orchestrator.waitUntilFinished(jobId: jobId)

        let recording = try #require(try await services.recordings.fetch(id: recordingId))
        let transcriptId = try #require(recording.activeTranscriptId)
        let runs = try await services.artifacts.runs(transcriptId: transcriptId)
        #expect(!runs.isEmpty)
        #expect(
            runs.allSatisfy { $0.manualOverride == .preserve },
            "轉錄流程是最常走的那條路；把它改成 overwrite 等於把原則從主幹上拿掉")
    }

    // MARK: - job payload 的跨版本相容

    @Test("舊 PostprocessJobPayload（沒有 manualOverride key）解碼成 preserve")
    func legacyPostprocessPayloadDecodesToPreserve() async throws {
        // jobs 表跨版本存活：升級前建立的 payload 沒有這個 key。用自動合成的 decoder
        // 會直接解碼失敗，讓 AppModel.retryAction 從此回傳 nil，重試按鈕靜默消失。
        let legacy = #"{"chain":["pangu"],"sourceArtifactId":null}"#
        let decoded = try JSONDecoder().decode(
            PostprocessJobPayload.self, from: Data(legacy.utf8))
        #expect(decoded.chain == ["pangu"])
        #expect(decoded.sourceArtifactId == nil)
        #expect(decoded.manualOverride == .preserve)

        // 連 sourceArtifactId 都沒有的更舊格式一樣要活著。
        let older = #"{"chain":[]}"#
        #expect(
            try JSONDecoder().decode(
                PostprocessJobPayload.self, from: Data(older.utf8)
            ).manualOverride == .preserve)

        // identify 在這次改動之前根本沒有 payload。
        #expect(
            try JSONDecoder().decode(
                IdentifyJobPayload.self, from: Data("{}".utf8)
            ).manualOverride == .preserve)

        // overwrite 的意圖必須 roundtrip 得回來，重試才重建得出同一個破壞性動作。
        let encoded = try JSONEncoder().encode(
            PostprocessJobPayload(
                chain: ["pangu"], sourceArtifactId: nil, manualOverride: .overwrite))
        #expect(
            try JSONDecoder().decode(PostprocessJobPayload.self, from: encoded)
                .manualOverride == .overwrite)

        // 未知值只在「讀舊資料」時退回安全值；HTTP 層另有 400 的規則。
        #expect(ManualOverridePolicy.lenient(nil) == .preserve)
        #expect(ManualOverridePolicy.lenient("overwirte") == .preserve)
        #expect(ManualOverridePolicy.lenient("overwrite") == .overwrite)
    }
}
