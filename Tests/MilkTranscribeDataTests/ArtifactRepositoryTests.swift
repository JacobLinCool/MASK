import Foundation
import Testing

@testable import MilkTranscribeData

@Suite("Text artifact lineage")
struct ArtifactRepositoryTests {
    private func fixture() async throws -> (
        database: AppDatabase,
        transcript: TranscriptRecord,
        segments: [SegmentRecord],
        artifacts: ArtifactRepository
    ) {
        let database = try AppDatabase.inMemory()
        let recording = RecordingRecord(title: "版本鏈", sourceType: .file)
        try await RecordingRepository(database).insert(recording)
        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "test",
            modelRevision: "test/transcriber@abc123")
        let segments = [
            SegmentRecord(
                transcriptId: transcript.id,
                idx: 0,
                startTime: 0,
                endTime: 1,
                textRaw: "第一段"),
            SegmentRecord(
                transcriptId: transcript.id,
                idx: 1,
                startTime: 1,
                endTime: 2,
                textRaw: "第二段"),
        ]
        try await TranscriptRepository(database).insertTranscript(
            transcript, segments: segments)
        return (database, transcript, segments, ArtifactRepository(database))
    }

    @Test("每一步保留輸出；成功前不切換，完成後可切回任一版本")
    func immutableStepsAndAtomicActivation() async throws {
        let fixture = try await fixture()
        let transcriptRepository = TranscriptRepository(fixture.database)
        let inserted = try #require(
            try await transcriptRepository.fetchTranscript(id: fixture.transcript.id))
        let rootId = try #require(inserted.rootArtifactId)
        #expect(inserted.activeArtifactId == rootId)

        let run = try await fixture.artifacts.beginRun(
            transcriptId: inserted.id,
            jobId: nil,
            sourceArtifactId: rootId,
            recipe: #"{"chain":["one","two"]}"#)
        let first = try await fixture.artifacts.beginStep(
            runId: run.id,
            ordinal: 0,
            processorId: "test.one",
            processorRevision: "1",
            executionMode: .local,
            config: nil,
            inputArtifactId: rootId)
        let firstArtifact = try await fixture.artifacts.completeSegmentStep(
            stepId: first.id,
            label: "第一步",
            segments: [
                ProcessedSegmentText(
                    segmentId: fixture.segments[0].id, text: "第一段 A"),
                ProcessedSegmentText(
                    segmentId: fixture.segments[1].id, text: "第二段 A"),
            ])

        let beforeCompletion = try await transcriptRepository.segments(
            transcriptId: inserted.id)
        #expect(beforeCompletion.map(\.textCurrent) == ["第一段", "第二段"])

        let second = try await fixture.artifacts.beginStep(
            runId: run.id,
            ordinal: 1,
            processorId: "test.two",
            processorRevision: "2",
            executionMode: .local,
            config: #"{"mode":"strict"}"#,
            inputArtifactId: firstArtifact.id)
        let secondArtifact = try await fixture.artifacts.completeSegmentStep(
            stepId: second.id,
            label: "第二步",
            modelId: "test/model@2",
            segments: [
                ProcessedSegmentText(
                    segmentId: fixture.segments[0].id, text: "第一段 B"),
                ProcessedSegmentText(
                    segmentId: fixture.segments[1].id, text: "第二段 B"),
            ])
        try await fixture.artifacts.completeRun(
            id: run.id, outputArtifactId: secondArtifact.id, activate: true)

        let active = try await transcriptRepository.fetchTranscript(id: inserted.id)
        let current = try await transcriptRepository.segments(transcriptId: inserted.id)
        #expect(active?.activeArtifactId == secondArtifact.id)
        #expect(current.map(\.textCurrent) == ["第一段 B", "第二段 B"])
        #expect(try await fixture.artifacts.artifacts(transcriptId: inserted.id).count == 3)

        try await fixture.artifacts.setActive(
            transcriptId: inserted.id, artifactId: firstArtifact.id)
        let restored = try await transcriptRepository.segments(transcriptId: inserted.id)
        #expect(restored.map(\.textCurrent) == ["第一段 A", "第二段 A"])
    }

    @Test("人工編修建立新版本，還原不會刪除舊版本")
    func humanEditAndUndoAreArtifacts() async throws {
        let fixture = try await fixture()
        let transcriptRepository = TranscriptRepository(fixture.database)
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "人工第一段")
        var current = try await transcriptRepository.segments(
            transcriptId: fixture.transcript.id)
        #expect(current[0].textCurrent == "人工第一段")
        #expect(current[0].textCurrentIsEdited)

        let editedTranscript = try #require(
            try await transcriptRepository.fetchTranscript(
                id: fixture.transcript.id))
        let editedArtifactId = try #require(editedTranscript.activeArtifactId)
        let run = try await fixture.artifacts.beginRun(
            transcriptId: fixture.transcript.id,
            jobId: nil,
            sourceArtifactId: editedArtifactId,
            recipe: #"{"chain":["automatic"]}"#)
        let step = try await fixture.artifacts.beginStep(
            runId: run.id,
            ordinal: 0,
            processorId: "automatic",
            processorRevision: "1",
            executionMode: .local,
            config: nil,
            inputArtifactId: editedArtifactId)
        let automatic = try await fixture.artifacts.completeSegmentStep(
            stepId: step.id,
            label: "自動處理",
            segments: [
                ProcessedSegmentText(
                    segmentId: fixture.segments[0].id,
                    text: "【人工第一段】"),
                ProcessedSegmentText(
                    segmentId: fixture.segments[1].id,
                    text: "【第二段】"),
            ])
        try await fixture.artifacts.completeRun(
            id: run.id, outputArtifactId: automatic.id, activate: true)

        // 機制 T1：processor 交出來的第一段被丟棄，人工文字與旗標從 input 繼承。
        current = try await transcriptRepository.segments(
            transcriptId: fixture.transcript.id)
        #expect(current[0].textCurrent == "人工第一段")
        #expect(current[0].textCurrentIsEdited)
        #expect(current[1].textCurrent == "【第二段】")
        #expect(!current[1].textCurrentIsEdited)

        // Undo must cross the automatic descendant and recover the nearest
        // genuinely non-human ancestor, not merely copy the direct parent.
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: nil)
        current = try await transcriptRepository.segments(
            transcriptId: fixture.transcript.id)
        #expect(current[0].textCurrent == "第一段")
        #expect(!current[0].textCurrentIsEdited)
        #expect(
            try await fixture.artifacts.artifacts(
                transcriptId: fixture.transcript.id
            ).map(\.kind) == [.humanEdit, .processed, .humanEdit, .transcript])
    }

    // MARK: - 共用：跑一次完整的 run（比照 PostProcessingPipeline.apply 的形狀）

    /// 從 `sourceArtifactId ?? root` 起跑一個單步 run，並在 `.preserve` 時補上 overlay step。
    ///
    /// 這裡刻意複製 `PostProcessingPipeline.apply` 的步驟順序，讓 MilkTranscribeData 層的測試
    /// 能在沒有 MilkTranscribeCore 的情況下驗證同一組不變式。
    @discardableResult
    private func runOneStep(
        _ fixture: (
            database: AppDatabase, transcript: TranscriptRecord,
            segments: [SegmentRecord], artifacts: ArtifactRepository
        ),
        manualOverride: ManualOverridePolicy = .preserve,
        sourceArtifactId: String? = nil,
        activate: Bool = true,
        processorId: String = "test.machine",
        transform: (ArtifactSegmentText) -> String = { "【\($0.text)】" }
    ) async throws -> (runId: String, outputArtifactId: String) {
        let transcripts = TranscriptRepository(fixture.database)
        let stored = try #require(
            try await transcripts.fetchTranscript(id: fixture.transcript.id))
        let sourceId = try #require(sourceArtifactId ?? stored.rootArtifactId)

        let run = try await fixture.artifacts.beginRun(
            transcriptId: stored.id,
            jobId: nil,
            sourceArtifactId: sourceId,
            recipe: #"{"chain":["machine"]}"#,
            manualOverride: manualOverride)
        let step = try await fixture.artifacts.beginStep(
            runId: run.id,
            ordinal: 0,
            processorId: processorId,
            processorRevision: "1",
            executionMode: .local,
            config: nil,
            inputArtifactId: sourceId)
        let input = try await fixture.artifacts.segmentTexts(artifactId: sourceId)
        var output = try await fixture.artifacts.completeSegmentStep(
            stepId: step.id,
            label: "機器處理",
            segments: input.map {
                ProcessedSegmentText(segmentId: $0.segmentId, text: transform($0))
            })

        let overlay = try await fixture.artifacts.manualOverlay(runId: run.id)
        if !overlay.isEmpty {
            let overlayStep = try await fixture.artifacts.beginStep(
                runId: run.id,
                ordinal: 1,
                processorId: "milk-transcribe.manual-overlay",
                processorRevision: "1",
                executionMode: .local,
                config: nil,
                inputArtifactId: output.id)
            output = try await fixture.artifacts.completeManualOverlayStep(
                stepId: overlayStep.id)
        }
        try await fixture.artifacts.completeRun(
            id: run.id, outputArtifactId: output.id, activate: activate)
        return (run.id, output.id)
    }

    // MARK: - 文字層 preserve

    @Test("preserve：預設路徑（source = root）重跑不覆寫人工編修")
    func preserveRunKeepsHumanEditOnDefaultPath() async throws {
        let fixture = try await fixture()
        let transcripts = TranscriptRepository(fixture.database)
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "人工第一段")

        // source 是 root——root 上沒有任何人工列，機制 T1 什麼都繼承不到，
        // 所以人工文字只可能來自 run 級 overlay（T2）。
        try await runOneStep(fixture)

        let current = try await transcripts.segments(transcriptId: fixture.transcript.id)
        #expect(
            current[0].textCurrent == "人工第一段",
            "拿掉 overlay step → 人工編修被靜默覆寫成「【第一段】」")
        #expect(current[0].textCurrentIsEdited)
        #expect(current[1].textCurrent == "【第二段】")
        #expect(!current[1].textCurrentIsEdited)
    }

    @Test("preserve 之後「還原」拿到的是這次跑出來的機器文字，不是 textRaw")
    func undoAfterPreserveRunLandsOnFreshMachineText() async throws {
        let fixture = try await fixture()
        let transcripts = TranscriptRepository(fixture.database)
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "人工第一段")
        try await runOneStep(fixture)

        // preserve 的 run 刻意產出兩份 artifact：M（純機器）與 O（疊上人工）。
        // 少了 M，nearestUneditedText 會一路走回 root 拿到未經處理的 textRaw。
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: nil)
        let restored = try await transcripts.segments(transcriptId: fixture.transcript.id)
        #expect(
            restored[0].textCurrent == "【第一段】",
            "把 overlay 折進 step 的輸出、省掉那份純機器 artifact → 這裡會退回 textRaw「第一段」")
        #expect(!restored[0].textCurrentIsEdited)
    }

    @Test("preserve：解析結果與輸入相同時不生第二份 artifact")
    func overlayStepIsIdempotentWhenNothingChanges() async throws {
        let fixture = try await fixture()
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "人工第一段")
        let transcripts = TranscriptRepository(fixture.database)
        let editedArtifactId = try #require(
            try await transcripts.fetchTranscript(id: fixture.transcript.id)?
                .activeArtifactId)
        let before = try await fixture.artifacts.artifacts(
            transcriptId: fixture.transcript.id
        ).count

        // 「從這版重新處理」而這版就是目前版本，且 processor 是恆等變換：
        // step 輸出已經與 overlay 疊完的結果一致，不該再多一份內容相同的 artifact。
        let result = try await runOneStep(
            fixture,
            sourceArtifactId: editedArtifactId,
            transform: { $0.text })
        let after = try await fixture.artifacts.artifacts(
            transcriptId: fixture.transcript.id)
        #expect(after.count == before + 1)
        #expect(result.outputArtifactId == after.first?.id)
        #expect(after.first?.kind == .processed)
    }

    @Test("completeSegmentStep 的人工旗標只從 lineage 推導，呼叫端傳不進來")
    func stepOutputNeverInventsHumanFlags() async throws {
        let fixture = try await fixture()
        try await runOneStep(fixture)

        let transcripts = TranscriptRepository(fixture.database)
        let activeId = try #require(
            try await transcripts.fetchTranscript(id: fixture.transcript.id)?
                .activeArtifactId)
        let rows = try await fixture.artifacts.segmentTexts(artifactId: activeId)
        #expect(rows.map(\.text) == ["【第一段】", "【第二段】"])
        #expect(
            rows.allSatisfy { !$0.isHumanEdited },
            "沒有人工編修過的 transcript 不該長出任何 isHumanEdited = 1 的列")
    }

    // MARK: - 文字層 overwrite

    @Test("overwrite：人工編修被覆寫，但舊版本仍在 lineage 且可切回")
    func overwriteReplacesHumanEditYetKeepsItRecoverable() async throws {
        let fixture = try await fixture()
        let transcripts = TranscriptRepository(fixture.database)
        let humanArtifact = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "人工第一段")

        try await runOneStep(fixture, manualOverride: .overwrite)

        // 1. 明示且已確認的動作確實覆寫了人工結果。
        var current = try await transcripts.segments(transcriptId: fixture.transcript.id)
        #expect(current[0].textCurrent == "【第一段】")
        #expect(!current[0].textCurrentIsEdited)
        #expect(current[1].textCurrent == "【第二段】")

        // 2. 但被捨棄的版本完整留在處理歷程裡——overwrite 永遠不 DELETE 任何一列。
        let lineage = try await fixture.artifacts.artifacts(
            transcriptId: fixture.transcript.id)
        #expect(lineage.contains { $0.id == humanArtifact.id && $0.kind == .humanEdit })
        #expect(
            try await fixture.artifacts.segmentTexts(artifactId: humanArtifact.id)
                .first { $0.segmentId == fixture.segments[0].id }?.text == "人工第一段")

        // 3. 從處理歷程切回去，textCurrent 與 textCurrentIsEdited 完全復原。
        try await fixture.artifacts.setActive(
            transcriptId: fixture.transcript.id, artifactId: humanArtifact.id)
        current = try await transcripts.segments(transcriptId: fixture.transcript.id)
        #expect(current[0].textCurrent == "人工第一段")
        #expect(current[0].textCurrentIsEdited)
    }

    @Test("overwrite 不留人工旗標，也不建立 overlay step")
    func overwriteLeavesNoHumanFlagBehind() async throws {
        let fixture = try await fixture()
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "人工第一段")
        let result = try await runOneStep(fixture, manualOverride: .overwrite)

        let rows = try await fixture.artifacts.segmentTexts(
            artifactId: result.outputArtifactId)
        #expect(rows.allSatisfy { !$0.isHumanEdited })
        #expect(try await fixture.artifacts.manualOverlay(runId: result.runId).isEmpty)
        #expect(
            try await fixture.artifacts.steps(runId: result.runId).count == 1,
            "overwrite 的 run 不得有 overlay step")

        // 誤呼叫 overlay step 要當場擋掉，不能靜默把人工文字疊回去。
        let stray = try await fixture.artifacts.beginRun(
            transcriptId: fixture.transcript.id,
            jobId: nil,
            sourceArtifactId: result.outputArtifactId,
            recipe: "{}",
            manualOverride: .overwrite)
        let strayStep = try await fixture.artifacts.beginStep(
            runId: stray.id,
            ordinal: 0,
            processorId: "milk-transcribe.manual-overlay",
            processorRevision: "1",
            executionMode: .local,
            config: nil,
            inputArtifactId: result.outputArtifactId)
        await #expect(
            throws: MilkTranscribeDataError.invalidPipelineWriteSet("overwrite 的 run 不得保留人工編修")
        ) {
            try await fixture.artifacts.completeManualOverlayStep(stepId: strayStep.id)
        }
    }

    // MARK: - staleness：跑到一半的人工編修不得被靜默吃掉

    @Test("run 進行中發生人工編修 → completeRun(activate: true) 拒絕啟用")
    func completeRunRejectsStaleActivation() async throws {
        let fixture = try await fixture()
        let transcripts = TranscriptRepository(fixture.database)
        let stored = try #require(
            try await transcripts.fetchTranscript(id: fixture.transcript.id))
        let rootId = try #require(stored.rootArtifactId)

        let run = try await fixture.artifacts.beginRun(
            transcriptId: stored.id,
            jobId: nil,
            sourceArtifactId: rootId,
            recipe: "{}")
        let step = try await fixture.artifacts.beginStep(
            runId: run.id,
            ordinal: 0,
            processorId: "test.slow",
            processorRevision: "1",
            executionMode: .local,
            config: nil,
            inputArtifactId: rootId)

        // 使用者在 run 跑到一半時編修了逐字稿。
        let humanArtifact = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "跑到一半改的")

        let output = try await fixture.artifacts.completeSegmentStep(
            stepId: step.id,
            label: "機器處理",
            segments: fixture.segments.map {
                ProcessedSegmentText(segmentId: $0.id, text: "【\($0.textRaw)】")
            })
        await #expect(
            throws: MilkTranscribeDataError.staleActiveArtifact(
                transcriptId: stored.id,
                expectedArtifactId: rootId,
                actualArtifactId: humanArtifact.id)
        ) {
            try await fixture.artifacts.completeRun(
                id: run.id, outputArtifactId: output.id, activate: true)
        }

        // 人工編修原封不動。
        let refreshed = try #require(
            try await transcripts.fetchTranscript(id: stored.id))
        #expect(refreshed.activeArtifactId == humanArtifact.id)
        let current = try await transcripts.segments(transcriptId: stored.id)
        #expect(current[0].textCurrent == "跑到一半改的")
        #expect(current[0].textCurrentIsEdited)
        // 但這次跑出來的東西仍留在 lineage 供手動選用——失敗的 run 不刪 artifact。
        #expect(
            try await fixture.artifacts.artifacts(transcriptId: stored.id)
                .contains { $0.id == output.id })
    }

    @Test("activate: false 的 run（摘要／Codex 路徑）不做 staleness check")
    func documentRunSkipsStalenessCheck() async throws {
        let fixture = try await fixture()
        let transcripts = TranscriptRepository(fixture.database)
        let stored = try #require(
            try await transcripts.fetchTranscript(id: fixture.transcript.id))
        let rootId = try #require(stored.rootArtifactId)

        let run = try await fixture.artifacts.beginRun(
            transcriptId: stored.id,
            jobId: nil,
            sourceArtifactId: rootId,
            recipe: "{}")
        let step = try await fixture.artifacts.beginStep(
            runId: run.id,
            ordinal: 0,
            processorId: "milk-transcribe.summary.local",
            processorRevision: "1",
            executionMode: .local,
            config: nil,
            inputArtifactId: rootId)
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "摘要跑很久，期間我改了字")
        let document = try await fixture.artifacts.completeDocumentStep(
            stepId: step.id, kind: .summary, label: "摘要", content: "# 摘要")

        // 摘要不動 active view，卻常常跑很久；無條件檢查會讓正常的摘要 job 大量失敗。
        try await fixture.artifacts.completeRun(
            id: run.id, outputArtifactId: document.id, activate: false)
        #expect(
            try await fixture.artifacts.runs(transcriptId: stored.id)
                .first { $0.id == run.id }?.state == .done)
        #expect(
            try await transcripts.segments(transcriptId: stored.id)[0].textCurrent
                == "摘要跑很久，期間我改了字")
    }

    @Test("beginRun 把 manualOverride 與 baseActiveArtifactId 落盤")
    func beginRunRecordsPolicyAndBaseline() async throws {
        let fixture = try await fixture()
        let transcripts = TranscriptRepository(fixture.database)
        let humanArtifact = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "人工第一段")
        let stored = try #require(
            try await transcripts.fetchTranscript(id: fixture.transcript.id))
        let rootId = try #require(stored.rootArtifactId)

        let preserved = try await fixture.artifacts.beginRun(
            transcriptId: stored.id,
            jobId: nil,
            sourceArtifactId: rootId,
            recipe: "{}")
        #expect(preserved.manualOverride == .preserve, "預設值必須是安全側")
        #expect(
            preserved.baseActiveArtifactId == humanArtifact.id,
            "baseline 必須是開跑當下的 active artifact，不是 source")
        #expect(
            try await fixture.artifacts.manualOverlay(runId: preserved.id)
                .map(\.text) == ["人工第一段"])

        let overwriting = try await fixture.artifacts.beginRun(
            transcriptId: stored.id,
            jobId: nil,
            sourceArtifactId: rootId,
            recipe: "{}",
            manualOverride: .overwrite)
        #expect(overwriting.manualOverride == .overwrite)
        #expect(overwriting.baseActiveArtifactId == humanArtifact.id)
        #expect(
            try await fixture.artifacts.manualOverlay(runId: overwriting.id).isEmpty,
            "overwrite 的 overlay 一律為空")

        // 落盤而不是只存在記憶體。
        let persisted = try #require(
            try await fixture.artifacts.runs(transcriptId: stored.id)
                .first { $0.id == preserved.id })
        #expect(persisted.manualOverride == .preserve)
        #expect(persisted.baseActiveArtifactId == humanArtifact.id)
    }

    @Test("v10 之前的舊 run（baseActiveArtifactId = NULL）不因 staleness check 失敗")
    func legacyRunWithoutBaselineStillActivates() async throws {
        let fixture = try await fixture()
        let transcripts = TranscriptRepository(fixture.database)
        let stored = try #require(
            try await transcripts.fetchTranscript(id: fixture.transcript.id))
        let rootId = try #require(stored.rootArtifactId)

        let run = try await fixture.artifacts.beginRun(
            transcriptId: stored.id,
            jobId: nil,
            sourceArtifactId: rootId,
            recipe: "{}")
        // 模擬 migration 之前建立的列：沒有 baseline token。
        try await fixture.database.writer.write { database in
            try database.execute(
                sql: "UPDATE processing_runs SET baseActiveArtifactId = NULL WHERE id = ?",
                arguments: [run.id])
        }
        let step = try await fixture.artifacts.beginStep(
            runId: run.id,
            ordinal: 0,
            processorId: "test.machine",
            processorRevision: "1",
            executionMode: .local,
            config: nil,
            inputArtifactId: rootId)
        _ = try await fixture.artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "期間改的")
        let output = try await fixture.artifacts.completeSegmentStep(
            stepId: step.id,
            label: "機器處理",
            segments: fixture.segments.map {
                ProcessedSegmentText(segmentId: $0.id, text: "【\($0.textRaw)】")
            })

        try await fixture.artifacts.completeRun(
            id: run.id, outputArtifactId: output.id, activate: true)
        #expect(
            try await transcripts.fetchTranscript(id: stored.id)?.activeArtifactId
                == output.id)
    }
}
