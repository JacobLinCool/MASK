import CryptoKit
import Foundation
import GRDB

public struct ArtifactSegmentText: Sendable, Equatable {
    public var segmentId: String
    public var text: String
    public var isHumanEdited: Bool

    public init(segmentId: String, text: String, isHumanEdited: Bool = false) {
        self.segmentId = segmentId
        self.text = text
        self.isHumanEdited = isHumanEdited
    }
}

/// Immutable text lineage plus the single materialized active transcript view.
public struct ArtifactRepository: Sendable {
    public static let segmentSetMediaType =
        "application/vnd.milk-transcribe.transcript-segments+json"

    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func artifacts(transcriptId: String) async throws -> [TextArtifactRecord] {
        try await db.reader.read {
            try TextArtifactRecord
                .filter(Column("transcriptId") == transcriptId)
                .order(Column("createdAt").desc)
                .fetchAll($0)
        }
    }

    public func artifact(id: String) async throws -> TextArtifactRecord? {
        try await db.reader.read { try TextArtifactRecord.fetchOne($0, key: id) }
    }

    public func segmentTexts(artifactId: String) async throws -> [ArtifactSegmentText] {
        try await db.reader.read { database in
            guard
                try TextArtifactRecord.fetchOne(database, key: artifactId)?.scope
                    == .segmentSet
            else {
                throw MilkTranscribeDataError.artifactNotFound(artifactId)
            }
            return try Row.fetchAll(
                database,
                sql: """
                    SELECT a.segmentId, a.text, a.isHumanEdited
                    FROM artifact_segments a
                    JOIN segments s ON s.id = a.segmentId
                    WHERE a.artifactId = ?
                    ORDER BY s.idx
                    """,
                arguments: [artifactId]
            ).map {
                ArtifactSegmentText(
                    segmentId: $0["segmentId"],
                    text: $0["text"],
                    isHumanEdited: $0["isHumanEdited"])
            }
        }
    }

    public func document(artifactId: String) async throws -> String? {
        try await db.reader.read {
            try String.fetchOne(
                $0,
                sql: "SELECT content FROM artifact_documents WHERE artifactId = ?",
                arguments: [artifactId])
        }
    }

    public func runs(transcriptId: String) async throws -> [ProcessingRunRecord] {
        try await db.reader.read {
            try ProcessingRunRecord
                .filter(Column("transcriptId") == transcriptId)
                .order(Column("createdAt").desc)
                .fetchAll($0)
        }
    }

    public func steps(runId: String) async throws -> [ProcessingStepRunRecord] {
        try await db.reader.read {
            try ProcessingStepRunRecord
                .filter(Column("runId") == runId)
                .order(Column("ordinal"))
                .fetchAll($0)
        }
    }

    /// 開始一次處理 run。
    ///
    /// `manualOverride` 預設 `.preserve`：忘記傳參數的呼叫端永遠不會造成資料遺失。
    /// `.overwrite` 只能來自使用者明示且已在 UI 確認過的動作。
    @discardableResult
    public func beginRun(
        transcriptId: String,
        jobId: String?,
        sourceArtifactId: String,
        recipe: String,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws -> ProcessingRunRecord {
        try await db.writer.write { database in
            _ = try Self.requireArtifact(
                database,
                id: sourceArtifactId,
                transcriptId: transcriptId,
                scope: .segmentSet)
            // 人工編修不在 processor 的祖先鏈上（lineage 是樹不是線），唯一正確的人工
            // 真相來源是開跑當下的 active artifact。必須在同一個 write transaction 內
            // 讀，這個 token 才與 run 的建立時點一致（也才能當 completeRun 的 staleness
            // 依據）。
            let baseActiveArtifactId = try String.fetchOne(
                database,
                sql: "SELECT activeArtifactId FROM transcripts WHERE id = ?",
                arguments: [transcriptId])
            let run = ProcessingRunRecord(
                transcriptId: transcriptId,
                jobId: jobId,
                sourceArtifactId: sourceArtifactId,
                recipe: recipe,
                manualOverride: manualOverride,
                baseActiveArtifactId: baseActiveArtifactId)
            try run.insert(database)
            return run
        }
    }

    @discardableResult
    public func beginStep(
        runId: String,
        ordinal: Int,
        processorId: String,
        processorRevision: String,
        executionMode: ProcessingExecutionMode,
        config: String?,
        inputArtifactId: String
    ) async throws -> ProcessingStepRunRecord {
        let step = ProcessingStepRunRecord(
            runId: runId,
            ordinal: ordinal,
            processorId: processorId,
            processorRevision: processorRevision,
            executionMode: executionMode,
            config: config,
            inputArtifactId: inputArtifactId)
        try await db.writer.write { database in
            guard let run = try ProcessingRunRecord.fetchOne(database, key: runId),
                run.state == .running
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "processing run 不存在或已結束：\(runId)")
            }
            _ = try Self.requireArtifact(
                database,
                id: inputArtifactId,
                transcriptId: run.transcriptId,
                scope: .segmentSet)
            try step.insert(database)
        }
        return step
    }

    /// 落地一個 processor step 的輸出。
    ///
    /// 機制 T1（step 級繼承）：人工旗標與人工文字**只能**從 `step.inputArtifactId`
    /// 的對應列繼承，呼叫端在型別上就傳不進 `isHumanEdited`。
    ///
    /// | policy | input 該列人工 | 寫入 text | 寫入旗標 |
    /// |---|---|---|---|
    /// | `.preserve` | 是 | input 的 text（丟棄呼叫端的） | 1 |
    /// | `.preserve` | 否 | 呼叫端的 text | 0 |
    /// | `.overwrite` | 任意 | 呼叫端的 text | 0 |
    @discardableResult
    public func completeSegmentStep(
        stepId: String,
        kind: TextArtifactKind = .processed,
        label: String,
        language: String? = nil,
        mediaType: String = ArtifactRepository.segmentSetMediaType,
        modelId: String? = nil,
        segments: [ProcessedSegmentText]
    ) async throws -> TextArtifactRecord {
        try await db.writer.write { database in
            guard let step = try ProcessingStepRunRecord.fetchOne(database, key: stepId),
                step.state == .running,
                let run = try ProcessingRunRecord.fetchOne(database, key: step.runId)
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "processing step 不存在或已結束：\(stepId)")
            }
            try Self.validateCompleteSegmentSet(
                database,
                transcriptId: run.transcriptId,
                segmentIds: segments.map(\.segmentId))
            let inherited = try Self.segmentTextsById(
                database, artifactId: step.inputArtifactId)
            let resolved = segments.map { segment -> ArtifactSegmentText in
                guard run.manualOverride == .preserve,
                    let source = inherited[segment.segmentId],
                    source.isHumanEdited
                else {
                    return ArtifactSegmentText(
                        segmentId: segment.segmentId,
                        text: segment.text,
                        isHumanEdited: false)
                }
                return ArtifactSegmentText(
                    segmentId: segment.segmentId,
                    text: source.text,
                    isHumanEdited: true)
            }
            let artifact = TextArtifactRecord(
                transcriptId: run.transcriptId,
                parentArtifactId: step.inputArtifactId,
                scope: .segmentSet,
                kind: kind,
                label: label,
                language: language,
                mediaType: mediaType,
                processorId: step.processorId,
                processorRevision: step.processorRevision,
                processorConfig: step.config,
                modelId: modelId,
                contentHash: Self.segmentHash(resolved))
            try artifact.insert(database)
            for segment in resolved {
                try ArtifactSegmentRecord(
                    artifactId: artifact.id,
                    segmentId: segment.segmentId,
                    text: segment.text,
                    isHumanEdited: segment.isHumanEdited
                ).insert(database)
            }
            try Self.finishStep(
                database, stepId: stepId, outputArtifactId: artifact.id)
            return artifact
        }
    }

    /// 這次 run 承諾要保留的人工列（全部 `isHumanEdited = true`）。
    ///
    /// 來源是 `run.baseActiveArtifactId`——`beginRun` 當下的 active artifact，
    /// 因為它是這條分支上「完整累積」的人工列（`createHumanEdit` 整份複製後只改一列，
    /// 還原則把旗標改回 0，所以撤銷會從集合中消失而不是殘留）。
    ///
    /// `.overwrite` 或舊 run（`baseActiveArtifactId == nil`）回傳空陣列，
    /// 呼叫端據此決定要不要多開一個 overlay step。
    public func manualOverlay(runId: String) async throws -> [ArtifactSegmentText] {
        try await db.reader.read { database in
            guard let run = try ProcessingRunRecord.fetchOne(database, key: runId) else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet("processing run 不存在：\(runId)")
            }
            return try Self.manualOverlay(database, run: run)
        }
    }

    /// 機制 T2（run 級 overlay）：把人工列疊回最後一份純機器 artifact 之上。
    ///
    /// 預設路徑（source = root）上機制 T1 什麼都繼承不到——root 沒有人工列——
    /// 所以 `.preserve` 的 run 在所有 processor step 之後多跑這個合成步驟。
    ///
    /// **這份 artifact 一定要獨立存在，不能把 overlay 折進前一個 step 的輸出。**
    /// `nearestUneditedText` 靠往父鏈找「旗標為 0 的最近祖先」還原；
    /// 有這份 O（父＝純機器的 M）時，還原會拿到這次跑出來的機器文字；
    /// 若把人工文字折進 M 自己，還原會一路走到 root 拿回未經 OpenCC 的 textRaw。
    ///
    /// 文字內容一律在 transaction 內自己重算，不接受呼叫端傳入。
    @discardableResult
    public func completeManualOverlayStep(
        stepId: String,
        label: String = "保留人工編修"
    ) async throws -> TextArtifactRecord {
        try await db.writer.write { database in
            guard let step = try ProcessingStepRunRecord.fetchOne(database, key: stepId),
                step.state == .running,
                let run = try ProcessingRunRecord.fetchOne(database, key: step.runId)
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "processing step 不存在或已結束：\(stepId)")
            }
            guard run.manualOverride == .preserve else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "overwrite 的 run 不得保留人工編修")
            }
            let overlay = try Self.manualOverlay(database, run: run)
            let input = try Self.segmentTexts(
                database, artifactId: step.inputArtifactId)
            let overlayById = Dictionary(
                overlay.map { ($0.segmentId, $0.text) },
                uniquingKeysWith: { _, latest in latest })
            let resolved = input.map { row -> ArtifactSegmentText in
                guard let text = overlayById[row.segmentId] else { return row }
                return ArtifactSegmentText(
                    segmentId: row.segmentId, text: text, isHumanEdited: true)
            }
            guard resolved != input else {
                // 疊完與輸入一模一樣（例如「從這版重新處理」而這版就是目前版本），
                // 不生第二份內容相同的 artifact。
                try Self.finishStep(
                    database, stepId: stepId, outputArtifactId: step.inputArtifactId)
                return try Self.requireArtifact(
                    database,
                    id: step.inputArtifactId,
                    transcriptId: run.transcriptId,
                    scope: .segmentSet)
            }
            let artifact = TextArtifactRecord(
                transcriptId: run.transcriptId,
                parentArtifactId: step.inputArtifactId,
                scope: .segmentSet,
                kind: .humanEdit,
                label: label,
                mediaType: Self.segmentSetMediaType,
                processorId: step.processorId,
                processorRevision: step.processorRevision,
                processorConfig: step.config,
                contentHash: Self.segmentHash(resolved))
            try artifact.insert(database)
            for segment in resolved {
                try ArtifactSegmentRecord(
                    artifactId: artifact.id,
                    segmentId: segment.segmentId,
                    text: segment.text,
                    isHumanEdited: segment.isHumanEdited
                ).insert(database)
            }
            try Self.finishStep(
                database, stepId: stepId, outputArtifactId: artifact.id)
            return artifact
        }
    }

    @discardableResult
    public func completeDocumentStep(
        stepId: String,
        kind: TextArtifactKind,
        label: String,
        language: String? = nil,
        mediaType: String = "text/markdown",
        modelId: String? = nil,
        content: String
    ) async throws -> TextArtifactRecord {
        try await db.writer.write { database in
            guard let step = try ProcessingStepRunRecord.fetchOne(database, key: stepId),
                step.state == .running,
                let run = try ProcessingRunRecord.fetchOne(database, key: step.runId)
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "processing step 不存在或已結束：\(stepId)")
            }
            let artifact = TextArtifactRecord(
                transcriptId: run.transcriptId,
                parentArtifactId: step.inputArtifactId,
                scope: .document,
                kind: kind,
                label: label,
                language: language,
                mediaType: mediaType,
                processorId: step.processorId,
                processorRevision: step.processorRevision,
                processorConfig: step.config,
                modelId: modelId,
                contentHash: Self.hash(content))
            try artifact.insert(database)
            try ArtifactDocumentRecord(
                artifactId: artifact.id,
                content: content
            ).insert(database)
            try Self.finishStep(
                database, stepId: stepId, outputArtifactId: artifact.id)
            return artifact
        }
    }

    /// 結束 run，並在 `activate` 時把輸出設為目前版本。
    ///
    /// 若 run 執行期間使用者編修了逐字稿（`transcripts.activeArtifactId` 已偏離
    /// `run.baseActiveArtifactId`），這次結果**不自動套用**並丟
    /// `.staleActiveArtifact`——否則跑到一半的人工編修會被靜默吃掉。
    /// step 產出的 artifact 全部留在 lineage 裡，使用者仍可從處理歷程手動選用。
    public func completeRun(
        id runId: String,
        outputArtifactId: String,
        activate: Bool
    ) async throws {
        try await db.writer.write { database in
            guard let run = try ProcessingRunRecord.fetchOne(database, key: runId),
                run.state == .running
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "processing run 不存在或已結束：\(runId)")
            }
            // 摘要／Codex 路徑用 activate: false——它們不動 active view，卻常常跑很久，
            // 無條件檢查會讓正常的摘要 job 大量失敗。baseActiveArtifactId 為 nil
            // 的舊 run（v10 之前）同樣跳過。
            if activate, let baseline = run.baseActiveArtifactId {
                let current = try String.fetchOne(
                    database,
                    sql: "SELECT activeArtifactId FROM transcripts WHERE id = ?",
                    arguments: [run.transcriptId])
                guard current == baseline else {
                    throw MilkTranscribeDataError.staleActiveArtifact(
                        transcriptId: run.transcriptId,
                        expectedArtifactId: baseline,
                        actualArtifactId: current)
                }
            }
            let output = try Self.requireArtifact(
                database,
                id: outputArtifactId,
                transcriptId: run.transcriptId,
                scope: activate ? .segmentSet : nil)
            if activate {
                guard output.scope == .segmentSet else {
                    throw MilkTranscribeDataError.invalidPipelineWriteSet("document 不可設為目前逐字稿")
                }
                try Self.activate(
                    database, transcriptId: run.transcriptId, artifactId: outputArtifactId)
            }
            try database.execute(
                sql: """
                    UPDATE processing_runs
                    SET outputArtifactId = ?, state = 'done', finishedAt = ?
                    WHERE id = ?
                    """,
                arguments: [outputArtifactId, Date(), runId])
        }
    }

    public func failStep(id: String, error: String) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE processing_step_runs
                    SET state = 'failed', error = ?, finishedAt = ?
                    WHERE id = ? AND state = 'running'
                    """,
                arguments: [error, Date(), id])
        }
    }

    public func failRun(id: String, error: String) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE processing_runs
                    SET state = 'failed', error = ?, finishedAt = ?
                    WHERE id = ? AND state = 'running'
                    """,
                arguments: [error, Date(), id])
        }
    }

    public func setActive(transcriptId: String, artifactId: String) async throws {
        try await db.writer.write {
            try Self.activate($0, transcriptId: transcriptId, artifactId: artifactId)
        }
    }

    @discardableResult
    public func createHumanEdit(
        segmentId: String,
        text: String?
    ) async throws -> TextArtifactRecord {
        try await db.writer.write { database in
            guard
                let row = try Row.fetchOne(
                    database,
                    sql: """
                        SELECT s.transcriptId, t.activeArtifactId
                        FROM segments s
                        JOIN transcripts t ON t.id = s.transcriptId
                        WHERE s.id = ?
                        """,
                    arguments: [segmentId]),
                let activeArtifactId: String = row["activeArtifactId"]
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "segment 或 active artifact 不存在：\(segmentId)")
            }
            let transcriptId: String = row["transcriptId"]
            let source = try Self.segmentTexts(database, artifactId: activeArtifactId)
            guard let editedIndex = source.firstIndex(where: { $0.segmentId == segmentId }) else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "active artifact 缺少 segment：\(segmentId)")
            }

            var output = source
            if let text {
                output[editedIndex].text = text
                output[editedIndex].isHumanEdited = true
            } else if let uneditedText = try Self.nearestUneditedText(
                database,
                fromArtifactId: activeArtifactId,
                segmentId: segmentId)
            {
                output[editedIndex].text = uneditedText
                output[editedIndex].isHumanEdited = false
            } else {
                output[editedIndex].text = try String.fetchOne(
                    database,
                    sql: "SELECT textRaw FROM segments WHERE id = ?",
                    arguments: [segmentId]) ?? output[editedIndex].text
                output[editedIndex].isHumanEdited = false
            }

            let artifact = TextArtifactRecord(
                transcriptId: transcriptId,
                parentArtifactId: activeArtifactId,
                scope: .segmentSet,
                kind: .humanEdit,
                label: "人工編修",
                mediaType: Self.segmentSetMediaType,
                processorId: "milk-transcribe.human-edit",
                processorRevision: "1",
                contentHash: Self.segmentHash(output))
            try artifact.insert(database)
            for item in output {
                try ArtifactSegmentRecord(
                    artifactId: artifact.id,
                    segmentId: item.segmentId,
                    text: item.text,
                    isHumanEdited: item.isHumanEdited
                ).insert(database)
            }
            try Self.activate(database, transcriptId: transcriptId, artifactId: artifact.id)
            return artifact
        }
    }

    static func insertRootArtifact(
        database: Database,
        transcript: TranscriptRecord,
        segments: [SegmentRecord]
    ) throws {
        let values = segments.map {
            ArtifactSegmentText(segmentId: $0.id, text: $0.textRaw)
        }
        let artifact = TextArtifactRecord(
            transcriptId: transcript.id,
            scope: .segmentSet,
            kind: .transcript,
            label: "原始轉錄",
            mediaType: segmentSetMediaType,
            processorId: transcript.engine,
            processorRevision: transcript.modelRevision,
            modelId: transcript.modelRevision,
            contentHash: segmentHash(values),
            createdAt: transcript.createdAt)
        try artifact.insert(database)
        for value in values {
            try ArtifactSegmentRecord(
                artifactId: artifact.id,
                segmentId: value.segmentId,
                text: value.text
            ).insert(database)
        }
        try database.execute(
            sql: """
                UPDATE transcripts
                SET rootArtifactId = ?, activeArtifactId = ?
                WHERE id = ?
                """,
            arguments: [artifact.id, artifact.id, transcript.id])
    }

    private static func requireArtifact(
        _ database: Database,
        id: String,
        transcriptId: String,
        scope: TextArtifactScope?
    ) throws -> TextArtifactRecord {
        guard let artifact = try TextArtifactRecord.fetchOne(database, key: id),
            artifact.transcriptId == transcriptId,
            scope == nil || artifact.scope == scope
        else {
            throw MilkTranscribeDataError.artifactNotFound(id)
        }
        return artifact
    }

    private static func validateCompleteSegmentSet(
        _ database: Database,
        transcriptId: String,
        segmentIds: [String]
    ) throws {
        let expected = try Set(
            String.fetchAll(
                database,
                sql: "SELECT id FROM segments WHERE transcriptId = ?",
                arguments: [transcriptId]))
        let actual = Set(segmentIds)
        guard !expected.isEmpty, expected == actual, actual.count == segmentIds.count else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet(
                "artifact 必須恰好包含 transcript 的每一個 segment")
        }
    }

    private static func finishStep(
        _ database: Database,
        stepId: String,
        outputArtifactId: String
    ) throws {
        try database.execute(
            sql: """
                UPDATE processing_step_runs
                SET outputArtifactId = ?, state = 'done', finishedAt = ?
                WHERE id = ?
                """,
            arguments: [outputArtifactId, Date(), stepId])
    }

    private static func segmentTextsById(
        _ database: Database,
        artifactId: String
    ) throws -> [String: ArtifactSegmentText] {
        Dictionary(
            try segmentTexts(database, artifactId: artifactId).map { ($0.segmentId, $0) },
            uniquingKeysWith: { _, latest in latest })
    }

    private static func manualOverlay(
        _ database: Database,
        run: ProcessingRunRecord
    ) throws -> [ArtifactSegmentText] {
        guard run.manualOverride == .preserve,
            let baseArtifactId = run.baseActiveArtifactId
        else {
            return []
        }
        return try Row.fetchAll(
            database,
            sql: """
                SELECT a.segmentId, a.text
                FROM artifact_segments a
                JOIN segments s ON s.id = a.segmentId
                WHERE a.artifactId = ? AND a.isHumanEdited = 1
                ORDER BY s.idx
                """,
            arguments: [baseArtifactId]
        ).map {
            ArtifactSegmentText(
                segmentId: $0["segmentId"],
                text: $0["text"],
                isHumanEdited: true)
        }
    }

    private static func segmentTexts(
        _ database: Database,
        artifactId: String
    ) throws -> [ArtifactSegmentText] {
        try Row.fetchAll(
            database,
            sql: """
                SELECT a.segmentId, a.text, a.isHumanEdited
                FROM artifact_segments a
                JOIN segments s ON s.id = a.segmentId
                WHERE a.artifactId = ?
                ORDER BY s.idx
                """,
            arguments: [artifactId]
        ).map {
            ArtifactSegmentText(
                segmentId: $0["segmentId"],
                text: $0["text"],
                isHumanEdited: $0["isHumanEdited"])
        }
    }

    /// Automatic descendants preserve `isHumanEdited`, so undo must walk past
    /// them to the nearest ancestor whose value was not derived from a manual edit.
    private static func nearestUneditedText(
        _ database: Database,
        fromArtifactId artifactId: String,
        segmentId: String
    ) throws -> String? {
        var ancestorId = try String.fetchOne(
            database,
            sql: "SELECT parentArtifactId FROM text_artifacts WHERE id = ?",
            arguments: [artifactId])
        while let currentId = ancestorId {
            if let row = try Row.fetchOne(
                database,
                sql: """
                    SELECT text, isHumanEdited
                    FROM artifact_segments
                    WHERE artifactId = ? AND segmentId = ?
                    """,
                arguments: [currentId, segmentId])
            {
                let isHumanEdited: Bool = row["isHumanEdited"]
                if !isHumanEdited {
                    return row["text"]
                }
            }
            ancestorId = try String.fetchOne(
                database,
                sql: "SELECT parentArtifactId FROM text_artifacts WHERE id = ?",
                arguments: [currentId])
        }
        return nil
    }

    /// 把某份 segment-set artifact 物化成 `segments` 上的目前視圖。
    ///
    /// **這個 UPDATE 必須維持無條件，不可以加 `WHERE textCurrentIsEdited = 0`
    /// 之類的守衛。** `activate` 同時服務「切到舊版本」（`setActive`）與「還原人工編修」
    /// （`createHumanEdit(text: nil)`）：加了條件，`setActive` 會切不回去、還原會失效，
    /// 而且 overwrite 之後就再也救不回人工版本。
    ///
    /// 「自動流程不得覆寫人工」的護欄在別處：artifact 的內容本身（`completeSegmentStep`
    /// 的 T1 繼承與 `completeManualOverlayStep` 的 T2 疊加）與 `completeRun` 的
    /// staleness check。這裡只是投影。
    private static func activate(
        _ database: Database,
        transcriptId: String,
        artifactId: String
    ) throws {
        _ = try requireArtifact(
            database,
            id: artifactId,
            transcriptId: transcriptId,
            scope: .segmentSet)
        let expected = try Int.fetchOne(
            database,
            sql: "SELECT COUNT(*) FROM segments WHERE transcriptId = ?",
            arguments: [transcriptId]) ?? 0
        let actual = try Int.fetchOne(
            database,
            sql: """
                SELECT COUNT(*)
                FROM artifact_segments a
                JOIN segments s ON s.id = a.segmentId
                WHERE a.artifactId = ? AND s.transcriptId = ?
                """,
            arguments: [artifactId, transcriptId]) ?? 0
        guard expected > 0, actual == expected else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet(
                "不可啟用不完整的 segment-set artifact")
        }
        try database.execute(
            sql: "UPDATE transcripts SET activeArtifactId = ? WHERE id = ?",
            arguments: [artifactId, transcriptId])
        // charCount 與 textCurrent 是同一份投影，必須一起維護：它原本只在轉錄當下由
        // textRaw 算一次，於是後處理與人工編修之後所有統計都停在舊值。
        // 字數規則（CJK 逐字、拉丁以詞計）在 SQL 裡表達不出來，所以逐列在 Swift 算；
        // 整段仍在同一個 transaction 內，且共用一份 prepared statement。
        let rows = try Row.fetchAll(
            database,
            sql: """
                SELECT a.segmentId, a.text, a.isHumanEdited
                FROM artifact_segments a
                JOIN segments s ON s.id = a.segmentId
                WHERE a.artifactId = ? AND s.transcriptId = ?
                """,
            arguments: [artifactId, transcriptId])
        let statement = try database.makeStatement(
            sql: """
                UPDATE segments
                SET textCurrent = ?, textCurrentIsEdited = ?, charCount = ?
                WHERE id = ?
                """)
        for row in rows {
            let text: String = row["text"]
            let isHumanEdited: Bool = row["isHumanEdited"]
            let segmentId: String = row["segmentId"]
            try statement.execute(
                arguments: [
                    text,
                    isHumanEdited,
                    TranscriptTextMetrics.charCount(text),
                    segmentId,
                ])
        }
    }

    private static func segmentHash(_ segments: [ArtifactSegmentText]) -> String {
        hash(
            segments.map {
                "\($0.segmentId)\u{0}\($0.text)\u{0}\($0.isHumanEdited ? 1 : 0)"
            }.joined(separator: "\n"))
    }

    private static func hash(_ value: String) -> String {
        SHA256.hash(data: Data(value.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
    }
}
