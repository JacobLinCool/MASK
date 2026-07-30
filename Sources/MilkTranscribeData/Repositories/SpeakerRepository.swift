import Foundation
import GRDB

public struct SpeakerRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    // MARK: - Clusters

    public func clusters(recordingId: String) async throws -> [SpeakerClusterRecord] {
        try await db.reader.read {
            try SpeakerClusterRecord
                .filter(Column("recordingId") == recordingId)
                .order(Column("totalSeconds").desc)
                .fetchAll($0)
        }
    }

    public func fetchCluster(id: String) async throws -> SpeakerClusterRecord? {
        try await db.reader.read { try SpeakerClusterRecord.fetchOne($0, key: id) }
    }

    public func insert(_ cluster: SpeakerClusterRecord) async throws {
        try validate(cluster)
        try await db.writer.write { try cluster.insert($0) }
    }

    /// 高精度 diarization 以 segment 為單位指派 recording-level cluster。
    /// 人工搬過的 segment 永遠不會被自動結果覆寫。
    ///
    /// 產品路徑走 `PipelineWriteRepository.commitIdentification`（同一個 transaction）；
    /// 這個方法是給不需要交易邊界的呼叫端與測試用的薄包裝，SQL 仍是共用的那一份。
    public func assignSegmentsAuto(
        segmentIds: [String],
        clusterId: String,
        transcriptId: String? = nil
    ) async throws {
        guard !segmentIds.isEmpty else { return }
        try await db.writer.write { database in
            for segmentId in segmentIds {
                try SpeakerClusterCleanup.assignSegmentAuto(
                    database,
                    segmentId: segmentId,
                    clusterId: clusterId,
                    transcriptId: transcriptId)
            }
        }
    }

    /// 單一 segment 人工搬 cluster（clusterId 傳 nil＝解除指派）。
    ///
    /// cluster 必須與 segment 屬於同一段錄音——這條在 SQL 裡強制，不靠呼叫端自律。
    /// 影響 0 列代表 segment 不存在或跨錄音指派，一律丟錯而不是靜默成功。
    public func assignSegment(segmentId: String, clusterId: String?) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: """
                    UPDATE segments
                    SET clusterId = :clusterId, clusterAssignedBy = 'manual'
                    WHERE id = :segmentId
                      AND (
                        :clusterId IS NULL
                        OR EXISTS (
                          SELECT 1 FROM speaker_clusters c
                          JOIN transcripts t ON t.recordingId = c.recordingId
                          WHERE c.id = :clusterId AND t.id = segments.transcriptId
                        )
                      )
                    """,
                arguments: ["clusterId": clusterId, "segmentId": segmentId])
            guard database.changesCount > 0 else {
                throw MilkTranscribeDataError.segmentClusterMismatch(
                    segmentId: segmentId, clusterId: clusterId)
            }
        }
    }

    /// 重跑辨識時刷新既有（人工指派）cluster 的統計與代表標籤（personId 與指派方式不動）。
    public func updateClusterStats(
        clusterId: String, displayLabel: String, totalSeconds: Double,
        centroid: Data, dims: Int, centroidModelId: String
    ) async throws {
        try ModelIdentifier.requireCurrent(centroidModelId)
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE speaker_clusters
                    SET displayLabel = ?, totalSeconds = ?, centroid = ?, dims = ?,
                        centroidModelId = ?
                    WHERE id = ?
                    """,
                arguments: [
                    displayLabel, totalSeconds, centroid, dims, centroidModelId,
                    clusterId,
                ])
        }
    }

    /// 人工改名。傳 nil 還原成自動標籤。重跑辨識不會覆寫（`updateClusterStats` 只動 displayLabel）。
    public func renameCluster(clusterId: String, label: String?) async throws {
        let trimmed = label?.trimmingCharacters(in: .whitespacesAndNewlines)
        try await db.writer.write {
            try $0.execute(
                sql: "UPDATE speaker_clusters SET displayLabelOverride = ? WHERE id = ?",
                arguments: [(trimmed?.isEmpty == false) ? trimmed : nil, clusterId])
        }
    }

    /// 人工新增一個語者（模型漏掉某人時）。建立後可把段落搬進來。
    @discardableResult
    public func createCluster(
        recordingId: String, label: String
    ) async throws -> SpeakerClusterRecord {
        let record = SpeakerClusterRecord(
            recordingId: recordingId,
            displayLabel: label,
            displayLabelOverride: label,
            centroidModelId: nil,
            assignmentMethod: .manual)
        try await db.writer.write { try record.insert($0) }
        return record
    }

    // MARK: - 語者提案（系統懷疑某句指派錯了）

    /// 覆寫這份 transcript 的所有提案。只針對非人工段落——人工指派過的不再被打擾。
    public func replaceSuggestions(
        transcriptId: String, suggestions: [(segmentId: String, clusterId: String, confidence: Double)]
    ) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: """
                    UPDATE segments SET suggestedClusterId = NULL, suggestionConfidence = NULL
                    WHERE transcriptId = ?
                    """,
                arguments: [transcriptId])
            for s in suggestions {
                try database.execute(
                    sql: """
                        UPDATE segments SET suggestedClusterId = ?, suggestionConfidence = ?
                        WHERE id = ? AND clusterAssignedBy = 'auto'
                        """,
                    arguments: [s.clusterId, s.confidence, s.segmentId])
            }
        }
    }

    /// 接受提案：寫進 clusterId 並轉為人工（此後不再被自動結果覆寫）。
    public func acceptSuggestion(segmentId: String) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE segments
                    SET clusterId = suggestedClusterId, clusterAssignedBy = 'manual',
                        suggestedClusterId = NULL, suggestionConfidence = NULL
                    WHERE id = ? AND suggestedClusterId IS NOT NULL
                    """,
                arguments: [segmentId])
        }
    }

    /// 駁回提案：保留現行指派，並標記為人工確認（避免下次又被提案）。
    public func rejectSuggestion(segmentId: String) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE segments
                    SET clusterAssignedBy = 'manual',
                        suggestedClusterId = NULL, suggestionConfidence = NULL
                    WHERE id = ?
                    """,
                arguments: [segmentId])
        }
    }

    /// 寫入 cluster → 人物的指派。
    ///
    /// `manualOverride` **刻意沒有預設值**：這個呼叫的來源是自動比對還是使用者親手做的，
    /// 只有呼叫端知道，猜錯的兩種後果都很難查——猜成自動會讓「解除指派」靜默失效，
    /// 猜成人工會讓重跑辨識蓋掉人工結果。所以每個呼叫端都必須自己講清楚。
    ///
    /// - `.preserve`（自動比對的結果）：帶 SQL guard，已是 `manual` 的 cluster 不被覆寫。
    /// - `.overwrite`（使用者明示的動作，或已確認的破壞性重跑）：無 guard。
    ///
    /// 解除指派要傳 `personId: nil, method: .manual, manualOverride: .overwrite`——
    /// 「人工確認過這不是任何人」是必須被記住的人工決定；寫成 `method: nil`
    /// 會讓下次重跑辨識又把人自動指派回去，等於使用者的否決被忘記。
    /// 這樣寫也會讓 `deleteClusters(policy: .preserve)` 保留這個 cluster，語義一致。
    public func updateAssignment(
        clusterId: String,
        personId: String?,
        method: SpeakerClusterRecord.AssignmentMethod?,
        confidence: Double?,
        manualOverride: ManualOverridePolicy
    ) async throws {
        // 條件是編譯期常數，不含任何呼叫端資料。
        let guardClause =
            manualOverride == .preserve
            ? "AND (assignmentMethod IS NULL OR assignmentMethod != 'manual')" : ""
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE speaker_clusters
                    SET personId = ?, assignmentMethod = ?, assignmentConfidence = ?
                    WHERE id = ? \(guardClause)
                    """,
                arguments: [personId, method?.rawValue, confidence, clusterId])
        }
    }

    // MARK: - Embeddings

    /// 原子替換這份 transcript 的 voiceprint 視窗。重跑時不保留已失效的舊分窗。
    public func replaceEmbeddings(
        transcriptId: String,
        with records: [SegmentEmbeddingRecord]
    ) async throws {
        for record in records {
            try ModelIdentifier.requireCurrent(record.modelId)
        }
        guard Set(records.map(\.modelId)).count <= 1 else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        try await db.writer.write { database in
            try database.execute(
                sql: """
                    DELETE FROM segment_embeddings
                    WHERE segmentId IN (SELECT id FROM segments WHERE transcriptId = ?)
                    """,
                arguments: [transcriptId])
            for record in records {
                try record.insert(database)
            }
        }
    }

    /// transcript 的全部視窗 embeddings（帶 anchor segment 的 chunk/label/時間）。
    public struct EmbeddingRow: Sendable, FetchableRecord, Codable {
        public var segmentId: String
        public var embedding: Data
        public var dims: Int
        public var windowSeconds: Double
        public var modelId: String
        public var chunkIndex: Int
        public var localSpeakerLabel: String?
        public var clusterId: String?
        public var startTime: Double
    }

    /// 人物名下（cluster 已指派）的全部視窗 embeddings（聲紋空間視覺化用）。
    public struct PersonEmbeddingRow: Sendable, FetchableRecord, Codable {
        public var segmentId: String
        public var embedding: Data
        public var dims: Int
        public var windowSeconds: Double
        public var modelId: String
        public var personId: String
        public var recordingId: String
    }

    public func embeddingRows(personIds: [String]) async throws -> [PersonEmbeddingRow] {
        guard !personIds.isEmpty else { return [] }
        let placeholders = databaseQuestionMarks(count: personIds.count)
        return try await db.reader.read { database in
            try PersonEmbeddingRow.fetchAll(
                database,
                sql: """
                    SELECT e.segmentId, e.embedding, e.dims, e.windowSeconds, e.modelId,
                           c.personId, c.recordingId
                    FROM speaker_clusters c
                    JOIN segments s ON s.clusterId = c.id
                    JOIN segment_embeddings e ON e.segmentId = s.id
                    WHERE c.personId IN (\(placeholders))
                    ORDER BY c.personId, e.windowSeconds DESC
                    """,
                arguments: StatementArguments(personIds))
        }
    }

    /// cluster 成員的視窗 embeddings（voiceprint 挑選用）。
    public func embeddingRows(clusterId: String) async throws -> [EmbeddingRow] {
        try await db.reader.read { database in
            try EmbeddingRow.fetchAll(
                database,
                sql: """
                    SELECT e.segmentId, e.embedding, e.dims, e.windowSeconds, e.modelId,
                           s.chunkIndex, s.localSpeakerLabel, s.clusterId, s.startTime
                    FROM segment_embeddings e
                    JOIN segments s ON s.id = e.segmentId
                    WHERE s.clusterId = ?
                    ORDER BY e.windowSeconds DESC
                    """,
                arguments: [clusterId])
        }
    }

    private func validate(_ cluster: SpeakerClusterRecord) throws {
        switch (cluster.centroid, cluster.dims, cluster.centroidModelId) {
        case (nil, nil, nil):
            return
        case (.some, let dims?, let modelId?) where dims > 0:
            try ModelIdentifier.requireCurrent(modelId)
        default:
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
    }
}
