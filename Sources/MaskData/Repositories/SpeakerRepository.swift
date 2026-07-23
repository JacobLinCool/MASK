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
        try await db.writer.write { try cluster.insert($0) }
    }

    /// 重新轉錄時的下游重置：刪除該錄音「全部」clusters——含人工指派。
    /// 人工指派掛在舊逐字稿的 segments 上，上游重跑後已無意義；
    /// 人物與 voiceprints 保留，新 cluster 會自動再比對回來。
    public func deleteAllClusters(recordingId: String) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: "DELETE FROM speaker_clusters WHERE recordingId = ?",
                arguments: [recordingId])
        }
    }

    /// 重跑辨識前清掉沒有任何人工知識的 clusters。
    /// 人物人工指派或至少一段人工搬入的 cluster 都保留；其餘 segments.clusterId
    /// 由 FK SET NULL 歸零。
    public func deleteNonManualClusters(recordingId: String) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: """
                    DELETE FROM speaker_clusters
                    WHERE recordingId = ?
                      AND (assignmentMethod IS NULL OR assignmentMethod != 'manual')
                      AND id NOT IN (
                        SELECT clusterId FROM segments
                        WHERE clusterAssignedBy = 'manual' AND clusterId IS NOT NULL
                      )
                    """,
                arguments: [recordingId])
        }
    }

    /// 高精度 diarization 以 segment 為單位指派 recording-level cluster。
    /// 人工搬過的 segment 永遠不會被自動結果覆寫。
    public func assignSegmentsAuto(segmentIds: [String], clusterId: String) async throws {
        guard !segmentIds.isEmpty else { return }
        try await db.writer.write { database in
            for segmentId in segmentIds {
                try database.execute(
                    sql: """
                        UPDATE segments SET clusterId = ?
                        WHERE id = ? AND clusterAssignedBy = 'auto'
                        """,
                    arguments: [clusterId, segmentId])
            }
        }
    }

    /// 單一 segment 人工搬 cluster。
    public func assignSegment(segmentId: String, clusterId: String?) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: "UPDATE segments SET clusterId = ?, clusterAssignedBy = 'manual' WHERE id = ?",
                arguments: [clusterId, segmentId])
        }
    }

    /// 重跑辨識時刷新既有（人工指派）cluster 的統計與代表標籤（personId 與指派方式不動）。
    public func updateClusterStats(
        clusterId: String, displayLabel: String, totalSeconds: Double,
        centroid: Data, dims: Int
    ) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE speaker_clusters
                    SET displayLabel = ?, totalSeconds = ?, centroid = ?, dims = ?
                    WHERE id = ?
                    """,
                arguments: [displayLabel, totalSeconds, centroid, dims, clusterId])
        }
    }

    public func updateAssignment(
        clusterId: String,
        personId: String?,
        method: SpeakerClusterRecord.AssignmentMethod?,
        confidence: Double?
    ) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE speaker_clusters
                    SET personId = ?, assignmentMethod = ?, assignmentConfidence = ?
                    WHERE id = ?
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
                    SELECT e.segmentId, e.embedding, e.dims, e.windowSeconds,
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
                    SELECT e.segmentId, e.embedding, e.dims, e.windowSeconds,
                           s.chunkIndex, s.localSpeakerLabel, s.clusterId, s.startTime
                    FROM segment_embeddings e
                    JOIN segments s ON s.id = e.segmentId
                    WHERE s.clusterId = ?
                    ORDER BY e.windowSeconds DESC
                    """,
                arguments: [clusterId])
        }
    }
}
