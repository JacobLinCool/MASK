import Foundation
import GRDB

public struct StatsOverview: Sendable, Equatable, Codable {
    public var recordingCount: Int
    public var totalDurationSeconds: Double
    public var totalCharCount: Int
    public var personCount: Int
}

public struct PersonStats: Sendable, Equatable, Codable {
    public var personId: String
    public var name: String
    public var seconds: Double
    public var charCount: Int
    public var recordingCount: Int
}

public struct CollectionStats: Sendable, Equatable, Codable {
    public var collectionId: String
    public var name: String
    public var recordingCount: Int
    public var totalSeconds: Double
    public var totalCharCount: Int
    public var memberCount: Int
}

public struct StatsRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    /// 每人發言統計（只計 active transcript）。collectionId 有值時限縮該 collection 的錄音。
    public func personStats(collectionId: String? = nil) async throws -> [PersonStats] {
        try await db.reader.read { database in
            let filter = collectionId != nil ? "AND r.collectionId = :collectionId" : ""
            let rows = try Row.fetchAll(
                database,
                sql: """
                    SELECT p.id AS personId, p.name AS name,
                           COALESCE(SUM(s.endTime - s.startTime), 0) AS seconds,
                           COALESCE(SUM(s.charCount), 0) AS chars,
                           COUNT(DISTINCT r.id) AS recordings
                    FROM persons p
                    JOIN speaker_clusters c ON c.personId = p.id
                      AND c.assignmentMethod IN ('auto','manual')
                    JOIN segments s ON s.clusterId = c.id
                    JOIN transcripts t ON t.id = s.transcriptId
                    JOIN recordings r ON r.id = t.recordingId AND r.activeTranscriptId = t.id
                    WHERE p.archivedAt IS NULL \(filter)
                    GROUP BY p.id
                    ORDER BY seconds DESC
                    """,
                arguments: collectionId.map { ["collectionId": $0] } ?? [:])
            return rows.map {
                PersonStats(
                    personId: $0["personId"], name: $0["name"],
                    seconds: $0["seconds"], charCount: $0["chars"],
                    recordingCount: $0["recordings"])
            }
        }
    }

    public func collectionStats() async throws -> [CollectionStats] {
        try await db.reader.read { database in
            let rows = try Row.fetchAll(
                database,
                sql: """
                    SELECT col.id AS collectionId, col.name AS name,
                           COUNT(DISTINCT r.id) AS recordings,
                           COALESCE(SUM(r.durationSeconds), 0) AS totalSeconds,
                           (SELECT COUNT(*) FROM collection_members m
                             WHERE m.collectionId = col.id) AS members,
                           COALESCE((
                             SELECT SUM(s.charCount) FROM segments s
                             JOIN transcripts t ON t.id = s.transcriptId
                             JOIN recordings r2 ON r2.id = t.recordingId
                               AND r2.activeTranscriptId = t.id
                             WHERE r2.collectionId = col.id
                           ), 0) AS chars
                    FROM collections col
                    LEFT JOIN recordings r ON r.collectionId = col.id
                    GROUP BY col.id
                    ORDER BY col.name
                    """)
            return rows.map {
                CollectionStats(
                    collectionId: $0["collectionId"], name: $0["name"],
                    recordingCount: $0["recordings"], totalSeconds: $0["totalSeconds"],
                    totalCharCount: $0["chars"], memberCount: $0["members"])
            }
        }
    }

    /// 總覽統計：只計 active transcript 的 segments，避免重轉錄歷史重複計算。
    public func overview() async throws -> StatsOverview {
        try await db.reader.read { database in
            let recordingCount =
                try Int.fetchOne(database, sql: "SELECT COUNT(*) FROM recordings") ?? 0
            let totalDuration =
                try Double.fetchOne(
                    database, sql: "SELECT COALESCE(SUM(durationSeconds), 0) FROM recordings") ?? 0
            let totalChars =
                try Int.fetchOne(
                    database,
                    sql: """
                        SELECT COALESCE(SUM(s.charCount), 0)
                        FROM segments s
                        JOIN transcripts t ON t.id = s.transcriptId
                        JOIN recordings r ON r.id = t.recordingId AND r.activeTranscriptId = t.id
                        """) ?? 0
            let personCount =
                try Int.fetchOne(
                    database, sql: "SELECT COUNT(*) FROM persons WHERE archivedAt IS NULL") ?? 0
            return StatsOverview(
                recordingCount: recordingCount,
                totalDurationSeconds: totalDuration,
                totalCharCount: totalChars,
                personCount: personCount
            )
        }
    }
}
