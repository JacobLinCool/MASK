import Foundation
import GRDB

public struct TranscriptRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    /// 寫入 transcript 與全部 segments，並把它設為該 recording 的 active transcript。
    /// 單一 transaction：任何一步失敗全部回滾。
    public func insertTranscript(
        _ transcript: TranscriptRecord,
        segments: [SegmentRecord]
    ) async throws {
        try await db.writer.write { database in
            try transcript.insert(database)
            for segment in segments {
                try segment.insert(database)
            }
            try database.execute(
                sql: "UPDATE recordings SET activeTranscriptId = ?, updatedAt = ? WHERE id = ?",
                arguments: [transcript.id, Date(), transcript.recordingId]
            )
        }
    }

    public func fetchTranscript(id: String) async throws -> TranscriptRecord? {
        try await db.reader.read { try TranscriptRecord.fetchOne($0, key: id) }
    }

    /// 重新轉錄時的下游重置：刪除該錄音全部 transcripts（FK cascade 連帶 segments 與
    /// segment_embeddings；voiceprints.sourceSegmentId SET NULL、聲紋本體保留）並清
    /// activeTranscriptId。單一 transaction。
    public func deleteAll(recordingId: String) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: "UPDATE recordings SET activeTranscriptId = NULL, updatedAt = ? WHERE id = ?",
                arguments: [Date(), recordingId])
            try database.execute(
                sql: "DELETE FROM transcripts WHERE recordingId = ?",
                arguments: [recordingId])
        }
    }

    public func transcripts(recordingId: String) async throws -> [TranscriptRecord] {
        try await db.reader.read {
            try TranscriptRecord
                .filter(Column("recordingId") == recordingId)
                .order(Column("createdAt").desc)
                .fetchAll($0)
        }
    }

    public func segments(
        transcriptId: String,
        offset: Int = 0,
        limit: Int? = nil
    ) async throws -> [SegmentRecord] {
        try await db.reader.read {
            var request = SegmentRecord
                .filter(Column("transcriptId") == transcriptId)
                .order(Column("idx"))
            if offset > 0 || limit != nil {
                request = request.limit(limit ?? Int.max, offset: offset)
            }
            return try request.fetchAll($0)
        }
    }

    public func updateSegmentText(id: String, textEdited: String?) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: "UPDATE segments SET textEdited = ? WHERE id = ?",
                arguments: [textEdited, id]
            )
        }
    }

    public func fetchSegment(id: String) async throws -> SegmentRecord? {
        try await db.reader.read { try SegmentRecord.fetchOne($0, key: id) }
    }

    /// 人工修正片段時間邊界。重跑轉錄會整份重建（依設計），重跑辨識不動時間。
    public func updateSegmentTiming(
        id: String, startTime: Double, endTime: Double
    ) async throws {
        guard endTime > startTime else {
            throw MaskDataError.invalidTiming(start: startTime, end: endTime)
        }
        try await db.writer.write {
            try $0.execute(
                sql: "UPDATE segments SET startTime = ?, endTime = ? WHERE id = ?",
                arguments: [startTime, endTime, id])
        }
    }

    /// 寫入後處理結果：全部 segment 的 textProcessed ＋ transcript 的 chain 記錄，單一 transaction。
    public func updateProcessedTexts(
        transcriptId: String,
        chain: [String],
        updates: [(segmentId: String, processed: String?)]
    ) async throws {
        let chainJSON =
            (try? JSONEncoder().encode(chain)).map { String(decoding: $0, as: UTF8.self) } ?? "[]"
        try await db.writer.write { database in
            for (segmentId, processed) in updates {
                try database.execute(
                    sql: "UPDATE segments SET textProcessed = ? WHERE id = ?",
                    arguments: [processed, segmentId]
                )
            }
            try database.execute(
                sql: "UPDATE transcripts SET postprocessChain = ? WHERE id = ?",
                arguments: [chainJSON, transcriptId]
            )
        }
    }
}
