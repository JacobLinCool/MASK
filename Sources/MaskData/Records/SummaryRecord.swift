import Foundation
import GRDB

/// 一則生成的摘要：每個（錄音, 模板）最多一份，重新生成即覆蓋。
public struct SummaryRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "summaries"

    public var id: String
    public var recordingId: String
    public var template: String
    /// Markdown
    public var content: String
    public var engine: String
    /// 生成當下 transcript 的指紋；不一致代表逐字稿後來改過（摘要過期）。
    public var transcriptFingerprint: String
    public var createdAt: Date

    public init(
        id: String = UUID().uuidString,
        recordingId: String,
        template: String,
        content: String,
        engine: String,
        transcriptFingerprint: String,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.recordingId = recordingId
        self.template = template
        self.content = content
        self.engine = engine
        self.transcriptFingerprint = transcriptFingerprint
        self.createdAt = createdAt
    }
}

public struct SummaryRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func list(recordingId: String) async throws -> [SummaryRecord] {
        try await db.reader.read {
            try SummaryRecord
                .filter(Column("recordingId") == recordingId)
                .order(Column("createdAt").desc)
                .fetchAll($0)
        }
    }

    public func fetch(recordingId: String, template: String) async throws -> SummaryRecord? {
        try await db.reader.read {
            try SummaryRecord
                .filter(Column("recordingId") == recordingId)
                .filter(Column("template") == template)
                .fetchOne($0)
        }
    }

    /// upsert：同（recording, template）覆蓋。
    public func upsert(_ record: SummaryRecord) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: "DELETE FROM summaries WHERE recordingId = ? AND template = ?",
                arguments: [record.recordingId, record.template])
            try record.insert(database)
        }
    }

    public func delete(recordingId: String, template: String) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: "DELETE FROM summaries WHERE recordingId = ? AND template = ?",
                arguments: [recordingId, template])
        }
    }
}
