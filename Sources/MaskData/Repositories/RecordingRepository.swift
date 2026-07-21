import Foundation
import GRDB

public struct RecordingRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func insert(_ record: RecordingRecord) async throws {
        try await db.writer.write { try record.insert($0) }
    }

    public func update(_ record: RecordingRecord) async throws {
        var updated = record
        updated.updatedAt = Date()
        try await db.writer.write { [updated] in try updated.update($0) }
    }

    public func fetch(id: String) async throws -> RecordingRecord? {
        try await db.reader.read { try RecordingRecord.fetchOne($0, key: id) }
    }

    public func list(limit: Int = 200) async throws -> [RecordingRecord] {
        try await db.reader.read {
            try RecordingRecord
                .order(Column("createdAt").desc)
                .limit(limit)
                .fetchAll($0)
        }
    }

    public func delete(id: String) async throws {
        _ = try await db.writer.write { try RecordingRecord.deleteOne($0, key: id) }
    }

    /// 全部錄音 id（孤兒檔清掃用）。
    public func allIds() async throws -> [String] {
        try await db.reader.read {
            try String.fetchAll($0, sql: "SELECT id FROM recordings")
        }
    }
}
