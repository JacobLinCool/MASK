import Foundation
import GRDB

public struct CollectionRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func insert(_ collection: CollectionRecord) async throws {
        try await db.writer.write { try collection.insert($0) }
    }

    public func update(_ collection: CollectionRecord) async throws {
        try await db.writer.write { [collection] in try collection.update($0) }
    }

    public func fetch(id: String) async throws -> CollectionRecord? {
        try await db.reader.read { try CollectionRecord.fetchOne($0, key: id) }
    }

    public func list() async throws -> [CollectionRecord] {
        try await db.reader.read {
            try CollectionRecord.order(Column("name")).fetchAll($0)
        }
    }

    public func delete(id: String) async throws {
        _ = try await db.writer.write { try CollectionRecord.deleteOne($0, key: id) }
    }

    public func memberIds(collectionId: String) async throws -> [String] {
        try await db.reader.read {
            try String.fetchAll(
                $0,
                sql: "SELECT personId FROM collection_members WHERE collectionId = ? ORDER BY addedAt",
                arguments: [collectionId])
        }
    }

    public func setMembers(collectionId: String, personIds: [String]) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: "DELETE FROM collection_members WHERE collectionId = ?",
                arguments: [collectionId])
            for personId in personIds {
                try CollectionMemberRecord(collectionId: collectionId, personId: personId)
                    .insert(database)
            }
        }
    }
}
