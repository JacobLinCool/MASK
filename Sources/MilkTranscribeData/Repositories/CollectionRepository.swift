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

    /// 刪除一般場景。預設場景不可刪除——它是 `collectionId == nil` 的錄音的歸屬，
    /// 且 `collection_vocabulary` 是 CASCADE，刪掉等於無聲清空整份 hotword 詞彙表。
    ///
    /// 守則放在這一層是刻意的：facade 已經擋過一次，但 HTTP 層曾經繞過 facade
    /// 直接打 repository。讀＋刪在同一個 write transaction 內，無 TOCTOU。
    /// 丟錯而不是靜默 no-op——靜默的話 HTTP 會回 204 說「刪掉了」，那是說謊。
    public func delete(id: String) async throws {
        try await db.writer.write { database in
            guard let record = try CollectionRecord.fetchOne(database, key: id) else {
                return  // 不存在＝no-op，維持既有語義（路由自己有 404 守則）
            }
            guard !record.isDefault, record.id != CollectionRecord.defaultId else {
                throw MilkTranscribeDataError.defaultCollectionImmutable
            }
            _ = try record.delete(database)
        }
    }

    /// Idempotently seeds the always-present default scene. Called at startup (like
    /// `ensurePersonColors`). `name` is a fallback label; UI may localize by `isDefault`.
    @discardableResult
    public func ensureDefaultScene(name: String = "Personal") async throws -> CollectionRecord {
        try await db.writer.write { database in
            if let existing = try CollectionRecord.fetchOne(database, key: CollectionRecord.defaultId) {
                return existing
            }
            let scene = CollectionRecord(
                id: CollectionRecord.defaultId, name: name, isDefault: true)
            try scene.insert(database)
            return scene
        }
    }

    public func memberIds(collectionId: String) async throws -> [String] {
        try await db.reader.read {
            try String.fetchAll(
                $0,
                sql: "SELECT personId FROM collection_members WHERE collectionId = ? ORDER BY addedAt",
                arguments: [collectionId])
        }
    }

    /// Idempotently adds one preselected member without replacing concurrent membership edits.
    public func addMember(collectionId: String, personId: String) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: """
                    INSERT OR IGNORE INTO collection_members (collectionId, personId, addedAt)
                    VALUES (?, ?, ?)
                    """,
                arguments: [collectionId, personId, Date()])
        }
    }

    /// Idempotently removes one preselected member without replacing the rest of the set.
    public func removeMember(collectionId: String, personId: String) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: """
                    DELETE FROM collection_members
                    WHERE collectionId = ? AND personId = ?
                    """,
                arguments: [collectionId, personId])
        }
    }

    /// 衍生成員的出現次數（場景詳情 UI 用：「出現於 N 段錄音」）。
    public struct AppearingMember: Sendable, FetchableRecord, Codable {
        public var personId: String
        public var recordingCount: Int
    }

    public func appearingCounts(collectionId: String) async throws -> [AppearingMember] {
        try await db.reader.read { database in
            try AppearingMember.fetchAll(
                database,
                sql: """
                    SELECT c.personId AS personId,
                           COUNT(DISTINCT c.recordingId) AS recordingCount
                    FROM speaker_clusters c
                    JOIN recordings r ON r.id = c.recordingId
                    WHERE r.collectionId = ? AND c.personId IS NOT NULL
                      AND c.assignmentMethod IN ('auto','manual')
                    GROUP BY c.personId
                    """,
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
