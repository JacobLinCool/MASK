import Foundation
import GRDB

public struct PersonRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func insert(_ person: PersonRecord) async throws {
        try await db.writer.write { try person.insert($0) }
    }

    public func update(_ person: PersonRecord) async throws {
        try await db.writer.write { [person] in try person.update($0) }
    }

    public func fetch(id: String) async throws -> PersonRecord? {
        try await db.reader.read { try PersonRecord.fetchOne($0, key: id) }
    }

    public func list(includeArchived: Bool = false) async throws -> [PersonRecord] {
        try await db.reader.read { database in
            var request = PersonRecord.order(Column("name"))
            if !includeArchived {
                request = request.filter(Column("archivedAt") == nil)
            }
            return try request.fetchAll(database)
        }
    }

    public func delete(id: String) async throws {
        _ = try await db.writer.write { try PersonRecord.deleteOne($0, key: id) }
    }

    /// The app user ("me"), if onboarding has created one. At most one exists.
    public func selfPerson() async throws -> PersonRecord? {
        try await db.reader.read { database in
            try PersonRecord
                .filter(Column("isSelf") == true && Column("archivedAt") == nil)
                .fetchOne(database)
        }
    }

    /// Creates or updates the single "self" (me) person. Returns whether it was newly created.
    @discardableResult
    public func upsertSelf(
        name: String, aliases: [String]
    ) async throws -> (person: PersonRecord, created: Bool) {
        try await db.writer.write { database in
            if var existing = try PersonRecord
                .filter(Column("isSelf") == true && Column("archivedAt") == nil)
                .fetchOne(database)
            {
                existing.name = name
                existing.aliases = aliases
                try existing.update(database)
                return (existing, false)
            }
            let me = PersonRecord(name: name, aliases: aliases, isSelf: true)
            try me.insert(database)
            return (me, true)
        }
    }

    /// 場景「預先加入」的人物（collection_members 表；成員主體是衍生的，見 appearing）。
    public func members(ofCollection collectionId: String) async throws -> [PersonRecord] {
        try await db.reader.read { database in
            try PersonRecord.fetchAll(
                database,
                sql: """
                    SELECT p.* FROM persons p
                    JOIN collection_members m ON m.personId = p.id
                    WHERE m.collectionId = ? AND p.archivedAt IS NULL
                    ORDER BY p.name
                    """,
                arguments: [collectionId])
        }
    }

    /// 場景的衍生成員：曾在此場景的錄音中被確認（auto／manual）的人物。
    /// 成員名單從錄音「長」出來，不需手動維護。
    public func appearing(inCollection collectionId: String) async throws -> [PersonRecord] {
        try await db.reader.read { database in
            try PersonRecord.fetchAll(
                database,
                sql: """
                    SELECT DISTINCT p.* FROM persons p
                    JOIN speaker_clusters c ON c.personId = p.id
                      AND c.assignmentMethod IN ('auto','manual')
                    JOIN recordings r ON r.id = c.recordingId
                    WHERE r.collectionId = ? AND p.archivedAt IS NULL
                    ORDER BY p.name
                    """,
                arguments: [collectionId])
        }
    }

    // MARK: - Voiceprints

    public func voiceprints(personId: String) async throws -> [VoiceprintRecord] {
        try await db.reader.read {
            try VoiceprintRecord
                .filter(Column("personId") == personId)
                .order(Column("quality").desc)
                .fetchAll($0)
        }
    }

    /// 加入 voiceprints 並套用每人上限（淘汰 quality 最低）。
    public func addVoiceprints(_ records: [VoiceprintRecord], capPerPerson: Int = 50) async throws {
        guard let personId = records.first?.personId else { return }
        try await db.writer.write { database in
            for record in records {
                try record.insert(database)
            }
            try database.execute(
                sql: """
                    DELETE FROM voiceprints WHERE personId = :pid AND id NOT IN (
                      SELECT id FROM voiceprints WHERE personId = :pid
                      ORDER BY quality DESC, createdAt DESC LIMIT :cap
                    )
                    """,
                arguments: ["pid": personId, "cap": capPerPerson])
            try database.execute(
                sql: """
                    UPDATE persons SET voiceprintCount =
                      (SELECT COUNT(*) FROM voiceprints WHERE personId = :pid)
                    WHERE id = :pid
                    """,
                arguments: ["pid": personId])
        }
    }

    public func deleteVoiceprint(id: String) async throws {
        try await db.writer.write { database in
            guard let record = try VoiceprintRecord.fetchOne(database, key: id) else { return }
            try record.delete(database)
            try database.execute(
                sql: """
                    UPDATE persons SET voiceprintCount =
                      (SELECT COUNT(*) FROM voiceprints WHERE personId = :pid)
                    WHERE id = :pid
                    """,
                arguments: ["pid": record.personId])
        }
    }

    public func setCentroid(personId: String, centroid: Data?, dims: Int?) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: "UPDATE persons SET centroid = ?, dims = ? WHERE id = ?",
                arguments: [centroid, dims, personId])
        }
    }

    /// 合併人物：voiceprints 與 cluster 指派全部搬到 target，來源刪除。
    /// centroid 重算由呼叫端（IdentityService）負責。
    public func merge(from sourceId: String, into targetId: String) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: "UPDATE voiceprints SET personId = ? WHERE personId = ?",
                arguments: [targetId, sourceId])
            try database.execute(
                sql: "UPDATE speaker_clusters SET personId = ? WHERE personId = ?",
                arguments: [targetId, sourceId])
            try database.execute(
                sql: "DELETE FROM collection_members WHERE personId = ?",
                arguments: [sourceId])
            try database.execute(
                sql: "DELETE FROM persons WHERE id = ?", arguments: [sourceId])
            try database.execute(
                sql: """
                    UPDATE persons SET voiceprintCount =
                      (SELECT COUNT(*) FROM voiceprints WHERE personId = :pid)
                    WHERE id = :pid
                    """,
                arguments: ["pid": targetId])
        }
    }
}
