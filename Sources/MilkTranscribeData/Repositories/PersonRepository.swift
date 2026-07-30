import Foundation
import GRDB

public struct PersonRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func insert(_ person: PersonRecord) async throws {
        try validate(person)
        try await db.writer.write { try person.insert($0) }
    }

    public func update(_ person: PersonRecord) async throws {
        try validate(person)
        try await db.writer.write { [person] in try person.update($0) }
    }

    /// Updates only user-editable profile fields, preserving concurrently refreshed voiceprint
    /// centroids and their model metadata.
    public func updateProfile(
        id: String, name: String, colorHex: String?
    ) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: """
                    UPDATE persons
                    SET name = ?, colorHex = ?
                    WHERE id = ?
                    """,
                arguments: [name, colorHex, id])
        }
    }

    /// Replaces only user-editable profile fields while re-reading the row in
    /// the same transaction. Persisted centroids, voiceprints, and their model
    /// provenance are never accepted from the caller or overwritten.
    @discardableResult
    public func updateProfile(_ profile: PersonRecord) async throws -> Bool {
        try await db.writer.write { database in
            guard var stored = try PersonRecord.fetchOne(
                database, key: profile.id)
            else {
                return false
            }
            stored.name = profile.name
            stored.note = profile.note
            stored.aliases = profile.aliases
            stored.colorHex = profile.colorHex
            stored.archivedAt = profile.archivedAt
            try stored.update(database)
            return true
        }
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

    public func voiceprints(
        personId: String, modelId: String? = nil
    ) async throws -> [VoiceprintRecord] {
        if let modelId {
            try ModelIdentifier.requireCurrent(modelId)
        }
        return try await db.reader.read {
            var request = VoiceprintRecord
                .filter(Column("personId") == personId)
                .order(Column("quality").desc)
            if let modelId {
                request = request.filter(Column("modelId") == modelId)
            }
            return try request.fetchAll($0)
        }
    }

    /// 加入 voiceprints 並套用每人上限（淘汰 quality 最低）。
    public func addVoiceprints(_ records: [VoiceprintRecord], capPerPerson: Int = 50) async throws {
        guard let personId = records.first?.personId else { return }
        guard capPerPerson > 0,
            records.allSatisfy({ $0.personId == personId }),
            let modelId = records.first?.modelId,
            records.allSatisfy({ $0.modelId == modelId })
        else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        try ModelIdentifier.requireCurrent(modelId)
        try await db.writer.write { database in
            // A persisted person centroid represents one embedding space. Samples from an
            // older model cannot contribute to the replacement centroid.
            try database.execute(
                sql: "DELETE FROM voiceprints WHERE personId = ? AND modelId != ?",
                arguments: [personId, modelId])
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

    public func setCentroid(
        personId: String, centroid: Data?, dims: Int?, modelId: String?
    ) async throws {
        switch (centroid, dims, modelId) {
        case (nil, nil, nil):
            break
        case (.some, let dims?, let modelId?) where dims > 0:
            try ModelIdentifier.requireCurrent(modelId)
        default:
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        try await db.writer.write {
            try $0.execute(
                sql: """
                    UPDATE persons
                    SET centroid = ?, dims = ?, centroidModelId = ?
                    WHERE id = ?
                    """,
                arguments: [centroid, dims, modelId, personId])
        }
    }

    /// 合併人物：voiceprints、cluster 指派與場景成員資格全部搬到 target，來源刪除。
    /// centroid 重算由呼叫端（IdentityService）負責。
    ///
    /// source 與 target 相同時直接丟錯：那樣的搬移全是 no-op，最後那句
    /// `DELETE FROM persons` 會把 target 自己刪掉——連同它的 voiceprints（CASCADE）
    /// 與 cluster 指派（SET NULL）。DELETE 本身也帶 `id != :target` 護欄，
    /// 不讓這條路徑只靠應用層自律。
    public func merge(
        from sourceId: String, into targetId: String, retainingModelId: String?
    ) async throws {
        if let retainingModelId {
            try ModelIdentifier.requireCurrent(retainingModelId)
        }
        guard sourceId != targetId else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("不可把人物合併到自己")
        }
        try await db.writer.write { database in
            try database.execute(
                sql: "UPDATE voiceprints SET personId = ? WHERE personId = ?",
                arguments: [targetId, sourceId])
            if let retainingModelId {
                try database.execute(
                    sql: "DELETE FROM voiceprints WHERE personId = ? AND modelId != ?",
                    arguments: [targetId, retainingModelId])
            }
            try database.execute(
                sql: "UPDATE speaker_clusters SET personId = ? WHERE personId = ?",
                arguments: [targetId, sourceId])
            // 場景成員資格是人工維護的名單，搬移而非丟棄；target 已在該場景時忽略。
            try database.execute(
                sql: """
                    INSERT OR IGNORE INTO collection_members (collectionId, personId, addedAt)
                    SELECT collectionId, :target, addedAt
                    FROM collection_members WHERE personId = :source
                    """,
                arguments: ["target": targetId, "source": sourceId])
            try database.execute(
                sql: "DELETE FROM collection_members WHERE personId = ?",
                arguments: [sourceId])
            // 「我自己」最多一位。把 source 是 me 的事實傳給 target，
            // 否則合併會靜默弄丟使用者本人的身分。
            try database.execute(
                sql: """
                    UPDATE persons SET isSelf = 1
                    WHERE id = :target
                      AND EXISTS (
                        SELECT 1 FROM persons WHERE id = :source AND isSelf = 1
                      )
                    """,
                arguments: ["target": targetId, "source": sourceId])
            try database.execute(
                sql: "DELETE FROM persons WHERE id = :source AND id != :target",
                arguments: ["source": sourceId, "target": targetId])
            try database.execute(
                sql: """
                    UPDATE persons SET voiceprintCount =
                      (SELECT COUNT(*) FROM voiceprints WHERE personId = :pid)
                    WHERE id = :pid
                    """,
                arguments: ["pid": targetId])
        }
    }

    private func validate(_ person: PersonRecord) throws {
        switch (person.centroid, person.dims, person.centroidModelId) {
        case (nil, nil, nil):
            return
        case (.some, let dims?, let modelId?) where dims > 0:
            try ModelIdentifier.requireCurrent(modelId)
        default:
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
    }
}
