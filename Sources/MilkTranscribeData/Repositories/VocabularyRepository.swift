import Foundation
import GRDB

/// Pure selection of a scene vocabulary's "active" hotword subset from its full term list.
///
/// A scene may hold unlimited terms, but only a bounded subset is fed to the model as
/// hotwords. Pinned terms are always active (even beyond the cap); the remaining slots are
/// filled by non-pinned terms newest-first. Terms past the cap are kept but unused, and are
/// returned as `overflow` so the UI can show them separately (and let the user pin one to
/// promote it).
public enum VocabularyActiveSet {
    /// Default number of terms fed to the model at once. A scene can store more than this.
    public static let defaultCap = 100

    public static func split(
        _ terms: [CollectionVocabularyRecord], cap: Int = defaultCap
    ) -> (active: [CollectionVocabularyRecord], overflow: [CollectionVocabularyRecord]) {
        let byRecencyDesc: (CollectionVocabularyRecord, CollectionVocabularyRecord) -> Bool = {
            $0.addedAt > $1.addedAt
        }
        let pinned = terms.filter(\.pinned).sorted(by: byRecencyDesc)
        let unpinned = terms.filter { !$0.pinned }.sorted(by: byRecencyDesc)
        let remaining = max(0, cap - pinned.count)
        return (pinned + unpinned.prefix(remaining), Array(unpinned.dropFirst(remaining)))
    }
}

public struct VocabularyRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func fetch(id: String) async throws -> CollectionVocabularyRecord? {
        try await db.reader.read {
            try CollectionVocabularyRecord.fetchOne($0, key: id)
        }
    }

    /// All terms for a scene, pinned first then newest-first (UI order).
    public func list(collectionId: String) async throws -> [CollectionVocabularyRecord] {
        try await db.reader.read { database in
            try CollectionVocabularyRecord
                .filter(Column("collectionId") == collectionId)
                .order(Column("pinned").desc, Column("addedAt").desc)
                .fetchAll(database)
        }
    }

    /// Adds a term (no-op if the scene already has it, case-insensitively deduped by the
    /// caller-normalized string). Returns the resulting record.
    @discardableResult
    public func add(
        collectionId: String, term: String, pinned: Bool = false
    ) async throws -> CollectionVocabularyRecord {
        let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
        return try await db.writer.write { database in
            if let existing = try CollectionVocabularyRecord
                .filter(Column("collectionId") == collectionId && Column("term") == trimmed)
                .fetchOne(database)
            {
                return existing
            }
            let record = CollectionVocabularyRecord(
                collectionId: collectionId, term: trimmed, pinned: pinned)
            try record.insert(database)
            return record
        }
    }

    /// Replaces a scene's entire vocabulary in one transaction (idempotent write-back for
    /// agent curation). Terms already present keep their `addedAt` so recency
    /// ordering is not reset by an unrelated edit; `pinned` is taken from the incoming set.
    public func replaceAll(
        collectionId: String, terms: [(term: String, pinned: Bool)]
    ) async throws {
        try await db.writer.write { database in
            let existing = try CollectionVocabularyRecord
                .filter(Column("collectionId") == collectionId)
                .fetchAll(database)
            let byTerm = Dictionary(existing.map { ($0.term, $0) }, uniquingKeysWith: { a, _ in a })

            try database.execute(
                sql: "DELETE FROM collection_vocabulary WHERE collectionId = ?",
                arguments: [collectionId])

            var seen = Set<String>()
            for item in terms {
                let trimmed = item.term.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty, seen.insert(trimmed).inserted else { continue }
                if var kept = byTerm[trimmed] {
                    kept.pinned = item.pinned
                    try kept.insert(database)
                } else {
                    try CollectionVocabularyRecord(
                        collectionId: collectionId, term: trimmed, pinned: item.pinned
                    ).insert(database)
                }
            }
        }
    }

    public func setPinned(id: String, pinned: Bool) async throws {
        try await db.writer.write { database in
            try database.execute(
                sql: "UPDATE collection_vocabulary SET pinned = ? WHERE id = ?",
                arguments: [pinned, id])
        }
    }

    public func delete(id: String) async throws {
        _ = try await db.writer.write {
            try CollectionVocabularyRecord.deleteOne($0, key: id)
        }
    }

    /// The active hotword terms for a scene (pinned ∪ newest-first up to `cap`).
    public func activeTerms(
        collectionId: String, cap: Int = VocabularyActiveSet.defaultCap
    ) async throws -> [String] {
        let all = try await list(collectionId: collectionId)
        return VocabularyActiveSet.split(all, cap: cap).active.map(\.term)
    }
}
