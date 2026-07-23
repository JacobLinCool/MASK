import Foundation
import MaskData

/// Assembles the MOSS decoding prompt (transcription instruction + hotword hints) for a
/// scene. Hotwords come from two sources: the scene's people (member names + aliases) and
/// the scene's vocabulary active-set. A custom prompt fully replaces the model default, so
/// the canonical timestamped-diarization instruction is always included.
///
/// Empirically (see docs/research/2026-07-23-moss-hotword-context.md) absent hotwords cause
/// zero injection, so feeding a scene's whole list is safe; the total is nonetheless bounded
/// to keep bias effective. People are listed first so the scene's participants are never
/// crowded out by vocabulary.
public struct HotwordPromptBuilder: Sendable {
    /// The canonical MOSS timestamped-diarization instruction (matches the model default).
    static let instruction = """
        Transcribe the audio into text. Start each segment with the start timestamp and \
        speaker label ([S01], [S02], [S03], ...), write the corresponding spoken content, \
        and end each segment with the ending timestamp to clearly mark the segment range.
        """

    private let vocabulary: VocabularyRepository
    private let persons: PersonRepository

    public init(database: AppDatabase) {
        self.vocabulary = VocabularyRepository(database)
        self.persons = PersonRepository(database)
    }

    /// Builds the hotword-augmented prompt for a scene, or `nil` when the scene contributes
    /// no terms (so the caller leaves the model on its default prompt). A `nil` collectionId
    /// resolves to the default scene.
    public func prompt(
        forCollection collectionId: String?,
        cap: Int = VocabularyActiveSet.defaultCap
    ) async throws -> String? {
        let sceneId = collectionId ?? CollectionRecord.defaultId

        var candidates: [String] = []
        for person in try await members(sceneId: sceneId) {
            candidates.append(person.name)
            candidates.append(contentsOf: person.aliases)
        }
        candidates.append(contentsOf: try await vocabulary.activeTerms(collectionId: sceneId, cap: cap))

        let hotwords = Self.normalize(candidates, cap: cap)
        guard !hotwords.isEmpty else { return nil }
        return Self.instruction + " Hotwords: " + hotwords.joined(separator: ", ")
    }

    /// Scene participants whose names seed hotwords. The default scene contributes only the
    /// "me" person (it would otherwise accumulate everyone ever recorded); a specific scene
    /// contributes its derived ∪ pre-added members.
    private func members(sceneId: String) async throws -> [PersonRecord] {
        if sceneId == CollectionRecord.defaultId {
            return try await persons.selfPerson().map { [$0] } ?? []
        }
        let derived = try await persons.appearing(inCollection: sceneId)
        let preAdded = try await persons.members(ofCollection: sceneId)
        var seen = Set<String>()
        return (derived + preAdded).filter { seen.insert($0.id).inserted }
    }

    /// Trims, drops empties, dedupes case-insensitively (preserving first-seen order), and
    /// caps the total.
    static func normalize(_ terms: [String], cap: Int) -> [String] {
        var seen = Set<String>()
        var out: [String] = []
        for term in terms {
            let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed.lowercased()).inserted else { continue }
            out.append(trimmed)
            if out.count >= cap { break }
        }
        return out
    }
}
