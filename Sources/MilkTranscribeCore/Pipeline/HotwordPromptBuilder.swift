import Foundation
import MilkTranscribeData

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

    /// 場景實際會送進模型的 hotword 清單（人物姓名＋別稱 ∪ 詞彙表啟用集，已 normalize 與套 cap）。
    ///
    /// 這是**單一事實來源**：`prompt(forCollection:cap:)` 與資料外送告知頁都必須向它取得，
    /// 不得各自重算一份——告知頁顯示的名單與實際送出的 `options.prompt` 一旦漂開，
    /// 在「隱私告知」這個場景是最不能接受的一類 bug。
    public func hotwords(
        forCollection collectionId: String?,
        cap: Int = VocabularyActiveSet.defaultCap
    ) async throws -> [String] {
        let sceneId = collectionId ?? CollectionRecord.defaultId

        var candidates: [String] = []
        for person in try await members(sceneId: sceneId) {
            candidates.append(person.name)
            candidates.append(contentsOf: person.aliases)
        }
        candidates.append(
            contentsOf: try await vocabulary.activeTerms(collectionId: sceneId, cap: cap))
        return Self.normalize(candidates, cap: cap)
    }

    /// 場景會貢獻多少個人物名字（姓名＋別稱，尚未去重與套 cap 前的計數）。
    /// 告知頁用來說「其中 N 個是人名」。
    func personNameCount(
        forCollection collectionId: String?
    ) async throws -> Int {
        let sceneId = collectionId ?? CollectionRecord.defaultId
        var names: [String] = []
        for person in try await members(sceneId: sceneId) {
            names.append(person.name)
            names.append(contentsOf: person.aliases)
        }
        return Self.normalize(names, cap: Int.max).count
    }

    /// Builds the hotword-augmented prompt for a scene, or `nil` when the scene contributes
    /// no terms (so the caller leaves the model on its default prompt). A `nil` collectionId
    /// resolves to the default scene.
    public func prompt(
        forCollection collectionId: String?,
        cap: Int = VocabularyActiveSet.defaultCap
    ) async throws -> String? {
        let hotwords = try await hotwords(forCollection: collectionId, cap: cap)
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
