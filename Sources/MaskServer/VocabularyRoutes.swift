import Foundation
import FlyingFox
import MaskCore
import MaskData

/// One vocabulary term with whether it is currently in the scene's active (fed-as-hotword)
/// subset. Inactive terms are kept but not sent to the model until pinned/promoted.
struct VocabularyTermDTO: Codable {
    var id: String
    var term: String
    var pinned: Bool
    var active: Bool
    var addedAt: Date
}

/// The app user ("me"): the person whose name and aliases seed hotwords in every scene's
/// default context. Onboarding creates/updates it.
struct SelfPersonDTO: Codable {
    var id: String
    var name: String
    var aliases: [String]
}

// MARK: - Scene context (one-shot dump for external agents)

/// Everything about one scene in a single response, so an agent can read it as context and
/// curate the scene's hotwords without issuing N+1 requests. Deliberately unfiltered: the
/// caller slices it locally (jq et al.) rather than the server growing query languages.
struct SceneContextDTO: Codable {
    var scene: SceneInfo
    /// People whose names/aliases seed hotwords for this scene.
    var members: [MemberInfo]
    /// Every term, including ones beyond the active cap (`active: false`).
    var vocabulary: [VocabularyTermDTO]
    /// The exact prompt currently sent to the transcription model (nil = model default).
    var effectiveHotwordPrompt: String?
    var recordings: [RecordingContext]

    struct SceneInfo: Codable {
        var id: String
        var name: String
        var note: String?
        var isDefault: Bool
        var recordingCount: Int
        var totalDurationSeconds: Double
    }

    struct MemberInfo: Codable {
        var id: String
        var name: String
        var aliases: [String]
        var isSelf: Bool
        /// Derived membership: how many of this scene's recordings they were confirmed in.
        var appearsInRecordings: Int
        /// Pre-added but not (yet) derived from any recording.
        var preAddedOnly: Bool
    }

    struct RecordingContext: Codable {
        var id: String
        var title: String
        var durationSeconds: Double
        var sourceType: String
        var createdAt: Date
        var hasTranscript: Bool
        /// nil when `transcripts=none` or the recording has no transcript yet.
        var transcript: [TranscriptLine]?
        var summaries: [SummaryInfo]
    }

    struct TranscriptLine: Codable {
        var start: Double
        var end: Double
        /// Person name when the speaker is confirmed, otherwise the raw cluster label.
        var speaker: String?
        var text: String
    }

    struct SummaryInfo: Codable {
        var template: String
        var content: String
        var stale: Bool
        var createdAt: Date
    }
}

extension MaskHTTPServer {

    func registerVocabularyRoutes(on server: HTTPServer) async {
        // MARK: Scene vocabulary

        await add(server, "GET /v1/collections/:id/vocabulary") { [services] request in
            let id = try Self.param(request, "id")
            let all = try await services.vocabulary.list(collectionId: id)
            let split = VocabularyActiveSet.split(all)
            let activeIds = Set(split.active.map(\.id))
            let dtos = all.map {
                VocabularyTermDTO(
                    id: $0.id, term: $0.term, pinned: $0.pinned,
                    active: activeIds.contains($0.id), addedAt: $0.addedAt)
            }
            return Self.json(dtos)
        }

        await add(server, "POST /v1/collections/:id/vocabulary") { [services] request in
            let id = try Self.param(request, "id")
            guard try await services.collections.fetch(id: id) != nil else {
                throw APIError.notFound("collection \(id)")
            }
            struct AddDTO: Codable {
                var term: String
                var pinned: Bool?
            }
            let body = try await Self.decode(AddDTO.self, from: request)
            let trimmed = body.term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { throw APIError.badRequest("term 不可為空") }
            let record = try await services.vocabulary.add(
                collectionId: id, term: trimmed, pinned: body.pinned ?? false)
            return Self.json(
                VocabularyTermDTO(
                    id: record.id, term: record.term, pinned: record.pinned,
                    active: true, addedAt: record.addedAt),
                status: .created)
        }

        await add(server, "PUT /v1/collections/:id/vocabulary") { [services] request in
            let id = try Self.param(request, "id")
            guard try await services.collections.fetch(id: id) != nil else {
                throw APIError.notFound("collection \(id)")
            }
            struct ReplaceDTO: Codable {
                struct Item: Codable {
                    var term: String
                    var pinned: Bool?
                }
                var terms: [Item]
            }
            let body = try await Self.decode(ReplaceDTO.self, from: request)
            try await services.vocabulary.replaceAll(
                collectionId: id,
                terms: body.terms.map { (term: $0.term, pinned: $0.pinned ?? false) })
            let all = try await services.vocabulary.list(collectionId: id)
            let activeIds = Set(VocabularyActiveSet.split(all).active.map(\.id))
            return Self.json(
                all.map {
                    VocabularyTermDTO(
                        id: $0.id, term: $0.term, pinned: $0.pinned,
                        active: activeIds.contains($0.id), addedAt: $0.addedAt)
                })
        }

        await add(server, "PATCH /v1/vocabulary/:termId") { [services] request in
            let termId = try Self.param(request, "termId")
            struct PinDTO: Codable { var pinned: Bool }
            let body = try await Self.decode(PinDTO.self, from: request)
            try await services.vocabulary.setPinned(id: termId, pinned: body.pinned)
            return HTTPResponse(statusCode: .noContent)
        }

        await add(server, "DELETE /v1/vocabulary/:termId") { [services] request in
            let termId = try Self.param(request, "termId")
            try await services.vocabulary.delete(id: termId)
            return HTTPResponse(statusCode: .noContent)
        }

        // MARK: Scene context — one-shot dump for agents

        await add(server, "GET /v1/collections/:id/context") { [services] request in
            let id = try Self.param(request, "id")
            guard let scene = try await services.collections.fetch(id: id) else {
                throw APIError.notFound("collection \(id)")
            }
            // 唯一的 payload 旋鈕：逐字稿可能很長，讓呼叫端決定要不要拉。
            let includeTranscripts = (Self.query(request, "transcripts") ?? "full") != "none"

            // 成員：衍生（出現過）∪ 預加
            let appearing = try await services.collections.appearingCounts(collectionId: id)
            let appearingCounts = Dictionary(
                appearing.map { ($0.personId, $0.recordingCount) }, uniquingKeysWith: { a, _ in a })
            let preAddedIds = try await services.collections.memberIds(collectionId: id)
            var memberIds = Array(appearingCounts.keys)
            memberIds.append(contentsOf: preAddedIds.filter { appearingCounts[$0] == nil })
            // 預設場景的 hotword 來源是「我」，成員清單也一併帶上，agent 才看得到全貌
            if scene.isDefault, let me = try await services.persons.selfPerson(),
                !memberIds.contains(me.id)
            {
                memberIds.append(me.id)
            }
            var members: [SceneContextDTO.MemberInfo] = []
            for personId in memberIds {
                guard let person = try await services.persons.fetch(id: personId) else { continue }
                members.append(
                    SceneContextDTO.MemberInfo(
                        id: person.id, name: person.name, aliases: person.aliases,
                        isSelf: person.isSelf,
                        appearsInRecordings: appearingCounts[personId] ?? 0,
                        preAddedOnly: appearingCounts[personId] == nil))
            }

            let allTerms = try await services.vocabulary.list(collectionId: id)
            let activeIds = Set(VocabularyActiveSet.split(allTerms).active.map(\.id))
            let vocabulary = allTerms.map {
                VocabularyTermDTO(
                    id: $0.id, term: $0.term, pinned: $0.pinned,
                    active: activeIds.contains($0.id), addedAt: $0.addedAt)
            }
            let effectivePrompt = try? await HotwordPromptBuilder(database: services.database)
                .prompt(forCollection: id)

            // 此場景的錄音（預設場景另外納入未歸屬任何場景的錄音）
            let all = try await services.recordings.list(limit: 10000)
            let sceneRecordings = all.filter {
                $0.collectionId == id || (scene.isDefault && $0.collectionId == nil)
            }

            var recordings: [SceneContextDTO.RecordingContext] = []
            for recording in sceneRecordings {
                var lines: [SceneContextDTO.TranscriptLine]?
                var fingerprint: String?
                if let transcriptId = recording.activeTranscriptId {
                    let segments = try await services.transcripts.segments(
                        transcriptId: transcriptId)
                    fingerprint = Summarizer.fingerprint(
                        transcriptId: transcriptId, segments: segments)
                    if includeTranscripts {
                        // clusterId → 人名（未確認的建議不算指派，退回 cluster 標籤）
                        var speakerNames: [String: String] = [:]
                        for cluster in try await services.speakers.clusters(
                            recordingId: recording.id)
                        {
                            if let personId = cluster.personId,
                                cluster.assignmentMethod != .suggested,
                                let person = try await services.persons.fetch(id: personId)
                            {
                                speakerNames[cluster.id] = person.name
                            } else {
                                speakerNames[cluster.id] = cluster.effectiveLabel
                            }
                        }
                        lines = segments.map { segment in
                            SceneContextDTO.TranscriptLine(
                                start: segment.startTime, end: segment.endTime,
                                speaker: segment.clusterId.flatMap { speakerNames[$0] }
                                    ?? segment.localSpeakerLabel,
                                text: segment.textEdited ?? segment.textProcessed
                                    ?? segment.textRaw)
                        }
                    }
                }
                let summaries = try await services.summaries.list(recordingId: recording.id)
                recordings.append(
                    SceneContextDTO.RecordingContext(
                        id: recording.id, title: recording.title,
                        durationSeconds: recording.durationSeconds,
                        sourceType: recording.sourceType.rawValue,
                        createdAt: recording.createdAt,
                        hasTranscript: recording.activeTranscriptId != nil,
                        transcript: lines,
                        summaries: summaries.map {
                            SceneContextDTO.SummaryInfo(
                                template: $0.template, content: $0.content,
                                stale: fingerprint != $0.transcriptFingerprint,
                                createdAt: $0.createdAt)
                        }))
            }

            return Self.json(
                SceneContextDTO(
                    scene: SceneContextDTO.SceneInfo(
                        id: scene.id, name: scene.name, note: scene.note,
                        isDefault: scene.isDefault,
                        recordingCount: recordings.count,
                        totalDurationSeconds: recordings.reduce(0) { $0 + $1.durationSeconds }),
                    members: members,
                    vocabulary: vocabulary,
                    effectiveHotwordPrompt: effectivePrompt ?? nil,
                    recordings: recordings))
        }

        // MARK: Onboarding — the "me" person

        await add(server, "GET /v1/self") { [services] _ in
            guard let me = try await services.persons.selfPerson() else {
                throw APIError.notFound("尚未設定使用者身分")
            }
            return Self.json(
                SelfPersonDTO(id: me.id, name: me.name, aliases: me.aliases))
        }

        await add(server, "PUT /v1/self") { [services] request in
            struct SelfDTO: Codable {
                var name: String
                var aliases: [String]?
            }
            let body = try await Self.decode(SelfDTO.self, from: request)
            let name = body.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { throw APIError.badRequest("name 不可為空") }
            let aliases = (body.aliases ?? [])
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }

            let (me, created) = try await services.persons.upsertSelf(name: name, aliases: aliases)
            return Self.json(
                SelfPersonDTO(id: me.id, name: me.name, aliases: me.aliases),
                status: created ? .created : .ok)
        }
    }
}
