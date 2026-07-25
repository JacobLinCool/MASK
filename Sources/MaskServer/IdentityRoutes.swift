import FlyingFox
import Foundation
import MaskCore
import MaskData

// MARK: - DTOs

struct SpeakerClusterDTO: Codable {
    var id: String
    var label: String
    var totalSeconds: Double
    var personId: String?
    var personName: String?
    var assignmentMethod: String?
    var confidence: Double?

    init(_ record: SpeakerClusterRecord, personName: String?) {
        id = record.id
        label = record.effectiveLabel
        totalSeconds = record.totalSeconds
        personId = record.personId
        self.personName = personName
        assignmentMethod = record.assignmentMethod?.rawValue
        confidence = record.assignmentConfidence
    }
}

struct PersonDTO: Codable {
    var id: String
    var name: String
    var note: String?
    /// 別稱／綽號：與 name 一同餵給模型當 hotword
    var aliases: [String]
    /// 是否為 app 使用者本人（onboarding 建立）
    var isSelf: Bool
    var colorHex: String?
    var voiceprintCount: Int
    var archived: Bool
    var createdAt: Date

    init(_ record: PersonRecord) {
        id = record.id
        name = record.name
        note = record.note
        aliases = record.aliases
        isSelf = record.isSelf
        colorHex = record.colorHex
        voiceprintCount = record.voiceprintCount
        archived = record.archivedAt != nil
        createdAt = record.createdAt
    }
}

struct CollectionDTO: Codable {
    var id: String
    var name: String
    var note: String?
    /// 預先加入的人物（collection_members）
    var memberIds: [String]
    /// 衍生成員：曾在此場景錄音中被確認的人物（自動，不可移除）
    var appearingPersonIds: [String] = []
    /// 預設場景：不可刪除，且是 collectionId 為 null 的錄音的歸屬與 hotword 詞彙表落腳處
    var isDefault: Bool = false
    var createdAt: Date
}

// MARK: - Routes

extension MaskHTTPServer {

    func registerIdentityRoutes(on server: HTTPServer) async {
        // 語者（clusters）
        await add(server, "GET /v1/recordings/:id/speakers") { [services] request in
            let id = try Self.param(request, "id")
            guard try await services.recordings.fetch(id: id) != nil else {
                throw APIError.notFound("錄音 \(id)")
            }
            let clusters = try await services.speakers.clusters(recordingId: id)
            var dtos: [SpeakerClusterDTO] = []
            for cluster in clusters {
                var personName: String?
                if let personId = cluster.personId {
                    personName = try await services.persons.fetch(id: personId)?.name
                }
                dtos.append(SpeakerClusterDTO(cluster, personName: personName))
            }
            return Self.json(dtos)
        }
        await add(server, "POST /v1/speakers/:clusterId/assign") { [services] request in
            let clusterId = try Self.param(request, "clusterId")
            struct AssignDTO: Codable {
                var personId: String?
                var newPersonName: String?
            }
            let body = try await Self.decode(AssignDTO.self, from: request)
            let personId = try await services.identity.assign(
                clusterId: clusterId, personId: body.personId, newPersonName: body.newPersonName)
            guard let cluster = try await services.speakers.fetchCluster(id: clusterId) else {
                throw APIError.notFound("cluster \(clusterId)")
            }
            let personName = try await services.persons.fetch(id: personId)?.name
            return Self.json(SpeakerClusterDTO(cluster, personName: personName))
        }
        await add(server, "DELETE /v1/speakers/:clusterId/assign") { [services] request in
            let clusterId = try Self.param(request, "clusterId")
            try await services.identity.unassign(clusterId: clusterId)
            return HTTPResponse(statusCode: .noContent)
        }

        // MARK: 人工編修（每一項自動結果都要能被覆寫）

        /// 人工替語者改名；label 省略或空字串＝還原成自動標籤。
        await add(server, "PATCH /v1/speakers/:clusterId") { [services] request in
            let clusterId = try Self.param(request, "clusterId")
            struct RenameDTO: Codable { var label: String? }
            let body = try await Self.decode(RenameDTO.self, from: request)
            try await services.renameSpeaker(clusterId: clusterId, label: body.label)
            guard let cluster = try await services.speakers.fetchCluster(id: clusterId) else {
                throw APIError.notFound("cluster \(clusterId)")
            }
            let personName = try await services.persons.fetch(id: cluster.personId ?? "")?.name
            return Self.json(SpeakerClusterDTO(cluster, personName: personName))
        }

        /// 模型漏掉某位語者時人工新增，之後可把句子搬進來。
        await add(server, "POST /v1/recordings/:id/speakers") { [services] request in
            let recordingId = try Self.param(request, "id")
            struct CreateDTO: Codable { var label: String }
            let body = try await Self.decode(CreateDTO.self, from: request)
            let cluster = try await services.addSpeaker(
                recordingId: recordingId, label: body.label)
            return Self.json(SpeakerClusterDTO(cluster, personName: nil), status: .created)
        }

        /// 改單一句子的語者。clusterId 省略／null＝解除指派。
        await add(server, "PUT /v1/segments/:id/speaker") { [services] request in
            let segmentId = try Self.param(request, "id")
            struct SpeakerDTO: Codable { var clusterId: String? }
            let body = try await Self.decode(SpeakerDTO.self, from: request)
            try await services.setSegmentSpeaker(
                segmentId: segmentId, clusterId: body.clusterId)
            guard let updated = try await services.transcripts.fetchSegment(id: segmentId) else {
                throw APIError.notFound("segment \(segmentId)")
            }
            return Self.json(SegmentDTO(updated))
        }

        /// 接受／駁回系統對某句語者的提案；兩者都會把該句鎖成人工結果。
        await add(server, "POST /v1/segments/:id/speaker/suggestion") { [services] request in
            let segmentId = try Self.param(request, "id")
            struct ResolveDTO: Codable { var accept: Bool }
            let body = try await Self.decode(ResolveDTO.self, from: request)
            try await services.resolveSegmentSuggestion(
                segmentId: segmentId, accept: body.accept)
            guard let updated = try await services.transcripts.fetchSegment(id: segmentId) else {
                throw APIError.notFound("segment \(segmentId)")
            }
            return Self.json(SegmentDTO(updated))
        }

        /// 人工修正片段時間邊界。
        await add(server, "PUT /v1/segments/:id/timing") { [services] request in
            let segmentId = try Self.param(request, "id")
            struct TimingDTO: Codable {
                var startTime: Double
                var endTime: Double
            }
            let body = try await Self.decode(TimingDTO.self, from: request)
            try await services.setSegmentTiming(
                segmentId: segmentId, startTime: body.startTime, endTime: body.endTime)
            guard let updated = try await services.transcripts.fetchSegment(id: segmentId) else {
                throw APIError.notFound("segment \(segmentId)")
            }
            return Self.json(SegmentDTO(updated))
        }
        await add(server, "POST /v1/recordings/:id/identify") { [services] request in
            let id = try Self.param(request, "id")
            let jobId = try await services.orchestrator.enqueueIdentify(recordingId: id)
            struct JobIdDTO: Codable { var jobId: String }
            return Self.json(JobIdDTO(jobId: jobId), status: .accepted)
        }
        await add(server, "POST /v1/recordings/:id/retranscribe") { [services] request in
            let id = try Self.param(request, "id")
            let jobId = try await services.orchestrator.enqueueRetranscribe(recordingId: id)
            struct JobIdDTO: Codable { var jobId: String }
            return Self.json(JobIdDTO(jobId: jobId), status: .accepted)
        }

        // 人物
        await add(server, "GET /v1/persons") { [services] request in
            let includeArchived = Self.query(request, "includeArchived") == "true"
            let persons = try await services.persons.list(includeArchived: includeArchived)
            return Self.json(persons.map(PersonDTO.init))
        }
        await add(server, "POST /v1/persons") { [services] request in
            struct CreateDTO: Codable {
                var name: String
                var note: String?
                var colorHex: String?
            }
            let body = try await Self.decode(CreateDTO.self, from: request)
            guard !body.name.isEmpty else { throw APIError.badRequest("name 不可為空") }
            let colorHex: String?
            if let provided = body.colorHex {
                colorHex = provided
            } else {
                colorHex = try? await services.identity.nextPersonColor()
            }
            let person = PersonRecord(name: body.name, note: body.note, colorHex: colorHex)
            try await services.persons.insert(person)
            return Self.json(PersonDTO(person), status: .created)
        }
        // 注意：要在 GET /v1/persons/:id 之前註冊，否則被 :id 攔截
        await add(server, "GET /v1/persons/embedding-space") { [services] request in
            let ids =
                Self.query(request, "ids")?
                .split(separator: ",").map(String.init) ?? []
            let result = try await services.identity.embeddingSpace(personIds: ids)
            return Self.json(result)
        }
        await add(server, "GET /v1/persons/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard let person = try await services.persons.fetch(id: id) else {
                throw APIError.notFound("人物 \(id)")
            }
            return Self.json(PersonDTO(person))
        }
        await add(server, "PATCH /v1/persons/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard var person = try await services.persons.fetch(id: id) else {
                throw APIError.notFound("人物 \(id)")
            }
            struct PatchDTO: Codable {
                var name: String?
                var note: String?
                var aliases: [String]?
                var colorHex: String?
                var archived: Bool?
            }
            let body = try await Self.decode(PatchDTO.self, from: request)
            if let name = body.name, !name.isEmpty { person.name = name }
            if let note = body.note { person.note = note.isEmpty ? nil : note }
            if let aliases = body.aliases {
                // 整組取代（空陣列＝清空）；trim 後去掉空字串
                person.aliases = aliases
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
            }
            if let colorHex = body.colorHex { person.colorHex = colorHex }
            if let archived = body.archived {
                person.archivedAt = archived ? Date() : nil
            }
            try await services.persons.update(person)
            return Self.json(PersonDTO(person))
        }
        await add(server, "DELETE /v1/persons/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard try await services.persons.fetch(id: id) != nil else {
                throw APIError.notFound("人物 \(id)")
            }
            try await services.persons.delete(id: id)
            return HTTPResponse(statusCode: .noContent)
        }
        await add(server, "POST /v1/persons/:id/merge") { [services] request in
            let targetId = try Self.param(request, "id")
            struct MergeDTO: Codable { var sourceId: String }
            let body = try await Self.decode(MergeDTO.self, from: request)
            guard try await services.persons.fetch(id: targetId) != nil,
                try await services.persons.fetch(id: body.sourceId) != nil
            else { throw APIError.notFound("人物") }
            try await services.identity.mergePersons(from: body.sourceId, into: targetId)
            let person = try await services.persons.fetch(id: targetId)!
            return Self.json(PersonDTO(person))
        }
        await add(server, "GET /v1/persons/:id/voiceprints") { [services] request in
            let id = try Self.param(request, "id")
            struct VoiceprintDTO: Codable {
                var id: String
                var quality: Double
                var sourceRecordingId: String?
                var createdAt: Date
            }
            let prints = try await services.persons.voiceprints(personId: id)
            return Self.json(
                prints.map {
                    VoiceprintDTO(
                        id: $0.id, quality: $0.quality,
                        sourceRecordingId: $0.sourceRecordingId, createdAt: $0.createdAt)
                })
        }
        await add(server, "DELETE /v1/voiceprints/:id") { [services] request in
            let id = try Self.param(request, "id")
            try await services.persons.deleteVoiceprint(id: id)
            return HTTPResponse(statusCode: .noContent)
        }

        // Collections
        await add(server, "GET /v1/collections") { [services] _ in
            var dtos: [CollectionDTO] = []
            for collection in try await services.collections.list() {
                let members = try await services.collections.memberIds(
                    collectionId: collection.id)
                let appearing = try await services.persons.appearing(
                    inCollection: collection.id)
                dtos.append(
                    CollectionDTO(
                        id: collection.id, name: collection.name, note: collection.note,
                        memberIds: members,
                        appearingPersonIds: appearing.map(\.id),
                        isDefault: collection.isDefault,
                        createdAt: collection.createdAt))
            }
            return Self.json(dtos)
        }
        await add(server, "POST /v1/collections") { [services] request in
            struct CreateDTO: Codable {
                var name: String
                var note: String?
            }
            let body = try await Self.decode(CreateDTO.self, from: request)
            guard !body.name.isEmpty else { throw APIError.badRequest("name 不可為空") }
            let collection = CollectionRecord(name: body.name, note: body.note)
            try await services.collections.insert(collection)
            return Self.json(
                CollectionDTO(
                    id: collection.id, name: collection.name, note: collection.note,
                    memberIds: [], createdAt: collection.createdAt),
                status: .created)
        }
        await add(server, "DELETE /v1/collections/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard try await services.collections.fetch(id: id) != nil else {
                throw APIError.notFound("collection \(id)")
            }
            try await services.collections.delete(id: id)
            return HTTPResponse(statusCode: .noContent)
        }
        await add(server, "PUT /v1/collections/:id/members") { [services] request in
            let id = try Self.param(request, "id")
            guard let collection = try await services.collections.fetch(id: id) else {
                throw APIError.notFound("collection \(id)")
            }
            struct MembersDTO: Codable { var personIds: [String] }
            let body = try await Self.decode(MembersDTO.self, from: request)
            try await services.collections.setMembers(
                collectionId: id, personIds: body.personIds)
            return Self.json(
                CollectionDTO(
                    id: collection.id, name: collection.name, note: collection.note,
                    memberIds: body.personIds, isDefault: collection.isDefault,
                    createdAt: collection.createdAt))
        }
    }
}
