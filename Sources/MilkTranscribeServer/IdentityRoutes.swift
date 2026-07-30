import FlyingFox
import Foundation
import MilkTranscribeCore
import MilkTranscribeData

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

extension MilkTranscribeHTTPServer {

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
            // 先驗證輸入與外鍵目標，錯的請求才拿得到能修正的狀態碼：
            // 少了兩個欄位是呼叫端可修（400），指到不存在的 cluster／人物是 404。
            let newPersonName = body.newPersonName?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard body.personId != nil || !(newPersonName ?? "").isEmpty else {
                throw APIError.badRequest("需要 personId 或 newPersonName")
            }
            guard try await services.speakers.fetchCluster(id: clusterId) != nil else {
                throw APIError.notFound("cluster \(clusterId)")
            }
            if let target = body.personId {
                guard try await services.persons.fetch(id: target) != nil else {
                    throw APIError.notFound("人物 \(target)")
                }
            }
            let personId = try await services.assignSpeakerIdentity(
                clusterId: clusterId, personId: body.personId, newPersonName: newPersonName)
            guard let cluster = try await services.speakers.fetchCluster(id: clusterId) else {
                throw APIError.notFound("cluster \(clusterId)")
            }
            let personName = try await services.persons.fetch(id: personId)?.name
            return Self.json(SpeakerClusterDTO(cluster, personName: personName))
        }
        await add(server, "DELETE /v1/speakers/:clusterId/assign") { [services] request in
            let clusterId = try Self.param(request, "clusterId")
            guard try await services.speakers.fetchCluster(id: clusterId) != nil else {
                throw APIError.notFound("cluster \(clusterId)")
            }
            try await services.unassignSpeakerIdentity(clusterId: clusterId)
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
        ///
        /// 沒有待處理提案時回 409 而不是照做：「駁回」會把 `clusterAssignedBy` 寫成
        /// manual，對一句從沒被提案過的話這麼做，等於使用者什麼都沒編輯卻被永久鎖成
        /// 人工結果，之後的自動辨識再也不會修正它。
        await add(server, "POST /v1/segments/:id/speaker/suggestion") { [services] request in
            let segmentId = try Self.param(request, "id")
            struct ResolveDTO: Codable { var accept: Bool }
            let body = try await Self.decode(ResolveDTO.self, from: request)
            guard let segment = try await services.transcripts.fetchSegment(id: segmentId) else {
                throw APIError.notFound("segment \(segmentId)")
            }
            guard segment.hasOpenSuggestion else {
                throw APIError.conflict("segment \(segmentId) 沒有待處理的語者提案")
            }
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
            guard let segment = try await services.transcripts.fetchSegment(id: segmentId) else {
                throw APIError.notFound("segment \(segmentId)")
            }
            guard body.startTime.isFinite, body.endTime.isFinite else {
                throw APIError.badRequest("startTime 與 endTime 需為有限數值")
            }
            guard body.startTime >= 0 else {
                throw APIError.badRequest("startTime 不可為負數")
            }
            guard body.endTime > body.startTime else {
                throw APIError.badRequest("endTime 必須大於 startTime")
            }
            // 超出錄音長度的邊界在播放器上永遠選不到，等於靜默丟掉這一句。
            // 浮點數的長度換算會差幾個 sample，留一點餘裕。
            if let duration = try await Self.recordingDuration(
                services, transcriptId: segment.transcriptId),
                duration > 0, body.endTime > duration + 0.5
            {
                throw APIError.badRequest(
                    "endTime 超出錄音長度（\(String(format: "%.3f", duration)) 秒）")
            }
            try await services.setSegmentTiming(
                segmentId: segmentId, startTime: body.startTime, endTime: body.endTime)
            guard let updated = try await services.transcripts.fetchSegment(id: segmentId) else {
                throw APIError.notFound("segment \(segmentId)")
            }
            return Self.json(SegmentDTO(updated))
        }
        /// 重跑語者辨識。body 可省略；`manualOverride: "overwrite"` 會清掉這份錄音
        /// 全部的人工語者結果，而且**不可還原**（語者層沒有版本歷程）。
        await add(server, "POST /v1/recordings/:id/identify") { [services] request in
            let id = try Self.param(request, "id")
            struct IdentifyRequestDTO: Decodable { var manualOverride: String? }
            // 空 body 必須合法：現有呼叫端（app／CLI／既有測試）都不送 body。
            let body = try await Self.decodeOptional(IdentifyRequestDTO.self, from: request)
            let manualOverride = try Self.manualOverride(body?.manualOverride)
            let jobId = try await services.runIdentification(
                recordingId: id, manualOverride: manualOverride)
            struct JobIdDTO: Codable { var jobId: String }
            return Self.json(JobIdDTO(jobId: jobId), status: .accepted)
        }
        /// 重新轉錄。**刻意沒有 manualOverride 參數**：這條路徑會刪掉整棵 text_artifacts
        /// 樹並重建 segments（全新 id），本來就是兩層同時覆寫且文字 lineage 一併銷毀，
        /// `preserve` 在語義上無法定義。加一個永遠無效的參數只會做出假承諾。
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
            // trim 之後才判斷空字串：全空白的名字進 DB 之後在 UI 上是一個看不見的人物。
            let name = body.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { throw APIError.badRequest("name 不可為空") }
            let note = body.note?.trimmingCharacters(in: .whitespacesAndNewlines)
            let colorHex: String?
            if let provided = body.colorHex {
                colorHex = provided
            } else {
                colorHex = try? await services.identity.nextPersonColor()
            }
            let person = PersonRecord(
                name: name,
                note: (note?.isEmpty ?? true) ? nil : note,
                colorHex: colorHex)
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
            // 給了 name 就一定要用它：原本的 `!name.isEmpty` 會讓 {"name":""} 變成
            // 靜默 200 no-op（回傳的還是舊名字），呼叫端會以為改名成功。
            // 空字串／全空白由 updatePersonProfile 的 trim 檢查擋成 400。
            if let name = body.name { person.name = name }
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
            let updated = try await services.updatePersonProfile(person)
            return Self.json(PersonDTO(updated))
        }
        await add(server, "DELETE /v1/persons/:id") { [services] request in
            let id = try Self.param(request, "id")
            try await services.deletePerson(id: id)
            return HTTPResponse(statusCode: .noContent)
        }
        await add(server, "POST /v1/persons/:id/merge") { [services] request in
            let targetId = try Self.param(request, "id")
            struct MergeDTO: Codable { var sourceId: String }
            let body = try await Self.decode(MergeDTO.self, from: request)
            guard try await services.persons.fetch(id: targetId) != nil else {
                throw APIError.notFound("人物 \(targetId)")
            }
            guard try await services.persons.fetch(id: body.sourceId) != nil else {
                throw APIError.notFound("人物 \(body.sourceId)")
            }
            // 一定要走 facade：它擋掉 sourceId == targetId。自我合併會先把人物刪掉，
            // 接著這裡再讀就是 nil——之前的 `fetch(id:)!` 會讓整個 app 進程 trap，
            // 而且資料當下已經刪掉了。
            try await services.mergePerson(sourceId: body.sourceId, into: targetId)
            guard let person = try await services.persons.fetch(id: targetId) else {
                throw APIError.notFound("人物 \(targetId)")
            }
            return Self.json(PersonDTO(person))
        }
        await add(server, "GET /v1/persons/:id/voiceprints") { [services] request in
            let id = try Self.param(request, "id")
            // 人物不存在時回空陣列會讓呼叫端把「打錯 id」看成「這個人沒有聲紋」。
            guard try await services.persons.fetch(id: id) != nil else {
                throw APIError.notFound("人物 \(id)")
            }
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
        /// 刪除單一聲紋樣本。
        ///
        /// 不存在的 id 回 204（冪等）而不是 404：`PersonRepository` 沒有 `voiceprint(id:)`
        /// 這種讀取入口，這一層無從分辨「本來就沒有」與「剛剛被別人刪掉」。
        /// 補了讀取 API 之後應改成 404，spec 已標注。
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
            // 走 facade 才有 trim 與空字串驗證，UI 與 API 建出來的場景才會一致。
            let collection = try await services.createCollection(
                name: body.name, note: body.note)
            return Self.json(
                CollectionDTO(
                    id: collection.id, name: collection.name, note: collection.note,
                    memberIds: [], createdAt: collection.createdAt),
                status: .created)
        }
        /// 刪除場景。**預設場景不可刪**：它是 `collectionId == null` 的錄音的歸屬，
        /// 而 `collection_vocabulary` 是 CASCADE——直接打 repository 會回 204 說「刪掉了」，
        /// 同時把整份 hotword 詞彙表無聲蒸發掉。守則在 facade，這裡一定要走 facade。
        await add(server, "DELETE /v1/collections/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard try await services.collections.fetch(id: id) != nil else {
                throw APIError.notFound("collection \(id)")
            }
            try await services.deleteCollection(id: id)
            return HTTPResponse(statusCode: .noContent)
        }
        await add(server, "PUT /v1/collections/:id/members") { [services] request in
            let id = try Self.param(request, "id")
            guard let collection = try await services.collections.fetch(id: id) else {
                throw APIError.notFound("collection \(id)")
            }
            struct MembersDTO: Codable { var personIds: [String] }
            let body = try await Self.decode(MembersDTO.self, from: request)
            // 去重後逐一驗證外鍵目標：少驗一個就會變成看不懂的 5xx，
            // 而且部分成員可能已經寫進去了。
            var seen: Set<String> = []
            var personIds: [String] = []
            for personId in body.personIds where seen.insert(personId).inserted {
                guard try await services.persons.fetch(id: personId) != nil else {
                    throw APIError.notFound("人物 \(personId)")
                }
                personIds.append(personId)
            }
            try await services.collections.setMembers(
                collectionId: id, personIds: personIds)
            return Self.json(
                CollectionDTO(
                    id: collection.id, name: collection.name, note: collection.note,
                    memberIds: personIds, isDefault: collection.isDefault,
                    createdAt: collection.createdAt))
        }
    }

    /// 這份逐字稿所屬錄音的長度（秒）。找不到錄音時回 nil——時間上界檢查就跳過，
    /// 不要因為查不到而拒絕一個本來合法的編修。
    static func recordingDuration(
        _ services: MilkTranscribeServices, transcriptId: String
    ) async throws -> Double? {
        guard let transcript = try await services.transcripts.fetchTranscript(id: transcriptId)
        else { return nil }
        return try await services.recordings.fetch(id: transcript.recordingId)?.durationSeconds
    }
}
