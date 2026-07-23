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

            if var existing = try await services.persons.selfPerson() {
                existing.name = name
                existing.aliases = aliases
                try await services.persons.update(existing)
                return Self.json(
                    SelfPersonDTO(id: existing.id, name: existing.name, aliases: existing.aliases))
            }
            let me = PersonRecord(name: name, aliases: aliases, isSelf: true)
            try await services.persons.insert(me)
            return Self.json(
                SelfPersonDTO(id: me.id, name: me.name, aliases: me.aliases),
                status: .created)
        }
    }
}
