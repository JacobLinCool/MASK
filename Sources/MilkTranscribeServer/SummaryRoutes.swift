import FlyingFox
import Foundation
import MilkTranscribeCore
import MilkTranscribeData

struct SummaryDTO: Codable {
    var template: String
    var templateName: String
    var content: String
    var engine: String
    var stale: Bool
    var createdAt: Date
}

struct SummaryTemplateDTO: Codable {
    var id: String
    var name: String
    var detail: String
}

extension MilkTranscribeHTTPServer {

    func registerSummaryRoutes(on server: HTTPServer) async {
        await add(server, "GET /v1/summaries/templates") { _ in
            Self.json(
                SummaryTemplate.allCases.map {
                    SummaryTemplateDTO(id: $0.rawValue, name: $0.displayName, detail: $0.detail)
                })
        }

        await add(server, "GET /v1/recordings/:id/summaries") { [services] request in
            let id = try Self.param(request, "id")
            guard let recording = try await services.recordings.fetch(id: id) else {
                throw APIError.notFound("錄音 \(id)")
            }
            var currentFingerprint: String?
            if let transcriptId = recording.activeTranscriptId {
                let segments = try await services.transcripts.segments(
                    transcriptId: transcriptId)
                currentFingerprint = Summarizer.fingerprint(
                    transcriptId: transcriptId, segments: segments)
            }
            let records = try await services.summaries.list(recordingId: id)
            return Self.json(
                records.map { record in
                    SummaryDTO(
                        template: record.template,
                        templateName: SummaryTemplate(rawValue: record.template)?.displayName
                            ?? record.template,
                        content: record.content,
                        engine: record.engine,
                        stale: currentFingerprint != record.transcriptFingerprint,
                        createdAt: record.createdAt)
                })
        }

        await add(server, "POST /v1/recordings/:id/summaries") { [services] request in
            let id = try Self.param(request, "id")
            struct GenerateDTO: Codable { var template: String }
            let body = try await Self.decode(GenerateDTO.self, from: request)
            guard let template = SummaryTemplate(rawValue: body.template) else {
                throw APIError.badRequest(
                    "template 需為 \(SummaryTemplate.allCases.map(\.rawValue).joined(separator: "|"))"
                )
            }
            let jobId = try await services.orchestrator.enqueueSummarize(
                recordingId: id, template: template)
            struct JobIdDTO: Codable { var jobId: String }
            return Self.json(JobIdDTO(jobId: jobId), status: .accepted)
        }
    }
}
