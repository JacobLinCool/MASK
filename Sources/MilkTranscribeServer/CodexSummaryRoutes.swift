import FlyingFox
import Foundation
import MilkTranscribeCore

extension MilkTranscribeHTTPServer {
    func registerCodexSummaryRoutes(on server: HTTPServer) async {
        // 這組 callback 不使用全域 API token；每個工作由短效 capability token 獨立授權。
        await add(server, "GET /v1/codex/summary-jobs/:jobId/context", auth: false) {
            [services] request in
            let jobId = try Self.param(request, "jobId")
            let token = try Self.codexCapabilityToken(request)
            return Self.json(try await services.codexSummaries.context(jobId: jobId, token: token))
        }

        await add(server, "POST /v1/codex/summary-jobs/:jobId/progress", auth: false) {
            [services] request in
            let jobId = try Self.param(request, "jobId")
            let token = try Self.codexCapabilityToken(request)
            let update = try await Self.decode(CodexSummaryProgress.self, from: request)
            try await services.codexSummaries.reportProgress(
                jobId: jobId, token: token, update: update)
            return Self.json(update)
        }

        await add(server, "POST /v1/codex/summary-jobs/:jobId/complete", auth: false) {
            [services] request in
            let jobId = try Self.param(request, "jobId")
            let token = try Self.codexCapabilityToken(request)
            let completion = try await Self.decode(CodexSummaryCompletion.self, from: request)
            try await services.codexSummaries.complete(
                jobId: jobId, token: token, completion: completion)
            struct CompletedDTO: Codable { var completed: Bool }
            return Self.json(CompletedDTO(completed: true))
        }

        await add(server, "POST /v1/codex/summary-jobs/:jobId/fail", auth: false) {
            [services] request in
            let jobId = try Self.param(request, "jobId")
            let token = try Self.codexCapabilityToken(request)
            let failure = try await Self.decode(CodexSummaryFailure.self, from: request)
            try await services.codexSummaries.fail(
                jobId: jobId, token: token, failure: failure)
            struct FailedDTO: Codable { var failed: Bool }
            return Self.json(FailedDTO(failed: true))
        }
    }

    private static func codexCapabilityToken(_ request: HTTPRequest) throws -> String {
        let header = request.headers[HTTPHeader("Authorization")] ?? ""
        let prefix = "Bearer "
        guard header.hasPrefix(prefix), header.count > prefix.count else {
            throw APIError.unauthorized
        }
        return String(header.dropFirst(prefix.count))
    }
}
