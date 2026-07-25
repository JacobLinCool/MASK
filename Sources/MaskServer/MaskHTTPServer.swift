import FlyingFox
import FlyingSocks
import Foundation
import MaskCore
import MaskData

public struct ServerConfiguration: Sendable {
    /// 0 表示隨機（測試用）；被占用時自動往上找最多 10 個 port。
    public var port: UInt16
    /// nil 表示不驗證（僅 localhost）。
    public var token: String?

    public init(port: UInt16 = 27121, token: String? = nil) {
        self.port = port
        self.token = token
    }
}

/// 內嵌 HTTP server：只 bind loopback。UI 與外部 agent 共用 MaskServices。
public actor MaskHTTPServer {
    public static let version = "0.2.0"

    let services: MaskServices
    private let configuration: ServerConfiguration
    private let live: (any LiveSessionControlling)?
    private var serverTask: Task<Void, any Error>?
    public private(set) var boundPort: UInt16?
    /// 已註冊的路由（"METHOD /path"），OpenAPI 完備性測試用。
    public private(set) var registeredRoutes: [String] = []

    public init(
        services: MaskServices,
        configuration: ServerConfiguration = ServerConfiguration(),
        live: (any LiveSessionControlling)? = nil
    ) {
        self.services = services
        self.configuration = configuration
        self.live = live
    }

    /// 啟動並等待開始監聽。port 被占用會自動 +1 重試（最多 10 次）。
    public func start() async throws {
        let candidates: [UInt16] =
            configuration.port == 0
            ? [0]
            : (0..<10).map { configuration.port + $0 }

        var lastError: (any Error)?
        for port in candidates {
            // 明確綁 IPv4 127.0.0.1（FlyingFox 的 .loopback 是 IPv6 ::1，
            // 會讓連 127.0.0.1 的 client 直接連不上）
            let address: sockaddr_in = try .inet(ip4: "127.0.0.1", port: port)
            let server = HTTPServer(address: address)
            await registerRoutes(on: server)
            let task = Task { try await server.run() }
            do {
                try await server.waitUntilListening(timeout: 3)
                switch await server.listeningAddress {
                case .ip4(_, let actualPort), .ip6(_, let actualPort):
                    boundPort = actualPort
                default:
                    boundPort = port
                }
                serverTask = task
                return
            } catch {
                task.cancel()
                lastError = error
            }
        }
        throw lastError ?? MaskError.jobNotFound("server 無法啟動")
    }

    public func stop() {
        serverTask?.cancel()
        serverTask = nil
        boundPort = nil
    }

    // MARK: - 路由

    private func registerRoutes(on server: HTTPServer) async {
        // 免驗證
        await add(server, "GET /v1/health", auth: false) { [services] _ in
            let overview = try await services.stats.overview()
            return Self.json(
                HealthDTO(
                    name: "MASK",
                    version: Self.version,
                    port: Int(await self.boundPort ?? self.configuration.port),
                    recordings: overview.recordingCount
                ))
        }
        await add(server, "GET /v1/openapi.json", auth: false) { _ in
            guard
                let url = Bundle.module.url(
                    forResource: "openapi", withExtension: "json", subdirectory: "Resources"),
                let data = try? Data(contentsOf: url)
            else { throw APIError.notFound("openapi.json") }
            return HTTPResponse(
                statusCode: .ok, headers: [.contentType: "application/json"], body: data)
        }
        await add(server, "GET /docs", auth: false) { _ in
            guard
                let url = Bundle.module.url(
                    forResource: "docs", withExtension: "html", subdirectory: "Resources"),
                let data = try? Data(contentsOf: url)
            else { throw APIError.notFound("docs") }
            return HTTPResponse(
                statusCode: .ok, headers: [.contentType: "text/html; charset=utf-8"], body: data)
        }

        // Jobs
        await add(server, "POST /v1/transcriptions") { [services] request in
            let body = try await Self.decode(TranscriptionRequestDTO.self, from: request)
            let fileURL = URL(fileURLWithPath: (body.path as NSString).expandingTildeInPath)
            let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
                fileURL: fileURL, title: body.title, collectionId: body.collectionId,
                chain: body.chain)
            return Self.json(
                EnqueuedDTO(jobId: jobId, recordingId: recordingId), status: .accepted)
        }
        await add(server, "GET /v1/jobs") { [services] request in
            let limit = Self.query(request, "limit").flatMap(Int.init) ?? 100
            let jobs = try await services.jobs.list(limit: limit)
            return Self.json(jobs.map(JobDTO.init))
        }
        await add(server, "GET /v1/jobs/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard let job = try await services.jobs.fetch(id: id) else {
                throw APIError.notFound("任務 \(id)")
            }
            return Self.json(JobDTO(job))
        }
        await add(server, "DELETE /v1/jobs/:id") { [services] request in
            let id = try Self.param(request, "id")
            let canceled = try await services.orchestrator.cancelQueued(jobId: id)
            struct CancelDTO: Codable { var canceled: Bool }
            return Self.json(CancelDTO(canceled: canceled))
        }
        await add(server, "GET /v1/jobs/:id/events") { [services] request in
            let id = try Self.param(request, "id")
            return try await SSE.response(jobId: id, services: services)
        }

        // Recordings
        await add(server, "GET /v1/recordings") { [services] request in
            let limit = Self.query(request, "limit").flatMap(Int.init) ?? 200
            let recordings = try await services.recordings.list(limit: limit)
            return Self.json(recordings.map(RecordingDTO.init))
        }
        await add(server, "GET /v1/recordings/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard let recording = try await services.recordings.fetch(id: id) else {
                throw APIError.notFound("錄音 \(id)")
            }
            return Self.json(RecordingDTO(recording))
        }
        await add(server, "PATCH /v1/recordings/:id") { [services] request in
            let id = try Self.param(request, "id")
            guard var recording = try await services.recordings.fetch(id: id) else {
                throw APIError.notFound("錄音 \(id)")
            }
            let patch = try await Self.decode(RecordingPatchDTO.self, from: request)
            if let title = patch.title { recording.title = title }
            if let collectionId = patch.collectionId {
                recording.collectionId = collectionId.isEmpty ? nil : collectionId
            }
            try await services.recordings.update(recording)
            return Self.json(RecordingDTO(recording))
        }
        await add(server, "DELETE /v1/recordings/:id") { [services] request in
            let id = try Self.param(request, "id")
            do {
                try await services.deleteRecording(id: id)
            } catch is MaskError {
                throw APIError.notFound("錄音 \(id)")
            }
            return HTTPResponse(statusCode: .noContent)
        }
        await add(server, "GET /v1/recordings/:id/segments") { [services] request in
            let id = try Self.param(request, "id")
            guard let recording = try await services.recordings.fetch(id: id) else {
                throw APIError.notFound("錄音 \(id)")
            }
            guard let transcriptId = recording.activeTranscriptId else {
                return Self.json([SegmentDTO]())
            }
            let offset = Self.query(request, "offset").flatMap(Int.init) ?? 0
            let limit = Self.query(request, "limit").flatMap(Int.init)
            let segments = try await services.transcripts.segments(
                transcriptId: transcriptId, offset: offset, limit: limit)
            return Self.json(segments.map(SegmentDTO.init))
        }
        await add(server, "GET /v1/recordings/:id/export") { [services] request in
            let id = try Self.param(request, "id")
            guard let recording = try await services.recordings.fetch(id: id) else {
                throw APIError.notFound("錄音 \(id)")
            }
            guard let transcriptId = recording.activeTranscriptId else {
                throw APIError.badRequest("此錄音尚無轉錄結果")
            }
            guard
                let format = ExportFormat(
                    rawValue: Self.query(request, "format") ?? "txt")
            else {
                throw APIError.badRequest(
                    "format 需為 \(ExportFormat.allCases.map(\.rawValue).joined(separator: "|"))")
            }
            let layer =
                ExportTextLayer(rawValue: Self.query(request, "text") ?? "edited") ?? .edited
            let segments = try await services.transcripts.segments(transcriptId: transcriptId)
            // clusterId → 顯示名稱（人名優先；未確認的建議不算指派）
            var speakerNames: [String: String] = [:]
            for cluster in try await services.speakers.clusters(recordingId: id) {
                if let personId = cluster.personId,
                    cluster.assignmentMethod != .suggested,
                    let person = try await services.persons.fetch(id: personId)
                {
                    speakerNames[cluster.id] = person.name
                } else {
                    speakerNames[cluster.id] = cluster.effectiveLabel
                }
            }
            let rows = TranscriptExporter.rows(
                from: segments, layer: layer, speakerNames: speakerNames)
            let data = TranscriptExporter.export(
                format: format, title: recording.title,
                durationSeconds: recording.durationSeconds, segments: rows)
            let filename = "\(recording.title).\(format.rawValue)"
                .addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? "export"
            return HTTPResponse(
                statusCode: .ok,
                headers: [
                    .contentType: format.contentType,
                    .contentDisposition: "attachment; filename*=UTF-8''\(filename)",
                ],
                body: data)
        }
        await add(server, "GET /v1/recordings/:id/audio") { [services] request in
            let id = try Self.param(request, "id")
            guard let recording = try await services.recordings.fetch(id: id),
                let path = recording.storedAudioPath
            else { throw APIError.notFound("錄音 \(id) 的音訊") }
            let url = URL(fileURLWithPath: path)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw APIError.notFound("音訊檔")
            }
            return HTTPResponse(
                statusCode: .ok,
                headers: [.contentType: "audio/wav"],
                body: try HTTPBodySequence(file: url))
        }

        // PostProcess
        await add(server, "GET /v1/postprocess/steps") { _ in
            Self.json(PostProcessRegistry.available)
        }
        await add(server, "POST /v1/recordings/:id/postprocess") { [services] request in
            let id = try Self.param(request, "id")
            struct PostprocessRequestDTO: Codable {
                var chain: [String]?
            }
            let data = try await request.bodyData
            let chain: [String]
            if data.isEmpty {
                chain = PostProcessRegistry.defaultChain
            } else {
                let body: PostprocessRequestDTO
                do {
                    body = try JSONDecoder().decode(PostprocessRequestDTO.self, from: data)
                } catch {
                    throw APIError.badRequest("JSON 解析失敗：\(error)")
                }
                chain = body.chain ?? PostProcessRegistry.defaultChain
            }
            let jobId = try await services.orchestrator.enqueuePostprocess(
                recordingId: id, chain: chain)
            struct JobIdDTO: Codable { var jobId: String }
            return Self.json(JobIdDTO(jobId: jobId), status: .accepted)
        }
        await add(server, "PATCH /v1/segments/:id") { [services] request in
            let id = try Self.param(request, "id")
            struct SegmentPatchDTO: Codable {
                var textEdited: String?
            }
            let body = try await Self.decode(SegmentPatchDTO.self, from: request)
            guard let segment = try await services.transcripts.fetchSegment(id: id) else {
                throw APIError.notFound("segment \(id)")
            }
            try await services.transcripts.updateSegmentText(id: id, textEdited: body.textEdited)
            var updated = segment
            updated.textEdited = body.textEdited
            return Self.json(SegmentDTO(updated))
        }

        // Stats
        await add(server, "GET /v1/stats/overview") { [services] _ in
            Self.json(try await services.stats.overview())
        }
        await add(server, "GET /v1/stats/persons") { [services] request in
            let collectionId = Self.query(request, "collectionId")
            return Self.json(try await services.stats.personStats(collectionId: collectionId))
        }
        await add(server, "GET /v1/stats/collections") { [services] _ in
            Self.json(try await services.stats.collectionStats())
        }

        // 語者／人物／Collections
        await registerIdentityRoutes(on: server)

        // 場景詞彙表（hotword）＋ 使用者身分（onboarding）
        await registerVocabularyRoutes(on: server)

        // 摘要
        await registerSummaryRoutes(on: server)
        await registerCodexSummaryRoutes(on: server)

        // 即時錄音（有注入 live controller 才掛）
        await registerLiveRoutes(on: server, live: live)
    }

    /// 統一掛路由：auth 檢查＋錯誤轉 JSON。
    func add(
        _ server: HTTPServer,
        _ route: HTTPRoute,
        auth: Bool = true,
        handler: @Sendable @escaping (HTTPRequest) async throws -> HTTPResponse
    ) async {
        registeredRoutes.append("\(route)")
        let token = configuration.token
        await server.appendRoute(route) { request in
            if auth, let token {
                let header = request.headers[HTTPHeader("Authorization")] ?? ""
                guard header == "Bearer \(token)" else {
                    return Self.errorResponse(.unauthorized)
                }
            }
            do {
                return try await handler(request)
            } catch let error as APIError {
                return Self.errorResponse(error)
            } catch let error as CodexSummaryBridgeError {
                switch error {
                case .unauthorized:
                    return Self.errorResponse(.unauthorized)
                case .sessionNotFound(let jobId):
                    return Self.errorResponse(.notFound("Codex 摘要工作 \(jobId)"))
                case .invalidContent(let message):
                    return Self.errorResponse(.badRequest(message))
                }
            } catch let error as MaskError {
                return Self.json(
                    ErrorDTO(error: error.errorDescription ?? "\(error)"), status: .badRequest)
            } catch {
                return Self.json(
                    ErrorDTO(error: String(describing: error)), status: .internalServerError)
            }
        }
    }

    /// WS 等不經 add() 的路由手動登記。
    func registerRoute(_ route: String) {
        registeredRoutes.append(route)
    }

    // MARK: - 工具

    static func json(_ value: some Encodable, status: HTTPStatusCode = .ok) -> HTTPResponse {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = (try? encoder.encode(value)) ?? Data("{}".utf8)
        return HTTPResponse(
            statusCode: status,
            headers: [.contentType: "application/json; charset=utf-8"],
            body: data)
    }

    static func errorResponse(_ error: APIError) -> HTTPResponse {
        let (code, message) = error.statusCodeAndMessage
        return json(
            ErrorDTO(error: message),
            status: HTTPStatusCode(code, phrase: message))
    }

    static func decode<T: Decodable>(_ type: T.Type, from request: HTTPRequest) async throws -> T {
        let data = try await request.bodyData
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw APIError.badRequest("JSON 解析失敗：\(error)")
        }
    }

    static func query(_ request: HTTPRequest, _ name: String) -> String? {
        request.query.first { $0.name == name }?.value
    }

    static func param(_ request: HTTPRequest, _ name: String) throws -> String {
        guard
            let value = request.routeParameters.first(where: { $0.name == name })?.value,
            !value.isEmpty
        else { throw APIError.badRequest("缺少路徑參數 \(name)") }
        return value
    }
}
