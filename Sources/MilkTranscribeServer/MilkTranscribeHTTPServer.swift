import FlyingFox
import FlyingSocks
import Foundation
import MilkTranscribeCore
import MilkTranscribeData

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

/// 內嵌 HTTP server：只 bind loopback。UI 與外部 agent 共用 MilkTranscribeServices。
public actor MilkTranscribeHTTPServer {
    public static let version = "0.2.0"

    let services: MilkTranscribeServices
    let configuration: ServerConfiguration
    private let live: (any LiveSessionControlling)?
    private var serverTask: Task<Void, any Error>?
    public private(set) var boundPort: UInt16?
    /// 已註冊的路由（"METHOD /path"），OpenAPI 完備性測試用。
    public private(set) var registeredRoutes: [String] = []

    public init(
        services: MilkTranscribeServices,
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
        throw lastError ?? MilkTranscribeError.jobNotFound("server 無法啟動")
    }

    public func stop() {
        serverTask?.cancel()
        serverTask = nil
        boundPort = nil
    }

    // MARK: - 路由

    private func registerRoutes(on server: HTTPServer) async {
        // port 被占用時 start() 會換 port 再建一個 HTTPServer 並重跑這個方法；
        // 不清空的話 registeredRoutes 會累加成兩三份，OpenAPI 完備性測試看到的是幻影。
        registeredRoutes.removeAll()

        // 免驗證
        await add(server, "GET /v1/health", auth: false) { [services] _ in
            let overview = try await services.stats.overview()
            return Self.json(
                HealthDTO(
                    name: "MILK Transcribe",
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
            let limit = try Self.limit(request, default: 100, maximum: 1000)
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
            let outcome = try await services.cancelJob(id: id)
            // `canceled` 保留給既有 agent；精確語義看 `outcome`。
            // `cancellationRequested` 代表取消已送達但 task 還在收斂，
            // 呼叫端要 poll GET /v1/jobs/{id} 或訂閱 SSE 才知道最終狀態。
            struct CancelDTO: Codable {
                var canceled: Bool
                var outcome: String
            }
            return Self.json(
                CancelDTO(
                    canceled: outcome == .canceled || outcome == .cancellationRequested,
                    outcome: outcome.rawValue))
        }
        await add(server, "GET /v1/jobs/:id/events") { [services] request in
            let id = try Self.param(request, "id")
            return try await SSE.response(jobId: id, services: services)
        }

        // Recordings
        await add(server, "GET /v1/recordings") { [services] request in
            let limit = try Self.limit(request, default: 200, maximum: 1000)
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
            switch patch.title {
            case .absent:
                break
            case .null:
                throw APIError.badRequest("title 不可為 null")
            case .value(let title):
                let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { throw APIError.badRequest("title 不可為空") }
                recording.title = trimmed
            }
            switch patch.collectionId {
            case .absent:
                break
            case .null:
                recording.collectionId = nil
            case .value(let collectionId):
                let trimmed = collectionId.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty {
                    // 空字串與 null 同義（既有呼叫端用空字串清除）。
                    recording.collectionId = nil
                } else {
                    // 外鍵目標必須先存在，否則寫入會變成看不懂的 5xx。
                    guard try await services.collections.fetch(id: trimmed) != nil else {
                        throw APIError.notFound("場景 \(trimmed)")
                    }
                    recording.collectionId = trimmed
                }
            }
            try await services.recordings.update(recording)
            return Self.json(RecordingDTO(recording))
        }
        await add(server, "DELETE /v1/recordings/:id") { [services] request in
            let id = try Self.param(request, "id")
            // 這裡曾經有一個 `catch is MilkTranscribeError { throw .notFound }`：它會把刪除途中
            // 任何 MilkTranscribeError 都偽裝成 404。錯誤對映改由 ErrorResponder 統一負責之後
            // 「錄音不存在」自然是 404，這層偽裝就是純粹的錯誤來源。
            try await services.deleteRecording(id: id)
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
            let offset = try Self.offset(request)
            let limit = try Self.optionalLimit(request, maximum: 10000)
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
            // 未知值不得靜默退回 current：`processed`（舊版合法值，語義是「機器處理後、
            // 不含人工編修」）會變成「含人工編修」，呼叫端拿到語義相反的檔案卻收到 200。
            // 同一個 handler 的 format 參數本來就是這樣擋的。
            guard
                let layer = ExportTextLayer(
                    rawValue: Self.query(request, "text") ?? "current")
            else {
                throw APIError.badRequest(
                    "text 需為 \(ExportTextLayer.allCases.map(\.rawValue).joined(separator: "|"))")
            }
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
            guard try await services.recordings.fetch(id: id) != nil else {
                throw APIError.notFound("錄音 \(id)")
            }
            let url: URL
            do {
                url = try services.managedAudio.resolve(
                    AudioRef(recordingId: id))
            } catch {
                throw APIError.notFound("錄音 \(id) 的音訊檔")
            }
            return HTTPResponse(
                statusCode: .ok,
                headers: [.contentType: "audio/wav"],
                body: try HTTPBodySequence(file: url))
        }

        // PostProcess
        await add(server, "GET /v1/postprocess/steps") { [services] _ in
            Self.json(services.postProcess.available)
        }
        await add(server, "POST /v1/recordings/:id/postprocess") { [services] request in
            let id = try Self.param(request, "id")
            struct PostprocessRequestDTO: Decodable {
                var chain: [String]?
                var sourceArtifactId: String?
                var manualOverride: String?
            }
            // 空 body 是既有呼叫端的用法，必須維持合法且是最安全的那組預設值。
            let body =
                try await Self.decodeOptional(PostprocessRequestDTO.self, from: request)
            let chain = body?.chain ?? services.postProcess.defaultChain
            let manualOverride = try Self.manualOverride(body?.manualOverride)
            if let sourceArtifactId = body?.sourceArtifactId {
                try await Self.requireSegmentSetArtifact(
                    services, recordingId: id, artifactId: sourceArtifactId)
            }
            let jobId = try await services.runPostprocess(
                recordingId: id,
                chain: chain,
                sourceArtifactId: body?.sourceArtifactId,
                manualOverride: manualOverride)
            struct JobIdDTO: Codable { var jobId: String }
            return Self.json(JobIdDTO(jobId: jobId), status: .accepted)
        }
        /// 人工修改逐字稿文字。**省略 `text` 欄位 = 什麼都不做**；
        /// 顯式 `null` 才是「還原成最近的自動版本」。兩者的差別是這個端點最重要的語義：
        /// 把缺欄位也當成 null 的話，一個 `PATCH {}` 就會靜默毀掉使用者的人工編修。
        await add(server, "PATCH /v1/segments/:id") { [services] request in
            let id = try Self.param(request, "id")
            struct SegmentPatchDTO: Decodable {
                var text: Patchable<String> = .absent

                private enum CodingKeys: String, CodingKey { case text }

                init(from decoder: any Decoder) throws {
                    let container = try decoder.container(keyedBy: CodingKeys.self)
                    text = try container.decodePatchable(String.self, forKey: .text)
                }
            }
            let body = try await Self.decode(SegmentPatchDTO.self, from: request)
            guard try await services.transcripts.fetchSegment(id: id) != nil else {
                throw APIError.notFound("segment \(id)")
            }
            if !body.text.isAbsent {
                try await services.setSegmentText(segmentId: id, text: body.text.provided)
            }
            guard let updated = try await services.transcripts.fetchSegment(id: id) else {
                throw APIError.notFound("segment \(id)")
            }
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

        // 逐字稿版本歷程（處理歷程／切換版本）
        await registerArtifactRoutes(on: server)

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
                    return Self.errorResponse(APIError.unauthorized)
                }
            }
            // 錯誤 → 狀態碼的對映只有一處（ErrorResponder），這裡不要再長出特例分支。
            do {
                return try await handler(request)
            } catch {
                return Self.errorResponse(error)
            }
        }
    }

    // 這裡曾經有一個 `registerRoute(_:)`，給「不經 add() 的路由」手動登記用。
    // 它唯一的使用者是 WebSocket 路由，而那正是 bearer token 被繞過的原因；
    // 現在 WS 也走 add()，所以這個後門一併移除——**所有**路由都必須經過 add()。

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

    /// 所有錯誤回應的唯一出口。status 一律用 FlyingFox 的標準 ASCII 常數——
    /// reason phrase 會原樣進 status line，塞中文等於送出非 ASCII bytes，
    /// 而含 CR/LF 的訊息會把 response 撕成兩半。訊息只留在 JSON body。
    static func errorResponse(_ error: any Error) -> HTTPResponse {
        ErrorResponder.response(for: error)
    }

    static func decode<T: Decodable>(_ type: T.Type, from request: HTTPRequest) async throws -> T {
        let data = try await request.bodyData
        guard !data.isEmpty else { throw APIError.badRequest("缺少 request body") }
        return try decodeJSON(type, from: data)
    }

    /// 空 body 合法的端點用這個：沒有 body ⇒ nil，有 body 才做 JSON 解析與驗證。
    static func decodeOptional<T: Decodable>(
        _ type: T.Type, from request: HTTPRequest
    ) async throws -> T? {
        let data = try await request.bodyData
        guard !data.isEmpty else { return nil }
        return try decodeJSON(type, from: data)
    }

    /// 解析失敗時只回「哪個欄位不對」——`DecodingError` 的 `debugDescription` 是無界的，
    /// 會把整段 body 帶回給呼叫端。完整 dump 只進 log。
    private static func decodeJSON<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch let error as DecodingError {
            ErrorResponder.log.debug(
                "decode \(String(describing: T.self), privacy: .public) 失敗：\(String(describing: error), privacy: .private)"
            )
            throw APIError.badRequest(ErrorResponder.describe(error))
        } catch {
            throw APIError.badRequest("JSON 解析失敗")
        }
    }

    /// `manualOverride` 欄位。缺欄位／null ⇒ `.preserve`（安全值）；未知字串 ⇒ 400。
    ///
    /// **不可呼叫 `ManualOverridePolicy.lenient`**：那會把打錯字的 `"overwirte"` 靜默
    /// 退回 preserve，呼叫端以為做了破壞性動作、實際什麼都沒發生。
    /// `lenient` 只給「讀舊 job payload／舊 DB 列」用。
    static func manualOverride(_ raw: String?) throws -> ManualOverridePolicy {
        guard let raw else { return .preserve }
        guard let policy = ManualOverridePolicy(rawValue: raw) else {
            throw APIError.badRequest("manualOverride 需為 preserve|overwrite")
        }
        return policy
    }

    static func query(_ request: HTTPRequest, _ name: String) -> String? {
        request.query.first { $0.name == name }?.value
    }

    /// 分頁上限：缺省用 fallback，非數字回 400，數值一律夾在 `1...maximum`。
    ///
    /// SQLite 的 `LIMIT -1` 語義是「不限筆數」——負數直接透傳等於讓一個打錯字的
    /// 請求把整個資料庫拉出來。
    static func limit(_ request: HTTPRequest, default fallback: Int, maximum: Int) throws -> Int {
        try optionalLimit(request, maximum: maximum) ?? fallback
    }

    /// 同 `limit`，但缺省代表「不分頁」（回 nil）。
    static func optionalLimit(_ request: HTTPRequest, maximum: Int) throws -> Int? {
        guard let raw = query(request, "limit"), !raw.isEmpty else { return nil }
        guard let value = Int(raw) else {
            throw APIError.badRequest("limit 需為整數")
        }
        return min(max(value, 1), maximum)
    }

    /// 位移：缺省 0，非數字回 400，負數夾成 0。
    static func offset(_ request: HTTPRequest) throws -> Int {
        guard let raw = query(request, "offset"), !raw.isEmpty else { return 0 }
        guard let value = Int(raw) else {
            throw APIError.badRequest("offset 需為整數")
        }
        return max(value, 0)
    }

    static func param(_ request: HTTPRequest, _ name: String) throws -> String {
        guard
            let value = request.routeParameters.first(where: { $0.name == name })?.value,
            !value.isEmpty
        else { throw APIError.badRequest("缺少路徑參數 \(name)") }
        return value
    }

    /// 驗證 artifact 存在、屬於這段錄音目前的逐字稿，而且是可啟用的 segment-set。
    /// 少了這層，錯誤的 id 會一路掉進 repository 變成看不懂的 5xx。
    @discardableResult
    static func requireSegmentSetArtifact(
        _ services: MilkTranscribeServices, recordingId: String, artifactId: String
    ) async throws -> TextArtifactRecord {
        guard let recording = try await services.recordings.fetch(id: recordingId) else {
            throw APIError.notFound("錄音 \(recordingId)")
        }
        guard let transcriptId = recording.activeTranscriptId else {
            throw APIError.badRequest("此錄音尚無轉錄結果")
        }
        guard let artifact = try await services.textArtifact(id: artifactId),
            artifact.transcriptId == transcriptId
        else {
            throw APIError.notFound("文字版本 \(artifactId)")
        }
        guard artifact.scope == .segmentSet else {
            throw APIError.badRequest("文字版本 \(artifactId) 不是逐句版本，不能當作處理來源")
        }
        return artifact
    }
}
