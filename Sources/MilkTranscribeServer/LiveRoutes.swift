import FlyingFox
import Foundation
import MilkTranscribeCore

/// LiveEvent → WS JSON 訊息。
struct LiveEventDTO: Encodable {
    var type: String
    var state: String?
    var level: Double?
    var turnId: Int?
    var atSeconds: Double?
    var segments: [Segment]?
    var personId: String?
    var personName: String?
    var confidence: Double?
    var message: String?
    var recordingId: String?

    struct Segment: Encodable {
        var start: Double
        var end: Double
        var speaker: String?
        var text: String
    }

    init(_ event: LiveEvent) {
        switch event {
        case .stateChanged(let state):
            type = "state"
            self.state = state.rawValue
        case .level(let value):
            type = "level"
            level = value
        case .turnStarted(let turnId, let atSeconds):
            type = "turnStarted"
            self.turnId = turnId
            self.atSeconds = atSeconds
        case .turnFinal(let turnId, let segments, let personId, let personName, let confidence):
            type = "turnFinal"
            self.turnId = turnId
            self.segments = segments.map {
                Segment(start: $0.start, end: $0.end, speaker: $0.speakerLabel, text: $0.text)
            }
            self.personId = personId
            self.personName = personName
            self.confidence = confidence
        case .failed(let message):
            type = "failed"
            self.message = message
        case .saved(let recordingId):
            type = "saved"
            self.recordingId = recordingId
        }
    }

    var jsonText: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        guard let data = try? encoder.encode(self) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }
}

/// WebSocket：把 live session 事件推給 client（單向；client 訊息忽略、斷線即取消）。
struct LiveWSHandler: WSMessageHandler {
    let live: any LiveSessionControlling

    func makeMessages(for client: AsyncStream<WSMessage>) async throws -> AsyncStream<WSMessage> {
        let (output, continuation) = AsyncStream.makeStream(of: WSMessage.self)
        guard let events = await live.subscribe() else {
            continuation.yield(.close(.policyViolation))
            continuation.finish()
            return output
        }
        let pump = Task {
            for await event in events {
                continuation.yield(.text(LiveEventDTO(event).jsonText))
            }
            continuation.yield(.close(.normalClosure))
            continuation.finish()
        }
        Task {
            // client 斷線 → 停止轉發
            for await _ in client {}
            pump.cancel()
            continuation.finish()
        }
        return output
    }
}

extension MilkTranscribeHTTPServer {

    func registerLiveRoutes(on server: HTTPServer, live: (any LiveSessionControlling)?) async {
        guard let live else { return }

        await add(server, "POST /v1/live/sessions") { [services] request in
            struct StartDTO: Codable {
                var collectionId: String?
                var source: String?
            }
            let body = try await Self.decodeOptional(StartDTO.self, from: request)
            var source = LiveAudioSource.microphone
            if let raw = body?.source {
                guard let parsed = LiveAudioSource(rawValue: raw) else {
                    throw APIError.badRequest(
                        "source 需為 \(LiveAudioSource.allCases.map(\.rawValue).joined(separator: "|"))"
                    )
                }
                source = parsed
            }
            if let collectionId = body?.collectionId,
                try await services.collections.fetch(id: collectionId) == nil
            {
                throw APIError.notFound("collection \(collectionId)")
            }
            let sessionId = try await live.start(
                collectionId: body?.collectionId, source: source)
            struct SessionDTO: Codable { var sessionId: String }
            return Self.json(SessionDTO(sessionId: sessionId), status: .created)
        }

        await add(server, "POST /v1/live/stop") { _ in
            let recordingId = try await live.stop()
            struct StopDTO: Codable { var recordingId: String }
            return Self.json(StopDTO(recordingId: recordingId))
        }

        await add(server, "DELETE /v1/live/sessions") { _ in
            await live.cancel()
            return HTTPResponse(statusCode: .noContent)
        }

        // WebSocket 事件流。
        //
        // 這裡曾經是全專案唯一繞過 `add()` 直接 `appendRoute` 的路由，於是 bearer token
        // 檢查整條被跳過——設了 token 的 server 上，任何人都能連上這個 socket 常駐
        // 監聽逐字稿。現在改成走 `add()`（拿到與其他端點相同的 auth 與錯誤處理），
        // 只有通過驗證才交給 FlyingFox 做 upgrade，沒過就回 401 而不是 101。
        let socket: WebSocketHTTPHandler = .webSocket(LiveWSHandler(live: live))
        let token = configuration.token
        await add(server, "GET /v1/live/events", auth: false) { request in
            try Self.verifyWebSocketOrigin(request)
            try Self.verifyWebSocketToken(request, token: token)
            return try await socket.handleRequest(request)
        }
    }

    /// WebSocket 不受同源政策保護：任何網頁都能對 `ws://127.0.0.1` 開連線並常駐監聽
    /// 逐字稿，而且瀏覽器不會擋。原生 client 不送 `Origin`，所以只在有 Origin 時檢查，
    /// 且只放行 loopback 來源。
    static func verifyWebSocketOrigin(_ request: HTTPRequest) throws {
        guard let origin = request.headers[HTTPHeader("Origin")], !origin.isEmpty else {
            return
        }
        // IPv6 的 host 在不同 Foundation 版本上可能帶著中括號。
        let host = URLComponents(string: origin)?.host?
            .trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        guard let host, host == "127.0.0.1" || host == "localhost" || host == "::1" else {
            throw APIError.unauthorized
        }
    }

    /// WS handshake 的 bearer 驗證。
    ///
    /// 除了 `Authorization` header 之外也接受 `?token=`：瀏覽器的 WebSocket API
    /// **設不了自訂 header**，只認 query。沒有這條的話「加了 token 就沒有網頁能連」，
    /// 使用者最後會把 token 關掉，安全性反而歸零。
    static func verifyWebSocketToken(_ request: HTTPRequest, token: String?) throws {
        guard let token else { return }
        if request.headers[HTTPHeader("Authorization")] == "Bearer \(token)" { return }
        if query(request, "token") == token { return }
        throw APIError.unauthorized
    }
}
