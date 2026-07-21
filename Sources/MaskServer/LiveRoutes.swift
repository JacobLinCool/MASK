import FlyingFox
import Foundation
import MaskCore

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

extension MaskHTTPServer {

    func registerLiveRoutes(on server: HTTPServer, live: (any LiveSessionControlling)?) async {
        guard let live else { return }

        await add(server, "POST /v1/live/sessions") { request in
            struct StartDTO: Codable {
                var collectionId: String?
                var source: String?
            }
            let data = try await request.bodyData
            var collectionId: String?
            var source = LiveAudioSource.microphone
            if !data.isEmpty {
                let body = try? JSONDecoder().decode(StartDTO.self, from: data)
                collectionId = body?.collectionId
                if let raw = body?.source {
                    guard let parsed = LiveAudioSource(rawValue: raw) else {
                        throw APIError.badRequest(
                            "source 需為 \(LiveAudioSource.allCases.map(\.rawValue).joined(separator: "|"))"
                        )
                    }
                    source = parsed
                }
            }
            let sessionId = try await live.start(collectionId: collectionId, source: source)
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

        // WebSocket 事件流
        registerRoute("GET /v1/live/events")
        await server.appendRoute(
            "GET /v1/live/events", to: .webSocket(LiveWSHandler(live: live)))
    }
}
