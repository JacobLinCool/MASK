import FlyingFox
import FlyingSocks
import Foundation
import MaskCore
import MaskData

/// 把 AsyncStream<Data> 包成 FlyingFox 串流 body 需要的 AsyncBufferedSequence<UInt8>。
struct DataByteSequence: AsyncBufferedSequence {
    typealias Element = UInt8

    let stream: AsyncStream<Data>

    func makeAsyncIterator() -> Iterator {
        Iterator(inner: stream.makeAsyncIterator())
    }

    struct Iterator: AsyncBufferedIteratorProtocol {
        var inner: AsyncStream<Data>.AsyncIterator
        var pending: [UInt8] = []

        mutating func next() async -> UInt8? {
            if pending.isEmpty {
                guard let data = await inner.next() else { return nil }
                pending = [UInt8](data)
            }
            return pending.isEmpty ? nil : pending.removeFirst()
        }

        mutating func nextBuffer(suggested count: Int) async -> [UInt8]? {
            if !pending.isEmpty {
                let chunk = pending
                pending = []
                return chunk
            }
            guard let data = await inner.next() else { return nil }
            return [UInt8](data)
        }
    }
}

/// Server-Sent Events 組裝。
enum SSE {
    static func frame(event: String, json: some Encodable) -> Data {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let payload =
            (try? encoder.encode(json)).map { String(decoding: $0, as: UTF8.self) } ?? "{}"
        return Data("event: \(event)\ndata: \(payload)\n\n".utf8)
    }

    static let keepAlive = Data(": keep-alive\n\n".utf8)

    /// 建立指定 job 的事件流回應：先送當前狀態快照，再轉發後續事件；
    /// job 進入終態即結束串流；每 15 秒送 keep-alive。
    static func response(jobId: String, services: MaskServices) async throws -> HTTPResponse {
        struct StatePayload: Encodable {
            var state: String
            var stage: String?
            var progress: Double?
        }
        struct ProgressPayload: Encodable {
            var fraction: Double
            var detail: String?
        }
        struct SegmentPayload: Encodable {
            var start: Double
            var end: Double
            var speaker: String?
            var text: String
        }
        struct DonePayload: Encodable {
            var recordingId: String
            var transcriptId: String
        }
        struct FailedPayload: Encodable {
            var message: String
        }

        guard let job = try await services.jobs.fetch(id: jobId) else {
            throw APIError.notFound("任務 \(jobId)")
        }

        let (stream, continuation) = AsyncStream.makeStream(
            of: Data.self, bufferingPolicy: .bufferingNewest(256))

        let pump = Task {
            // 快照
            continuation.yield(
                frame(
                    event: "state",
                    json: StatePayload(
                        state: job.state.rawValue, stage: job.stage, progress: job.progress)))
            if job.state.isTerminal {
                continuation.finish()
                return
            }

            let keepAlive = Task {
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(15))
                    continuation.yield(SSE.keepAlive)
                }
            }
            defer { keepAlive.cancel() }

            let events = await services.events.subscribe()
            for await event in events {
                guard event.jobId == jobId else { continue }
                switch event {
                case .stateChanged(_, let state, let stage):
                    continuation.yield(
                        frame(
                            event: "state",
                            json: StatePayload(state: state.rawValue, stage: stage, progress: nil)))
                case .progress(_, let fraction, let detail):
                    continuation.yield(
                        frame(
                            event: "progress",
                            json: ProgressPayload(fraction: fraction, detail: detail)))
                case .partialSegments(_, let segments):
                    for segment in segments {
                        continuation.yield(
                            frame(
                                event: "segment",
                                json: SegmentPayload(
                                    start: segment.start, end: segment.end,
                                    speaker: segment.speakerLabel, text: segment.text)))
                    }
                case .summaryToken(_, let text):
                    struct TokenPayload: Encodable { var text: String }
                    continuation.yield(
                        frame(event: "token", json: TokenPayload(text: text)))
                case .completed(_, let recordingId, let transcriptId):
                    continuation.yield(
                        frame(
                            event: "done",
                            json: DonePayload(
                                recordingId: recordingId, transcriptId: transcriptId)))
                    continuation.finish()
                    return
                case .failed(_, let message):
                    continuation.yield(
                        frame(event: "failed", json: FailedPayload(message: message)))
                    continuation.finish()
                    return
                }
            }
            continuation.finish()
        }
        continuation.onTermination = { _ in pump.cancel() }

        return HTTPResponse(
            statusCode: .ok,
            headers: [
                .contentType: "text/event-stream",
                .cacheControl: "no-cache",
                HTTPHeader("X-Accel-Buffering"): "no",
            ],
            body: HTTPBodySequence(from: DataByteSequence(stream: stream), suggestedBufferSize: 1024)
        )
    }
}
