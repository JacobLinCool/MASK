import FlyingFox
import FlyingSocks
import Foundation
import MilkTranscribeCore
import MilkTranscribeData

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
    static func response(jobId: String, services: MilkTranscribeServices) async throws -> HTTPResponse {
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
            var chunkIndex: Int
        }
        struct DonePayload: Encodable {
            var recordingId: String
            var transcriptId: String
        }
        struct FailedPayload: Encodable {
            var message: String
        }

        guard try await services.jobs.fetch(id: jobId) != nil else {
            throw APIError.notFound("任務 \(jobId)")
        }

        let (stream, continuation) = AsyncStream.makeStream(
            of: Data.self, bufferingPolicy: .bufferingNewest(256))

        // 訂閱必須發生在「讀狀態快照之前」與「送出 200 之前」，理由各一：
        //
        // - 早於快照：反過來就會有「快照已讀、但還沒訂閱」的窗，期間發布的事件整個掉。
        //   掉的若是終態事件，這條 SSE 就永遠掛著——`waitUntilFinished` 的
        //   「先 subscribe 再 fetch」是同一個道理。
        // - 早於 200：呼叫端一收到 header 就確定自己不會漏事件，不必猜要等多久。
        let events = await services.events.subscribe()

        let pump = Task {
            // 快照（訂閱之後才讀，所以快照之後發生的事一定收得到）
            guard let job = try? await services.jobs.fetch(id: jobId) else {
                continuation.finish()
                return
            }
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

            for await event in events {
                // `event.jobId == jobId` 會靜默把 `.resync` 濾掉（`String? == String`
                // 在 Swift 裡合法），整個溢位補救機制就形同虛設。
                guard event.concerns(jobId: jobId) else { continue }
                switch event {
                case .resync:
                    // 這個訂閱者的 buffer 溢位、丟過事件：回查 DB 對齊，
                    // 終態就收工（否則終態事件正好是被丟掉的那筆時會永遠掛著）。
                    guard let current = try? await services.jobs.fetch(id: jobId) else {
                        continuation.finish()
                        return
                    }
                    continuation.yield(
                        frame(
                            event: "state",
                            json: StatePayload(
                                state: current.state.rawValue, stage: current.stage,
                                progress: current.progress)))
                    if current.state.isTerminal {
                        continuation.finish()
                        return
                    }
                case .stateChanged(_, let state, let stage):
                    continuation.yield(
                        frame(
                            event: "state",
                            json: StatePayload(state: state.rawValue, stage: stage, progress: nil)))
                    // `.canceled` 是唯一沒有後續事件的終態（`.done` 後面還有
                    // `.completed`、`.failed` 走自己的 case），所以只有它在這裡收工。
                    if state == .canceled {
                        continuation.finish()
                        return
                    }
                case .progress(_, let fraction, let detail):
                    continuation.yield(
                        frame(
                            event: "progress",
                            json: ProgressPayload(fraction: fraction, detail: detail)))
                case .partialSegmentsReset(_, let chunkIndex):
                    struct ResetPayload: Encodable { var chunkIndex: Int }
                    continuation.yield(
                        frame(
                            event: "segment_reset",
                            json: ResetPayload(chunkIndex: chunkIndex)))
                case .partialSegments(_, let segments):
                    for segment in segments {
                        continuation.yield(
                            frame(
                                event: "segment",
                                json: SegmentPayload(
                                    start: segment.start, end: segment.end,
                                    speaker: segment.speakerLabel, text: segment.text,
                                    chunkIndex: segment.chunkIndex)))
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
