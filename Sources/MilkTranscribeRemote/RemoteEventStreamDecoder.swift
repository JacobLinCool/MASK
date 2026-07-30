import Foundation
import MilkTranscribeCore

/// Incrementally decodes the remote NDJSON protocol while enforcing exactly one
/// terminal `finished` event.
///
/// 單行與總量都有上限：沒有上限的話，一個不吐換行的服務可以用一條無限長的「行」
/// 把 app 的記憶體吃光。
struct RemoteEventStreamDecoder {
    private let limits: RemoteResponseLimits
    private var buffer = Data()
    private var totalBytes = 0
    private var sawFinished = false

    init(limits: RemoteResponseLimits = .init()) {
        self.limits = limits
    }

    mutating func append(_ data: Data) throws -> [EngineEvent] {
        totalBytes += data.count
        guard totalBytes <= limits.maximumTotalBytes else {
            throw RemoteBackendError.responseTooLarge(limit: limits.maximumTotalBytes)
        }
        buffer.append(data)
        var events: [EngineEvent] = []
        while let newline = buffer.firstIndex(of: 0x0A) {
            let line = buffer[..<newline]
            guard line.count <= limits.maximumLineBytes else {
                throw RemoteBackendError.responseLineTooLarge(
                    limit: limits.maximumLineBytes)
            }
            buffer.removeSubrange(...newline)
            guard !line.isEmpty else { continue }
            events.append(try decodeLine(Data(line)))
        }
        // 還沒收到換行的殘留內容同樣受單行上限約束。
        guard buffer.count <= limits.maximumLineBytes else {
            throw RemoteBackendError.responseLineTooLarge(
                limit: limits.maximumLineBytes)
        }
        return events
    }

    mutating func finish() throws -> [EngineEvent] {
        var events: [EngineEvent] = []
        if !buffer.isEmpty {
            guard buffer.count <= limits.maximumLineBytes else {
                throw RemoteBackendError.responseLineTooLarge(
                    limit: limits.maximumLineBytes)
            }
            events.append(try decodeLine(buffer))
            buffer.removeAll(keepingCapacity: false)
        }
        guard sawFinished else {
            throw RemoteBackendError.missingFinishedEvent
        }
        return events
    }

    private mutating func decodeLine(_ line: Data) throws -> EngineEvent {
        do {
            let event = try JSONDecoder().decode(EngineEvent.self, from: line)
            if case .finished = event {
                guard !sawFinished else {
                    throw RemoteBackendError.malformedEvent(
                        "重複 finished event")
                }
                sawFinished = true
            } else if sawFinished {
                throw RemoteBackendError.malformedEvent(
                    "finished 之後仍有事件")
            }
            return event
        } catch let error as RemoteBackendError {
            throw error
        } catch {
            throw RemoteBackendError.malformedEvent(error.localizedDescription)
        }
    }
}
