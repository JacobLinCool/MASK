import Foundation
import MaskData

public enum JobEvent: Sendable {
    case stateChanged(jobId: String, state: JobRecord.State, stage: String?)
    case progress(jobId: String, fraction: Double, detail: String?)
    case partialSegments(jobId: String, segments: [MossSegment])
    /// 摘要最終彙整的串流文字（含 <think> 思考區塊，UI 即時顯示用）
    case summaryToken(jobId: String, text: String)
    case completed(jobId: String, recordingId: String, transcriptId: String)
    case failed(jobId: String, message: String)

    public var jobId: String {
        switch self {
        case .stateChanged(let id, _, _), .progress(let id, _, _),
            .partialSegments(let id, _), .summaryToken(let id, _),
            .completed(let id, _, _), .failed(let id, _):
            return id
        }
    }
}

/// Job 事件的多播匯流排：orchestrator 發布，UI／SSE／CLI 各自訂閱。
/// 慢的訂閱者只會丟掉自己 buffer 裡最舊的事件（bufferingNewest），不會拖住 pipeline。
public actor JobEventBus {
    private var subscribers: [UUID: AsyncStream<JobEvent>.Continuation] = [:]

    public init() {}

    public func subscribe() -> AsyncStream<JobEvent> {
        let id = UUID()
        let (stream, continuation) = AsyncStream.makeStream(
            of: JobEvent.self, bufferingPolicy: .bufferingNewest(256))
        subscribers[id] = continuation
        continuation.onTermination = { [weak self] _ in
            Task { await self?.unsubscribe(id) }
        }
        return stream
    }

    public func publish(_ event: JobEvent) {
        for continuation in subscribers.values {
            continuation.yield(event)
        }
    }

    public func finish() {
        for continuation in subscribers.values {
            continuation.finish()
        }
        subscribers.removeAll()
    }

    private func unsubscribe(_ id: UUID) {
        subscribers[id] = nil
    }
}
