import Foundation
import MilkTranscribeData

public enum JobEvent: Sendable {
    case stateChanged(jobId: String, state: JobRecord.State, stage: String?)
    case progress(jobId: String, fraction: Double, detail: String?)
    /// A chunk attempt failed after emitting preview segments. Consumers must
    /// discard every preview segment for this chunk before applying the retry.
    case partialSegmentsReset(jobId: String, chunkIndex: Int)
    case partialSegments(jobId: String, segments: [MossSegment])
    /// 摘要最終彙整的串流文字（含 <think> 思考區塊，UI 即時顯示用）
    case summaryToken(jobId: String, text: String)
    case completed(jobId: String, recordingId: String, transcriptId: String)
    case failed(jobId: String, message: String)
    /// 這個訂閱者的 buffer 溢位、已經丟掉事件。
    ///
    /// 收到就必須：(a) 重讀 DB 對齊自己關心的 job 狀態；
    /// (b) 丟棄自己手上所有 in-memory 的 partial preview（preview 沒有 DB 可回查）。
    ///
    /// 刻意不帶 jobIds：溢位罕見，過度重讀的成本無關緊要，而帶 payload 會在 resync
    /// 自身被丟掉時產生「要累積哪些 id」的複雜度。
    case resync

    /// `.resync` 不屬於任何單一 job。
    public var jobId: String? {
        switch self {
        case .stateChanged(let id, _, _), .progress(let id, _, _),
            .partialSegmentsReset(let id, _), .partialSegments(let id, _),
            .summaryToken(let id, _),
            .completed(let id, _, _), .failed(let id, _):
            return id
        case .resync:
            return nil
        }
    }

    /// 這個事件是否需要「只關心單一 job」的訂閱者處理。
    ///
    /// **所有過濾一律用這個方法，不要寫 `event.jobId == jobId`。**
    /// `String? == String` 在 Swift 裡合法，會靜默把 `.resync` 濾掉，
    /// 整個 resync 機制形同虛設。
    public func concerns(jobId: String) -> Bool {
        switch self {
        case .resync:
            // 溢位時無從得知被丟掉的是誰的事件，所以每個訂閱者都要處理。
            return true
        default:
            return self.jobId == jobId
        }
    }

    var isResync: Bool {
        if case .resync = self { return true }
        return false
    }
}

/// Job 事件的多播匯流排：orchestrator 發布，UI／SSE／CLI 各自訂閱。
/// 慢的訂閱者只會丟掉自己 buffer 裡最舊的事件（bufferingNewest），不會拖住 pipeline。
///
/// 丟事件本身無法避免（無上限 buffer 會回壓整條 pipeline，`bufferingOldest` 會改成
/// 丟掉最新的事件、正好把終態丟掉），所以改成**丟了要說**：溢位的訂閱者會在下一筆事件
/// 之前先收到 `.resync`，據此重讀 DB 並丟棄手上的 partial preview。
public actor JobEventBus {
    private struct Subscriber {
        var continuation: AsyncStream<JobEvent>.Continuation
        /// true = 這個訂閱者漏過事件，而且 resync 標記還沒進到它的 buffer。
        var needsResync = false
    }

    private var subscribers: [UUID: Subscriber] = [:]

    public init() {}

    public func subscribe() -> AsyncStream<JobEvent> {
        let id = UUID()
        let (stream, continuation) = AsyncStream.makeStream(
            of: JobEvent.self, bufferingPolicy: .bufferingNewest(256))
        subscribers[id] = Subscriber(continuation: continuation)
        continuation.onTermination = { [weak self] _ in
            Task { await self?.unsubscribe(id) }
        }
        return stream
    }

    public func publish(_ event: JobEvent) {
        // 先快照 keys：deliver 在 continuation 已終止時會移除 subscriber。
        for id in Array(subscribers.keys) {
            if subscribers[id]?.needsResync == true {
                deliver(.resync, to: id)
            }
            deliver(event, to: id)
        }
    }

    public func finish() {
        for subscriber in subscribers.values {
            subscriber.continuation.finish()
        }
        subscribers.removeAll()
    }

    /// 目前的訂閱者數量。
    ///
    /// 提供這個是為了讓「訂閱發生在別的 task 裡」的呼叫端有一個**可靠的同步點**：
    /// `await Task.yield()` 不保證對方已經跑到 `subscribe()`，publish 出去的事件會
    /// 整批掉，等事件的一方就永久掛住。輪詢這個值才是確定性的。
    public var subscriberCount: Int { subscribers.count }

    /// 自我修復：resync 標記進了 buffer 之後若又被更新的事件擠掉，擠掉它的那次 `yield`
    /// 會回 `.dropped` → `needsResync` 再度為 true → 下一次 `publish` 重發。
    /// 每次 `publish` 最多多送一筆事件，工作量有界。
    ///
    /// 排序保證：resync 一定排在造成它的那筆事件**之前**，消費端語意是
    /// 「resync 之前的所有事件可能不完整」。
    private func deliver(_ event: JobEvent, to id: UUID) {
        guard var subscriber = subscribers[id] else { return }
        switch subscriber.continuation.yield(event) {
        case .terminated:
            subscribers[id] = nil
            return
        case .enqueued:
            if event.isResync { subscriber.needsResync = false }
        case .dropped:
            // bufferingNewest：新事件一定進得去，被擠掉的是最舊那筆。
            // 所以送出去的若是 resync，就代表 resync 已經在 buffer 裡了。
            subscriber.needsResync = !event.isResync
        @unknown default:
            subscriber.needsResync = true
        }
        subscribers[id] = subscriber
    }

    private func unsubscribe(_ id: UUID) {
        subscribers[id] = nil
    }
}
