import Foundation

/// Synchronous registration plus asynchronous draining for stream producers.
///
/// Registration happens before the producer task is scheduled, closing the
/// race where cancellation and fallback could otherwise observe zero active
/// operations while a task is still about to start.
final class AsyncOperationRegistry: @unchecked Sendable {
    /// 每個等待者都有身分，取消時才能只移除自己那一筆。
    /// 狀態機同時保證 exactly-once resume：`onCancel` 可能在
    /// `withCheckedContinuation` 的 body 跑之前就觸發（進入時 task 已 cancelled）。
    private final class Waiter {
        enum State {
            case pending
            case waiting(CheckedContinuation<Bool, Never>)
            case quiescedEarly
            case canceledEarly
            case finished
        }

        var state: State = .pending
    }

    private let lock = NSLock()
    private var activeCount = 0
    private var waiters: [ObjectIdentifier: Waiter] = [:]

    func begin() {
        lock.lock()
        activeCount += 1
        lock.unlock()
    }

    func end() {
        var continuations: [CheckedContinuation<Bool, Never>] = []
        lock.lock()
        precondition(activeCount > 0)
        activeCount -= 1
        if activeCount == 0 {
            for waiter in waiters.values {
                switch waiter.state {
                case .waiting(let continuation):
                    waiter.state = .finished
                    continuations.append(continuation)
                case .pending:
                    waiter.state = .quiescedEarly
                case .quiescedEarly, .canceledEarly, .finished:
                    break
                }
            }
            waiters.removeAll()
        }
        lock.unlock()
        for continuation in continuations {
            continuation.resume(returning: true)
        }
    }

    /// 等待所有 in-flight 作業結束。
    ///
    /// - Returns: `true` = 確實已靜止（activeCount 歸零）；
    ///            `false` = **等待被取消**，仍有 in-flight 作業，呼叫端不得假設已靜止。
    ///
    /// 這個方法本身永不 throw：它是 teardown 路徑的一部分，不該再製造新的錯誤。
    @discardableResult
    func waitForQuiescence() async -> Bool {
        // 快路徑：已經靜止就是靜止，即使 task 已被取消也回 true。
        let alreadyQuiet = lock.withLock { activeCount == 0 }
        if alreadyQuiet { return true }

        let waiter = Waiter()
        let key = ObjectIdentifier(waiter)
        lock.withLock { waiters[key] = waiter }

        return await withTaskCancellationHandler {
            await withCheckedContinuation {
                (continuation: CheckedContinuation<Bool, Never>) in
                let immediate: Bool? = lock.withLock {
                    switch waiter.state {
                    case .pending:
                        waiter.state = .waiting(continuation)
                        return nil
                    case .quiescedEarly:
                        waiter.state = .finished
                        return true
                    case .canceledEarly:
                        waiter.state = .finished
                        return false
                    case .waiting, .finished:
                        return true
                    }
                }
                if let immediate {
                    continuation.resume(returning: immediate)
                }
            }
        } onCancel: {
            self.cancelWaiter(key: key)
        }
    }

    private func cancelWaiter(key: ObjectIdentifier) {
        var continuation: CheckedContinuation<Bool, Never>?
        lock.lock()
        if let waiter = waiters.removeValue(forKey: key) {
            switch waiter.state {
            case .pending:
                waiter.state = .canceledEarly
            case .waiting(let pending):
                waiter.state = .finished
                continuation = pending
            case .quiescedEarly, .canceledEarly, .finished:
                break
            }
        }
        lock.unlock()
        continuation?.resume(returning: false)
    }
}
