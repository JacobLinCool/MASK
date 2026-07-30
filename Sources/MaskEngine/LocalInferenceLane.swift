import Foundation

/// 本機大模型推論的優先權等級。
public enum LocalInferencePriority: Sendable, Hashable {
    /// 即時錄音的 turn 轉錄。延遲敏感，工作單位 0.5–2 秒。
    case interactive
    /// 檔案轉錄 chunk、語者路徑推論、摘要。工作單位可達數分鐘。
    case batch
}

/// 即時錄音的入場保留 token。不透明，`LocalLiveRuntime` 最多持有一個。
public struct LocalInferenceReservation: Sendable, Hashable {
    public let id: UUID

    init(id: UUID = UUID()) {
        self.id = id
    }
}

/// lane 目前的佔用與排隊狀況。純資料，讓 UI 能解釋「這個工作為什麼停著不動」。
public struct LocalInferenceLaneSnapshot: Sendable, Equatable {
    public var holderLabel: String?
    public var holderPriority: LocalInferencePriority?
    public var interactiveWaiting: Int
    public var batchWaiting: Int
    public var interactiveSessionActive: Bool

    public init(
        holderLabel: String? = nil,
        holderPriority: LocalInferencePriority? = nil,
        interactiveWaiting: Int = 0,
        batchWaiting: Int = 0,
        interactiveSessionActive: Bool = false
    ) {
        self.holderLabel = holderLabel
        self.holderPriority = holderPriority
        self.interactiveWaiting = interactiveWaiting
        self.batchWaiting = batchWaiting
        self.interactiveSessionActive = interactiveSessionActive
    }
}

public enum LocalInferenceLaneError: Error, LocalizedError, Sendable, Equatable {
    /// 即時錄音要開始，但本機 GPU 被批次工作佔用且未在期限內釋出。
    case interactiveAdmissionTimeout(holderLabel: String)
    /// 同一個 task 已持有 lease 又再取得——這是 wiring 錯誤，不是可回復狀態。
    case reentrantAcquisition(holderLabel: String)

    public var errorDescription: String? {
        switch self {
        case .interactiveAdmissionTimeout(let holderLabel):
            return String(
                localized: "本機 GPU 正被「\(holderLabel)」佔用，即時錄音無法在期限內取得資源")
        case .reentrantAcquisition(let holderLabel):
            return String(
                localized: "本機推論 lease 巢狀取得（既有持有者：\(holderLabel)）")
        }
    }
}

/// 本機大模型推論的互斥通道。
///
/// **為什麼需要它**：actor 隔離不是互斥——actor 在每個 `await` 都會 reentrant，
/// 所以兩個 `Task` 可以同時停在同一個 actor 方法的不同 `await` 上、同時把
/// 6.5–8.5GB 的 MOSS 推論送進 GPU。真正的序列化必須由這條 lane 提供。
///
/// **誰該取得 lease**：只有「持有 MLX model 物件的 actor」——`MossTranscriber` 與
/// `MLXLMSummaryEngine`。上層（backend、pipeline、runtime）一律不得再取得，
/// 否則巢狀取得會死鎖。巢狀取得由 `currentLeaseLabel` 這個 task-local 偵測，
/// 命中就丟 `reentrantAcquisition`，讓 wiring 錯誤變成明確的錯誤而不是掛住的 app。
///
/// **刻意排除**：`LocalVADBackend`（Silero，2MB、每 32ms 一次）與
/// `LocalSmartTurnBackend` 不走 lane。它們在即時錄音的關鍵路徑上，排到一個
/// 最長 6.4 分鐘的批次工作後面會讓音訊擷取端積壓、連 turn 邊界都算不出來，
/// 比不加鎖更糟。
public actor LocalInferenceLane {
    /// 全程序共享的預設 lane。
    ///
    /// composition root 不需要做任何事——所有引擎的預設參數就是它。
    /// 這是刻意的 fail-safe：忘記 wiring 的結果是「多序列化一點」，
    /// 而不是「靜默失去互斥」。測試必須自建實例以免互相干擾。
    public static let shared = LocalInferenceLane()

    /// 即時錄音入場等待上限。超過就 fail fast，把「取消該工作／改用遠端／稍後再試」
    /// 這個破壞性選擇交回人手上，而不是用隱含降級糊弄。
    public static let defaultInteractiveAdmissionTimeout: Duration = .seconds(20)

    /// 目前 task 持有的 lease 標籤。`Task {}`（非 `Task.detached`）會繼承 task-local，
    /// 所以透過 `AsyncThrowingStream` 內部 `Task` 的推論路徑同樣偵測得到。
    @TaskLocal static var currentLeaseLabel: String?

    private struct Waiter {
        var id: UUID
        var label: String
        var continuation: CheckedContinuation<Void, Error>
    }

    private enum DrainOutcome: Sendable {
        case drained
        case timedOut
        case canceled
    }

    private struct DrainWaiter {
        var id: UUID
        var continuation: CheckedContinuation<DrainOutcome, Never>
    }

    private var occupied = false
    private var holderLabel: String?
    private var holderPriority: LocalInferencePriority?
    private var interactiveWaiters: [Waiter] = []
    private var batchWaiters: [Waiter] = []
    private var openReservations: Set<UUID> = []
    private var batchDrainWaiters: [DrainWaiter] = []
    private var drainTimers: [UUID: Task<Void, Never>] = [:]

    public init() {}

    /// 取得 lease、執行、必定釋放（含丟錯與取消）。
    ///
    /// - Important: `work` 內部**不得**再呼叫本 lane 的任何取得 API。
    public func withLease<T: Sendable>(
        _ label: String,
        priority: LocalInferencePriority,
        _ work: @Sendable () async throws -> T
    ) async throws -> T {
        if let holder = LocalInferenceLane.currentLeaseLabel {
            throw LocalInferenceLaneError.reentrantAcquisition(holderLabel: holder)
        }
        _ = try await acquire(label, priority: priority)
        defer { release() }
        return try await LocalInferenceLane.$currentLeaseLabel.withValue(label) {
            try await work()
        }
    }

    /// 即時錄音的入場保留。開啟期間 `.batch` 一律不得入場（既有持有者可跑完）。
    ///
    /// 若當下持有者是 `.batch`，等它釋出；超過 `admissionTimeout` 丟
    /// `.interactiveAdmissionTimeout`，且不留下任何副作用。
    public func beginInteractiveSession(
        admissionTimeout: Duration = LocalInferenceLane.defaultInteractiveAdmissionTimeout
    ) async throws -> LocalInferenceReservation {
        let reservation = LocalInferenceReservation()
        openReservations.insert(reservation.id)
        guard holderPriority == .batch else { return reservation }
        let blockingLabel = holderLabel ?? "batch"
        switch await waitForBatchDrain(timeout: admissionTimeout) {
        case .drained:
            return reservation
        case .canceled:
            releaseReservation(reservation.id)
            throw CancellationError()
        case .timedOut:
            releaseReservation(reservation.id)
            throw LocalInferenceLaneError.interactiveAdmissionTimeout(
                holderLabel: blockingLabel)
        }
    }

    /// 冪等：同一個 reservation 重複釋放、或釋放未知 reservation，都是 no-op。
    public func endInteractiveSession(_ reservation: LocalInferenceReservation) {
        releaseReservation(reservation.id)
    }

    public func snapshot() -> LocalInferenceLaneSnapshot {
        LocalInferenceLaneSnapshot(
            holderLabel: holderLabel,
            holderPriority: holderPriority,
            interactiveWaiting: interactiveWaiters.count,
            batchWaiting: batchWaiters.count,
            interactiveSessionActive: !openReservations.isEmpty)
    }

    /// lease 的底層取得。內部（與測試）專用；產品程式碼一律走 `withLease`。
    func acquire(
        _ label: String = "unlabeled",
        priority: LocalInferencePriority = .batch
    ) async throws -> LocalInferenceLease {
        // 取消檢查刻意排在快速路徑**之後**。
        //
        // 即時錄音的 turn 會在 `pumpTask.cancel()` 之後才走到這裡（音訊已經被
        // `finalizeTurn` 從 turnBuffer 抽走，退不回去），lane 明明空著卻先丟
        // `CancellationError`，那段話就憑空消失。真正要防的是「在已取消的 task 裡
        // 排隊等一個可能好幾分鐘的持有者」——那是下面的慢速路徑。
        if canAdmit(priority) {
            occupy(label: label, priority: priority)
            return LocalInferenceLease(lane: self)
        }
        try Task.checkCancellation()

        let id = UUID()
        var granted = false
        do {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation {
                    (continuation: CheckedContinuation<Void, Error>) in
                    if Task.isCancelled {
                        continuation.resume(throwing: CancellationError())
                    } else {
                        enqueue(
                            Waiter(id: id, label: label, continuation: continuation),
                            priority: priority)
                    }
                }
            } onCancel: {
                Task { await self.cancelWaiter(id: id) }
            }
            granted = true
            try Task.checkCancellation()
            return LocalInferenceLease(lane: self)
        } catch {
            if granted { release() }
            throw error
        }
    }

    /// 釋放時**直接移交**給下一個等待者，不先放開再讓大家搶（避免 barging，
    /// 也讓「保留期間 batch 不得入場」這條規則在移交點就成立）。
    func release() {
        let releasedPriority = holderPriority
        if !interactiveWaiters.isEmpty {
            let waiter = interactiveWaiters.removeFirst()
            occupy(label: waiter.label, priority: .interactive)
            waiter.continuation.resume()
        } else if openReservations.isEmpty, !batchWaiters.isEmpty {
            let waiter = batchWaiters.removeFirst()
            occupy(label: waiter.label, priority: .batch)
            waiter.continuation.resume()
        } else {
            occupied = false
            holderLabel = nil
            holderPriority = nil
        }
        if releasedPriority == .batch {
            notifyBatchDrainedIfPossible()
        }
    }

    private func canAdmit(_ priority: LocalInferencePriority) -> Bool {
        guard !occupied else { return false }
        switch priority {
        case .interactive:
            return true
        case .batch:
            // 保留開啟中或已有 interactive 在排隊時，batch 一律不入場。
            return openReservations.isEmpty && interactiveWaiters.isEmpty
        }
    }

    private func occupy(label: String, priority: LocalInferencePriority) {
        occupied = true
        holderLabel = label
        holderPriority = priority
    }

    private func enqueue(_ waiter: Waiter, priority: LocalInferencePriority) {
        switch priority {
        case .interactive:
            interactiveWaiters.append(waiter)
        case .batch:
            batchWaiters.append(waiter)
        }
    }

    private func cancelWaiter(id: UUID) {
        if let index = interactiveWaiters.firstIndex(where: { $0.id == id }) {
            interactiveWaiters.remove(at: index).continuation.resume(
                throwing: CancellationError())
            return
        }
        if let index = batchWaiters.firstIndex(where: { $0.id == id }) {
            batchWaiters.remove(at: index).continuation.resume(
                throwing: CancellationError())
        }
    }

    /// 少了「移交排隊中的 batch」這一步，錄音結束後所有在錄音期間排隊的檔案轉錄
    /// 會永遠不會被喚醒。
    private func releaseReservation(_ id: UUID) {
        guard openReservations.remove(id) != nil else { return }
        guard openReservations.isEmpty, !occupied, !batchWaiters.isEmpty else { return }
        let waiter = batchWaiters.removeFirst()
        occupy(label: waiter.label, priority: .batch)
        waiter.continuation.resume()
    }

    private func waitForBatchDrain(timeout: Duration) async -> DrainOutcome {
        let id = UUID()
        return await withTaskCancellationHandler {
            await withCheckedContinuation {
                (continuation: CheckedContinuation<DrainOutcome, Never>) in
                guard !Task.isCancelled else {
                    continuation.resume(returning: .canceled)
                    return
                }
                batchDrainWaiters.append(
                    DrainWaiter(id: id, continuation: continuation))
                drainTimers[id] = Task { [weak self] in
                    try? await Task.sleep(for: timeout)
                    guard !Task.isCancelled else { return }
                    await self?.finishDrainWaiter(id: id, outcome: .timedOut)
                }
            }
        } onCancel: {
            Task { await self.finishDrainWaiter(id: id, outcome: .canceled) }
        }
    }

    private func finishDrainWaiter(id: UUID, outcome: DrainOutcome) {
        drainTimers.removeValue(forKey: id)?.cancel()
        guard let index = batchDrainWaiters.firstIndex(where: { $0.id == id }) else {
            return
        }
        batchDrainWaiters.remove(at: index).continuation.resume(returning: outcome)
    }

    private func notifyBatchDrainedIfPossible() {
        guard holderPriority != .batch else { return }
        for waiter in batchDrainWaiters {
            drainTimers.removeValue(forKey: waiter.id)?.cancel()
            waiter.continuation.resume(returning: .drained)
        }
        batchDrainWaiters.removeAll()
    }
}

/// `LocalInferenceLane.acquire` 的回傳值。刻意保持 internal——產品程式碼只能透過
/// `withLease` 取得 lease，才保證「丟錯與取消也一定會釋放」。
struct LocalInferenceLease: Sendable {
    fileprivate let lane: LocalInferenceLane

    func release() async {
        await lane.release()
    }
}
