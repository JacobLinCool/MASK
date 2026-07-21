import Foundation

/// GPU 工作序列化器：所有 MLX 推論（MOSS、SmartTurn、SileroVAD）都必須經過這裡，
/// 確保同一時間只有一件 GPU 工作（MOSS 峰值 6.5–8.5GB，不能疊加）。
/// actor 本身是 reentrant 的，所以用明確的 busy/waiters 佇列做非重入互斥。
public actor GPUExecutor {
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    public init() {}

    public func run<T: Sendable>(
        _ label: String,
        _ work: @Sendable () async throws -> T
    ) async rethrows -> T {
        await acquire()
        defer { release() }
        return try await work()
    }

    private func acquire() async {
        if !busy {
            busy = true
            return
        }
        await withCheckedContinuation { waiters.append($0) }
        // 被 release() 喚醒時 busy 維持 true，鎖直接移交
    }

    private func release() {
        if waiters.isEmpty {
            busy = false
        } else {
            waiters.removeFirst().resume()
        }
    }
}
