import Foundation
import MilkTranscribeData

/// job 的終態與其成因。
///
/// **所有終態都必須經過 `JobLifecycle.terminate`**，不得直接呼叫 `jobs.updateState`
/// 寫終態——散落的寫入者會讓「恰好發出一次終態事件」這條不變式失守。
enum JobTermination: Sendable {
    case done(recordingId: String, transcriptId: String)
    case canceled
    case failed(message: String)
}

/// 進度的 DB 寫入節流器。
///
/// bus event 一律照發（UI 要即時），只有 DB 寫入按 job 節流：後處理原本是
/// 「每個 segment × 每個 step 各一次 write transaction」，一份長逐字稿等於數千次寫入。
actor JobProgressThrottle {
    private var lastWrite: [String: ContinuousClock.Instant] = [:]
    private let interval: Duration
    private let clock = ContinuousClock()

    init(interval: Duration = .milliseconds(300)) {
        self.interval = interval
    }

    /// 第一次一定寫；之後每個 job 至多每 `interval` 寫一次。
    func shouldWrite(jobId: String) -> Bool {
        let now = clock.now
        if let last = lastWrite[jobId], now - last < interval {
            return false
        }
        lastWrite[jobId] = now
        return true
    }

    func forget(jobId: String) {
        lastWrite[jobId] = nil
    }
}

/// Owns the persistent and observable lifecycle of a pipeline job.
///
/// Executors report domain progress through this boundary instead of each
/// duplicating state writes and event publication.
struct JobLifecycle: Sendable {
    let jobs: JobRepository
    let bus: JobEventBus
    let progressThrottle: JobProgressThrottle

    init(
        jobs: JobRepository,
        bus: JobEventBus,
        progressThrottle: JobProgressThrottle = JobProgressThrottle()
    ) {
        self.jobs = jobs
        self.bus = bus
        self.progressThrottle = progressThrottle
    }

    func transition(
        jobId: String,
        to state: JobRecord.State,
        progress: Double
    ) async throws {
        try await jobs.updateState(
            id: jobId,
            state: state,
            stage: state.rawValue,
            progress: progress)
        await bus.publish(
            .stateChanged(jobId: jobId, state: state, stage: state.rawValue))
    }

    func reportProgress(
        jobId: String,
        fraction: Double,
        detail: String?
    ) async {
        await bus.publish(
            .progress(jobId: jobId, fraction: fraction, detail: detail))
        guard await progressThrottle.shouldWrite(jobId: jobId) else { return }
        try? await jobs.updateProgress(id: jobId, progress: fraction)
    }

    func complete(
        jobId: String,
        recordingId: String,
        transcriptId: String
    ) async {
        await terminate(
            jobId: jobId,
            .done(recordingId: recordingId, transcriptId: transcriptId))
    }

    func fail(jobId: String, error: Error) async {
        await terminate(jobId: jobId, .failed(message: Self.describe(error)))
    }

    func cancel(jobId: String) async {
        await terminate(jobId: jobId, .canceled)
    }

    /// 寫入終態並發出**恰好一次**終態事件。
    ///
    /// 順序固定為「先寫 DB、後發 bus」（成功路徑上訂閱者一回查 DB 就看得到終態），
    /// 但事件內容永遠反映 executor 的實際結果，**不因 DB 寫入失敗而改變**：
    /// bus 是低延遲事實、DB 是持久事實，分歧由 `waitUntilFinished` 當場補寫、
    /// 由 `recoverInterruptedJobs` 下次開機收斂。
    ///
    /// 少發一次終態事件 → `waitUntilFinished` 與 SSE 永久 hang；多發一次 → UI 狀態亂跳。
    func terminate(jobId: String, _ termination: JobTermination) async {
        let state: JobRecord.State
        let errorMessage: String?
        let progress: Double?
        switch termination {
        case .done:
            state = .done
            errorMessage = nil
            progress = 1.0
        case .canceled:
            // 取消不是錯誤：error 寫進去會在 UI 上變成紅字假錯誤。
            // stage 與 progress 刻意不動，看得出是在哪一步被停掉的。
            state = .canceled
            errorMessage = nil
            progress = nil
        case .failed(let message):
            state = .failed
            errorMessage = message
            progress = nil
        }

        await progressThrottle.forget(jobId: jobId)
        var persistenceError: Error?
        do {
            try await writeIgnoringCancellation {
                try await jobs.updateState(
                    id: jobId, state: state, progress: progress, error: errorMessage)
            }
        } catch {
            // ⚠️ 重試不得使用 Task.sleep——這個 funnel 常常在已被取消的 task 裡執行，
            // sleep 會立刻丟 CancellationError 讓重試根本不會發生。
            do {
                try await writeIgnoringCancellation {
                    try await jobs.updateState(
                        id: jobId, state: state, progress: progress, error: errorMessage)
                }
            } catch {
                persistenceError = error
            }
        }
        if let persistenceError {
            try? await writeIgnoringCancellation {
                try await jobs.updateState(
                    id: jobId,
                    state: .failed,
                    error: String(
                        localized: "任務狀態寫入失敗：\(Self.describe(persistenceError))"))
            }
        }

        switch termination {
        case .done(let recordingId, let transcriptId):
            await bus.publish(
                .stateChanged(jobId: jobId, state: .done, stage: nil))
            await bus.publish(
                .completed(
                    jobId: jobId,
                    recordingId: recordingId,
                    transcriptId: transcriptId))
        case .canceled:
            await bus.publish(
                .stateChanged(jobId: jobId, state: .canceled, stage: nil))
        case .failed(let message):
            await bus.publish(.failed(jobId: jobId, message: message))
        }
    }

    /// 終態與收尾記帳的寫入必須**不可取消**。
    ///
    /// `terminate` 幾乎總是在已被取消的 task 裡執行——取消路徑本來就是這樣來的——
    /// 而 GRDB 的非同步存取遵守 task cancellation，**直接寫必然丟 `CancellationError`**。
    /// 三次重試會一起失敗，於是 job 永遠停在非終態：
    /// `unfinishedJobs()` 一直帶著它（錄音頁卡在「轉錄中」，只能重開 app）、
    /// 在終態事件之後才訂閱的 `waitUntilFinished`／SSE 永久 hang、
    /// 下次開機才被 `recoverInterruptedJobs` 誤標成 failed。
    ///
    /// `Task {}` 繼承 actor isolation 與優先權，但**不繼承取消**；
    /// `await .value` 也不會因為外層 task 被取消而提前返回。
    ///
    /// `processing_runs`／`processing_step_runs` 的失敗記帳同屬此類：它們也只在
    /// catch 裡執行，直接寫一樣會被取消吃掉，run 就永遠停在 `running`
    /// （job 說 canceled、run 說 running，`GET /v1/transcripts/:id/runs` 一直這樣回答，
    /// 而且沒有任何開機收斂會修它）。所以 pipeline 也走這個 funnel。
    func writeIgnoringCancellation(
        _ body: @escaping @Sendable () async throws -> Void
    ) async throws {
        try await Task { try await body() }.value
    }

    /// 給使用者看的錯誤訊息。
    ///
    /// `CancellationError` 不是 `LocalizedError`，直接印會變成字面的 `CancellationError()`。
    /// 正常路徑上取消根本不該走到這裡（`execute` 的 catch 會先用 `Task.isCancelled` 分類），
    /// 這裡是縱深防禦：任何一層漏接，使用者也只會看到「已取消」而不是 Swift 型別名。
    static func describe(_ error: Error) -> String {
        if error is CancellationError { return String(localized: "已取消") }
        if (error as? URLError)?.code == .cancelled {
            return String(localized: "連線已中斷")
        }
        if let localized = (error as? LocalizedError)?.errorDescription {
            return localized
        }
        return String(describing: error)
    }
}
