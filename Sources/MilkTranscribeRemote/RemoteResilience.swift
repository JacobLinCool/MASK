import Foundation

/// transport 判定為「暫時性、重試有意義」的失敗。
///
/// 非暫時性失敗原樣往上丟，backend 就不會重試——所以 backend 的重試判斷只有一行
/// `error is RemoteTransientFailure`。自訂 `ChunkTransport` 實作不包＝不重試，
/// safe by default。
public struct RemoteTransientFailure: Error, LocalizedError, Sendable, Equatable {
    public var underlying: RemoteBackendError
    /// 伺服器 `Retry-After` 指示的秒數（已把 HTTP-date 換算成相對秒數）。
    public var retryAfterSeconds: Double?

    public init(underlying: RemoteBackendError, retryAfterSeconds: Double? = nil) {
        self.underlying = underlying
        self.retryAfterSeconds = retryAfterSeconds
    }

    public var errorDescription: String? { underlying.errorDescription }
}

/// 把 transport 層的錯誤分成「重試有意義」與「重試只是把錯誤延後」。
enum RemoteFailureClassifier {
    /// 408 Request Timeout、425 Too Early、429 Too Many Requests 與 5xx 中會自癒的那些。
    static let retryableStatuses: Set<Int> = [408, 425, 429, 500, 502, 503, 504]

    /// TLS 類（`secureConnectionFailed`、`serverCertificate*`）刻意不在其中：
    /// 那是設定問題，重試只會把錯誤延後、讓本機降級更晚接手。
    static let retryableURLErrorCodes: Set<URLError.Code> = [
        .timedOut, .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed,
        .networkConnectionLost, .notConnectedToInternet,
        .resourceUnavailable, .internationalRoamingOff, .callIsActive,
        .dataNotAllowed,
    ]

    /// 回傳 `RemoteTransientFailure`（可重試）或原錯誤（不可重試）。
    static func classify(_ error: any Error, retryAfterSeconds: Double?) -> any Error {
        if error is CancellationError { return error }
        if error is RemoteTransientFailure { return error }

        if let remote = error as? RemoteBackendError {
            switch remote {
            case .httpStatus(let status, _):
                guard retryableStatuses.contains(status) else { return remote }
                return RemoteTransientFailure(
                    underlying: remote, retryAfterSeconds: retryAfterSeconds)
            case .connectivityTimeout:
                // 斷網可能只是幾秒，值得再試一次。
                return RemoteTransientFailure(
                    underlying: remote, retryAfterSeconds: retryAfterSeconds)
            case .unavailable:
                return RemoteTransientFailure(
                    underlying: remote, retryAfterSeconds: retryAfterSeconds)
            case .invalidHTTPResponse, .invalidConfiguration, .insecureScheme,
                .notPrepared, .modelMismatch, .uploadTooLarge, .malformedEvent,
                .missingFinishedEvent, .invalidAudioRange, .responseLineTooLarge,
                .responseTooLarge:
                return remote
            }
        }

        if let urlError = error as? URLError {
            guard retryableURLErrorCodes.contains(urlError.code) else { return error }
            return RemoteTransientFailure(
                underlying: .unavailable(
                    urlError.localizedDescription),
                retryAfterSeconds: retryAfterSeconds)
        }

        return error
    }

    /// 支援「秒數」與 HTTP-date 兩種 `Retry-After` 格式；解析失敗回 nil。
    static func retryAfterSeconds(from header: String?) -> Double? {
        guard
            let header = header?.trimmingCharacters(in: .whitespacesAndNewlines),
            !header.isEmpty
        else { return nil }
        if let seconds = Double(header), seconds.isFinite, seconds >= 0 {
            return seconds
        }
        for format in httpDateFormats {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.timeZone = TimeZone(secondsFromGMT: 0)
            formatter.dateFormat = format
            if let date = formatter.date(from: header) {
                return max(0, date.timeIntervalSinceNow)
            }
        }
        return nil
    }

    /// RFC 1123、RFC 850、asctime。`DateFormatter` 不是 Sendable，所以只留格式字串。
    private static let httpDateFormats = [
        "EEE, dd MMM yyyy HH:mm:ss zzz",
        "EEEE, dd-MMM-yy HH:mm:ss zzz",
        "EEE MMM d HH:mm:ss yyyy",
    ]
}

/// chunk 上傳的重試策略。
///
/// `totalBudgetSeconds` 是硬性要求：backend 層必須在有界時間內放棄，run 層的
/// `recoverTranscriptionRun` 本機降級才有機會接手。本地端往往比繼續等遠端更快，
/// 這就是 120 秒而不是更大的理由。
public struct RemoteRetryPolicy: Sendable, Equatable {
    /// 含第一次，即最多重試 2 次。
    public var maximumAttempts: Int
    public var baseDelaySeconds: Double
    public var maximumDelaySeconds: Double
    /// 整個 chunk 的重試總預算。
    public var totalBudgetSeconds: Double

    public init(
        maximumAttempts: Int = 3,
        baseDelaySeconds: Double = 1,
        maximumDelaySeconds: Double = 30,
        totalBudgetSeconds: Double = 120
    ) {
        self.maximumAttempts = maximumAttempts
        self.baseDelaySeconds = baseDelaySeconds
        self.maximumDelaySeconds = maximumDelaySeconds
        self.totalBudgetSeconds = totalBudgetSeconds
    }

    @discardableResult
    public func validated() throws -> Self {
        guard
            maximumAttempts >= 1,
            baseDelaySeconds.isFinite, baseDelaySeconds > 0,
            maximumDelaySeconds.isFinite, maximumDelaySeconds >= baseDelaySeconds,
            totalBudgetSeconds.isFinite, totalBudgetSeconds > 0
        else {
            throw RemoteBackendError.invalidConfiguration
        }
        return self
    }

    /// 純函式，不睡覺，可完全用單元測試覆蓋。
    ///
    /// - Parameters:
    ///   - attempt: 1-based，剛剛失敗的那一次。
    ///   - randomUnitInterval: 0...1，由呼叫端提供，測試可固定。
    /// - Returns: 下一次重試前該等的秒數；nil＝放棄重試。
    public func delaySeconds(
        afterAttempt attempt: Int,
        elapsedSeconds: Double,
        retryAfterSeconds: Double?,
        randomUnitInterval: Double
    ) -> Double? {
        guard attempt >= 1, attempt < maximumAttempts else { return nil }
        let exponential = min(
            maximumDelaySeconds,
            baseDelaySeconds * pow(2, Double(attempt - 1)))
        // full jitter：避免所有 chunk 在同一瞬間一起回打伺服器。
        var delay = min(max(randomUnitInterval, 0), 1) * exponential
        if let retryAfterSeconds {
            delay = max(delay, retryAfterSeconds)
        }
        // Retry-After 太久＝別等了，降級本機更快。
        guard delay <= maximumDelaySeconds else { return nil }
        guard elapsedSeconds + delay <= totalBudgetSeconds else { return nil }
        return delay
    }
}

/// 回應大小的上限。沒有上限的話，一個不吐換行的服務可以直接把 app 的記憶體吃光。
public struct RemoteResponseLimits: Sendable, Equatable {
    /// 單一 NDJSON 行的上限。一個 `.finished` 事件裝整塊 chunk 的逐字稿：
    /// 45 分鐘約 17,700 tokens，加上每段時間戳的 JSON 約 200KB，1MiB 是 5x 餘裕。
    public var maximumLineBytes: Int
    /// 整個回應的累積上限。正常一份 45 分鐘 chunk 的 NDJSON 只有數 MB。
    public var maximumTotalBytes: Int
    /// 非 2xx 時保留多少 body 當錯誤訊息。只有前綴會被顯示。
    public var maximumErrorBodyBytes: Int

    public init(
        maximumLineBytes: Int = 1 << 20,
        maximumTotalBytes: Int = 32 << 20,
        maximumErrorBodyBytes: Int = 4096
    ) {
        self.maximumLineBytes = maximumLineBytes
        self.maximumTotalBytes = maximumTotalBytes
        self.maximumErrorBodyBytes = maximumErrorBodyBytes
    }

    @discardableResult
    public func validated() throws -> Self {
        guard
            maximumLineBytes > 0,
            maximumErrorBodyBytes > 0,
            maximumTotalBytes >= maximumLineBytes
        else {
            throw RemoteBackendError.invalidConfiguration
        }
        return self
    }
}

/// hotword prompt 是否隨 chunk 送到遠端。
///
/// prompt 的內容是「場景人物的姓名＋別稱 ∪ 詞彙表啟用集」——打開遠端運算等於
/// 每個 chunk 都把人物名冊送到第三方端點，所以要讓使用者關得掉。
/// `PreferredTranscriptionBackend` 一個 run 只選一個 backend，
/// 同一份錄音不會出現「有些 chunk 有 hotword、有些沒有」。
public enum RemoteHotwordPolicy: String, Sendable, Codable, Equatable {
    /// 預設：送出（hotword 對準確度是實測有效的）。
    case send
    /// 送出前清空 `options.prompt`。
    case strip
}
