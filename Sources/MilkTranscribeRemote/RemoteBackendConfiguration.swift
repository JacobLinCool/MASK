#if canImport(Darwin)
    import Darwin
#endif
import Foundation
import MilkTranscribeData

public struct RemoteBackendConfiguration: Sendable, Equatable {
    public var baseURL: URL
    public var bearerToken: String?
    /// The immutable model identity this client agrees to use.
    public var expectedModelId: String
    /// Fast health/configuration probe. This must never inherit the long
    /// transcription request timeout or settings changes could block for an hour.
    public var healthTimeoutSeconds: TimeInterval
    /// 整個 chunk 傳輸的 wall-clock 上限 → `timeoutIntervalForResource`。
    ///
    /// **不是**「閒置」上限：`URLRequest.timeoutInterval` 才是那個。
    public var chunkRequestTimeoutSeconds: TimeInterval
    public var maximumUploadBytes: Int64
    /// 單次連線的「閒置」上限：兩個 byte 之間最長可以沉默多久。
    /// 對應 `URLRequest.timeoutInterval` 與 `timeoutIntervalForRequest`。
    public var chunkIdleTimeoutSeconds: TimeInterval
    /// 等待網路連線可用的上限。`waitsForConnectivity` 的等待預設只受
    /// `timeoutIntervalForResource` 約束，那對「斷網要不要降級本機」來說太長。
    public var connectivityWaitSeconds: TimeInterval
    public var retry: RemoteRetryPolicy
    public var responseLimits: RemoteResponseLimits
    public var hotwordPolicy: RemoteHotwordPolicy

    public init(
        baseURL: URL,
        bearerToken: String? = nil,
        expectedModelId: String,
        healthTimeoutSeconds: TimeInterval = 10,
        chunkRequestTimeoutSeconds: TimeInterval = 60 * 60,
        maximumUploadBytes: Int64 = 300 * 1024 * 1024,
        chunkIdleTimeoutSeconds: TimeInterval = 300,
        connectivityWaitSeconds: TimeInterval = 20,
        retry: RemoteRetryPolicy = .init(),
        responseLimits: RemoteResponseLimits = .init(),
        hotwordPolicy: RemoteHotwordPolicy = .send
    ) {
        self.baseURL = baseURL
        self.bearerToken = bearerToken
        self.expectedModelId = expectedModelId
        self.healthTimeoutSeconds = healthTimeoutSeconds
        self.chunkRequestTimeoutSeconds = chunkRequestTimeoutSeconds
        self.maximumUploadBytes = maximumUploadBytes
        self.chunkIdleTimeoutSeconds = chunkIdleTimeoutSeconds
        self.connectivityWaitSeconds = connectivityWaitSeconds
        self.retry = retry
        self.responseLimits = responseLimits
        self.hotwordPolicy = hotwordPolicy
    }

    var healthURL: URL {
        baseURL.appending(path: "v1/compute/transcription/health")
    }

    var chunkURL: URL {
        baseURL.appending(path: "v1/compute/transcription/chunks")
    }

    @discardableResult
    public func validated() throws -> Self {
        guard let scheme = baseURL.scheme?.lowercased(),
            scheme == "https" || scheme == "http"
        else {
            throw RemoteBackendError.invalidConfiguration
        }
        guard let host = baseURL.host(percentEncoded: false), !host.isEmpty else {
            throw RemoteBackendError.invalidConfiguration
        }
        // URL 內嵌帳密會被寫進 log 與錯誤訊息，一律拒絕。
        guard baseURL.user(percentEncoded: false) == nil,
            baseURL.password(percentEncoded: false) == nil
        else {
            throw RemoteBackendError.invalidConfiguration
        }
        // 明文只允許本機位址。這個錯誤必須與 invalidConfiguration 分開，
        // UI 才能說「只有本機位址允許 http」而不是「設定無效」。
        if scheme == "http", !Self.isLoopbackHost(host) {
            throw RemoteBackendError.insecureScheme(host: host)
        }

        guard
            healthTimeoutSeconds.isFinite,
            healthTimeoutSeconds > 0,
            chunkRequestTimeoutSeconds.isFinite,
            chunkRequestTimeoutSeconds > 0,
            chunkIdleTimeoutSeconds.isFinite,
            chunkIdleTimeoutSeconds > 0,
            connectivityWaitSeconds.isFinite,
            connectivityWaitSeconds > 0,
            chunkIdleTimeoutSeconds <= chunkRequestTimeoutSeconds,
            maximumUploadBytes > 0
        else {
            throw RemoteBackendError.invalidConfiguration
        }
        try retry.validated()
        try responseLimits.validated()
        do {
            try ModelIdentifier.requireCurrent(expectedModelId)
        } catch {
            throw RemoteBackendError.invalidConfiguration
        }
        return self
    }

    /// 只有本機位址允許明文：127.0.0.0/8、::1、localhost、`*.localhost`。
    ///
    /// **刻意不含 LAN 私有網段**（192.168/10/172.16…）：同一個區網上的任何人都能
    /// 拿到原始音訊與 bearer token。若日後真要支援，必須是每個設定各自明示的
    /// opt-in 旗標＋UI 警告，不能靠放寬預設規則。
    static func isLoopbackHost(_ host: String) -> Bool {
        var value = host.trimmingCharacters(in: .whitespaces).lowercased()
        if value.hasPrefix("["), value.hasSuffix("]") {
            value = String(value.dropFirst().dropLast())
        }
        if let percent = value.firstIndex(of: "%") {
            // IPv6 zone id（fe80::1%en0）
            value = String(value[..<percent])
        }
        guard !value.isEmpty else { return false }
        if value == "localhost" || value.hasSuffix(".localhost") { return true }
        if value == "::1" || value == "0:0:0:0:0:0:0:1" { return true }
        #if canImport(Darwin)
            // inet_aton 也接受 127.1 這種簡寫形式；URL 會照收，所以判斷不能只比字串。
            var address = in_addr()
            if value.withCString({ inet_aton($0, &address) }) != 0 {
                return UInt32(bigEndian: address.s_addr) >> 24 == 127
            }
        #endif
        return false
    }
}

public enum RemoteBackendError: Error, LocalizedError, Sendable, Equatable {
    case invalidHTTPResponse
    case invalidConfiguration
    case httpStatus(Int, String)
    case notPrepared
    case modelMismatch(expected: String, actual: String)
    case unavailable(String)
    case uploadTooLarge(actual: Int64, maximum: Int64)
    case malformedEvent(String)
    case missingFinishedEvent
    case invalidAudioRange
    case insecureScheme(host: String)
    case connectivityTimeout(seconds: TimeInterval)
    case responseLineTooLarge(limit: Int)
    case responseTooLarge(limit: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration:
            return String(localized: "遠端運算設定無效")
        case .invalidHTTPResponse:
            return String(localized: "遠端服務回傳無效的 HTTP response")
        case .httpStatus(let status, let message):
            return String(localized: "遠端服務錯誤（HTTP \(status)）：\(message)")
        case .notPrepared:
            return String(localized: "遠端運算後端尚未 prepare")
        case .modelMismatch(let expected, let actual):
            return String(localized: "遠端模型版本不符：預期 \(expected)，實際 \(actual)")
        case .unavailable(let reason):
            return String(localized: "遠端運算不可用：\(reason)")
        case .uploadTooLarge(let actual, let maximum):
            return String(localized: "上傳內容 \(actual) bytes 超過上限 \(maximum) bytes")
        case .malformedEvent(let reason):
            return String(localized: "遠端事件格式錯誤：\(reason)")
        case .missingFinishedEvent:
            return String(localized: "遠端事件串流結束但沒有 finished event")
        case .invalidAudioRange:
            return String(localized: "音訊區塊不在 AudioRef 的允許範圍內")
        case .insecureScheme(let host):
            return String(
                localized: "遠端運算必須使用 https（\(host) 不是本機位址）；明文會把原始音訊與 token 送上網路")
        case .connectivityTimeout(let seconds):
            return String(
                localized: "等待網路連線超過 \(Int(seconds)) 秒仍未恢復")
        case .responseLineTooLarge(let limit):
            return String(localized: "遠端回應單行超過上限 \(limit) bytes")
        case .responseTooLarge(let limit):
            return String(localized: "遠端回應總量超過上限 \(limit) bytes")
        }
    }
}
