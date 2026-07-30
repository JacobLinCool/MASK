import FlyingFox
import Foundation
import MilkTranscribeCore
import MilkTranscribeData
import os

/// HTTP 邊界的**唯一**錯誤出口。
///
/// 三條硬性規則：
/// 1. reason phrase 一律用 FlyingFox 的標準 ASCII 常數。RFC 9110 的 reason-phrase 只容得下
///    ASCII，而 FlyingFox 把它原樣接進 status line；塞中文會送出非 ASCII bytes，
///    任何含 CR/LF 的訊息會直接把 response 撕成兩半。
/// 2. body 形狀固定 `{"error": "…"}`（就是既有的 `ErrorDTO`），不新增欄位。
///    要更多資訊請走 log。
/// 3. 沒列在對映表裡的錯誤只回固定訊息，細節只進 log——`String(describing:)` 對 GRDB
///    `DatabaseError` 會吐出 SQL 全文，對 `NSError` 會吐出 `NSFilePath`。
///
/// 判準：**4xx = 呼叫端改請求就能修好；5xx = 改不了。** 有疑義一律往 5xx + redacted 靠。
enum ErrorResponder {

    static let log = Logger(subsystem: "com.jacoblincool.MilkTranscribe", category: "http")

    /// 不含路徑、SQL、bind 參數的通用訊息。
    static let genericMessage = "伺服器內部錯誤"

    /// 純資料：好單測，不做 I/O、不做 log。
    struct Mapping: Equatable, Sendable {
        var status: HTTPStatusCode
        /// 進 `ErrorDTO.error`，會送到呼叫端。
        var clientMessage: String
        /// **只**進 log，永不外流。
        var logDetail: String?
    }

    // MARK: - 純函式對映

    static func mapping(for error: any Error) -> Mapping {
        switch error {
        case let error as APIError: return mapping(for: error)
        case let error as MilkTranscribeError: return mapping(for: error)
        case let error as MilkTranscribeDataError: return mapping(for: error)
        case let error as CodexSummaryBridgeError: return mapping(for: error)
        case let error as AudioReferenceError:
            // 只有 id 與秒數，沒有路徑。
            return Mapping(
                status: .badRequest,
                clientMessage: error.errorDescription ?? genericMessage,
                logDetail: nil)
        case let error as DecodingError:
            return Mapping(
                status: .badRequest,
                clientMessage: describe(error),
                logDetail: String(describing: error))
        case is CancellationError:
            return Mapping(
                status: .serviceUnavailable,
                clientMessage: "要求已取消",
                logDetail: nil)
        default:
            return Mapping(
                status: .internalServerError,
                clientMessage: genericMessage,
                logDetail: String(describing: error))
        }
    }

    private static func mapping(for error: APIError) -> Mapping {
        switch error {
        case .badRequest(let message):
            return Mapping(status: .badRequest, clientMessage: message, logDetail: nil)
        case .unauthorized:
            return Mapping(status: .unauthorized, clientMessage: "未授權", logDetail: nil)
        case .notFound(let what):
            // 文案不可改：既有測試斷言 body 含「找不到」。
            return Mapping(status: .notFound, clientMessage: "找不到 \(what)", logDetail: nil)
        case .conflict(let message):
            return Mapping(status: .conflict, clientMessage: message, logDetail: nil)
        }
    }

    private static func mapping(for error: MilkTranscribeError) -> Mapping {
        let described = error.errorDescription ?? genericMessage
        switch error {
        case .invalidInput, .liveSession:
            // 兩者的訊息都是靜態在地化字串，無 PII。
            return Mapping(status: .badRequest, clientMessage: described, logDetail: nil)
        case .fileNotFound(let path):
            // 400 而非 404：URL 指涉的資源存在，出問題的是 body 裡的路徑欄位。
            // 絕對路徑含使用者家目錄名稱（managed audio 路徑），只回檔名。
            return Mapping(
                status: .badRequest,
                clientMessage: "找不到檔案：\(URL(fileURLWithPath: path).lastPathComponent)",
                logDetail: path)
        case .audioDecodeFailed(let reason):
            // reason 可能是 AVFoundation 的 localizedDescription，含完整路徑。
            return Mapping(
                status: .badRequest, clientMessage: "音訊解碼失敗", logDetail: reason)
        case .notFound, .jobNotFound:
            return Mapping(status: .notFound, clientMessage: described, logDetail: nil)
        case .speakerAnalysisFailed(let reason):
            return Mapping(
                status: .internalServerError, clientMessage: "語者分析失敗", logDetail: reason)
        case .engineReturnedNoResult:
            return Mapping(
                status: .internalServerError, clientMessage: described, logDetail: nil)
        }
    }

    private static func mapping(for error: MilkTranscribeDataError) -> Mapping {
        let described = error.errorDescription ?? genericMessage
        switch error {
        case .invalidTiming, .defaultCollectionImmutable, .segmentClusterMismatch:
            // 三者的動態部分都只有數字或呼叫端自己給的 id。
            return Mapping(status: .badRequest, clientMessage: described, logDetail: nil)
        case .recordingNotFound, .artifactNotFound:
            return Mapping(status: .notFound, clientMessage: described, logDetail: nil)
        case .stalePipelineResult:
            return Mapping(
                status: .conflict,
                clientMessage: "資料在處理期間已被更動，請重新讀取後再試",
                logDetail: described)
        case .staleActiveArtifact:
            return Mapping(
                status: .conflict,
                clientMessage: "處理期間逐字稿被編修過，這次的處理結果沒有自動套用；"
                    + "產出的版本仍在逐字稿處理歷程中，可手動切換過去",
                logDetail: described)
        case .invalidPipelineWriteSet, .invalidModelIdentifier, .inconsistentModelIdentifiers:
            // 內部不變式違反／伺服器設定問題：呼叫端改請求也無濟於事。
            return Mapping(
                status: .internalServerError,
                clientMessage: genericMessage,
                logDetail: described)
        }
    }

    private static func mapping(for error: CodexSummaryBridgeError) -> Mapping {
        switch error {
        case .unauthorized:
            return Mapping(status: .unauthorized, clientMessage: "未授權", logDetail: nil)
        case .sessionNotFound(let jobId):
            return Mapping(
                status: .notFound,
                clientMessage: "找不到 Codex 摘要工作 \(jobId)",
                logDetail: nil)
        case .invalidContent(let message):
            return Mapping(status: .badRequest, clientMessage: message, logDetail: nil)
        }
    }

    /// 只揭露欄位名（那是我們自己的 schema），不吐 `DecodingError` 的完整 dump——
    /// `Context.debugDescription` 是無界的，會把整段 JSON 帶出去。
    static func describe(_ error: DecodingError) -> String {
        func path(_ context: DecodingError.Context) -> String {
            context.codingPath.map(\.stringValue).joined(separator: ".")
        }
        switch error {
        case .keyNotFound(let key, _):
            return "缺少欄位 \(key.stringValue)"
        case .typeMismatch(_, let context), .valueNotFound(_, let context):
            return "欄位型別不符：\(path(context))"
        case .dataCorrupted:
            return "JSON 格式錯誤"
        @unknown default:
            return "JSON 解析失敗"
        }
    }

    // MARK: - 產生 response（唯一有 side effect 的入口）

    static func response(for error: any Error) -> HTTPResponse {
        let mapping = mapping(for: error)
        let kind = String(describing: type(of: error))
        if mapping.status.code >= 500 {
            log.error(
                "http \(mapping.status.code, privacy: .public) \(kind, privacy: .public): \(mapping.logDetail ?? mapping.clientMessage, privacy: .private)"
            )
        } else if let detail = mapping.logDetail {
            log.debug(
                "http \(mapping.status.code, privacy: .public) \(kind, privacy: .public): \(detail, privacy: .private)"
            )
        }
        var response = MilkTranscribeHTTPServer.json(
            ErrorDTO(error: mapping.clientMessage), status: mapping.status)
        if mapping.status.code == 401 {
            response.headers[HTTPHeader("WWW-Authenticate")] = "Bearer"
        }
        return response
    }
}
