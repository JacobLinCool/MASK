import Foundation

public enum MaskError: Error, LocalizedError, Sendable {
    case fileNotFound(String)
    case audioDecodeFailed(String)
    case engineReturnedNoResult
    case jobNotFound(String)
    case liveSession(String)

    public var errorDescription: String? {
        switch self {
        case .fileNotFound(let path):
            return String(localized: "找不到檔案：\(path)")
        case .audioDecodeFailed(let reason):
            return String(localized: "音訊解碼失敗：\(reason)")
        case .engineReturnedNoResult:
            return String(localized: "轉錄引擎未回傳結果")
        case .jobNotFound(let id):
            return String(localized: "找不到任務：\(id)")
        case .liveSession(let message):
            return String(localized: "即時錄音：\(message)")
        }
    }
}
