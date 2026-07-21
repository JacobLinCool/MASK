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
            return "找不到檔案：\(path)"
        case .audioDecodeFailed(let reason):
            return "音訊解碼失敗：\(reason)"
        case .engineReturnedNoResult:
            return "轉錄引擎未回傳結果"
        case .jobNotFound(let id):
            return "找不到任務：\(id)"
        case .liveSession(let message):
            return "即時錄音：\(message)"
        }
    }
}
