import Foundation

public enum MilkTranscribeError: Error, LocalizedError, Sendable {
    case fileNotFound(String)
    case audioDecodeFailed(String)
    case engineReturnedNoResult
    case speakerAnalysisFailed(String)
    case jobNotFound(String)
    case liveSession(String)
    case notFound(String)
    case invalidInput(String)

    public var errorDescription: String? {
        switch self {
        case .fileNotFound(let path):
            return String(localized: "找不到檔案：\(path)")
        case .audioDecodeFailed(let reason):
            return String(localized: "音訊解碼失敗：\(reason)")
        case .engineReturnedNoResult:
            return String(localized: "轉錄引擎未回傳結果")
        case .speakerAnalysisFailed(let reason):
            return String(localized: "語者分析失敗：\(reason)")
        case .jobNotFound(let id):
            return String(localized: "找不到任務：\(id)")
        case .liveSession(let message):
            return String(localized: "即時錄音：\(message)")
        case .notFound(let what):
            return String(localized: "找不到：\(what)")
        case .invalidInput(let reason):
            return String(localized: "輸入無效：\(reason)")
        }
    }
}
