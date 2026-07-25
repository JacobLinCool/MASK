import Foundation

/// 資料層自身的驗證錯誤（不依賴上層的 MaskError）。
public enum MaskDataError: Error, LocalizedError, Equatable {
    case invalidTiming(start: Double, end: Double)

    public var errorDescription: String? {
        switch self {
        case .invalidTiming(let start, let end):
            return String(
                localized: "片段時間無效：結束（\(end)）必須大於開始（\(start)）")
        }
    }
}
