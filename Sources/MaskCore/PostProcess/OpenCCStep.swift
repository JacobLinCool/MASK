import Foundation
import OpenCC

/// OpenCC 簡繁轉換。ChineseConverter 初始化要載字典，用 lock 快取單一實例。
public final class OpenCCStep: PostProcessStep, @unchecked Sendable {
    public enum Direction: Sendable {
        /// 簡體 → 正體＋台灣標準＋台灣用語（等同 OpenCC s2twp）
        case simplifiedToTaiwan
        /// 正體 → 簡體
        case traditionalToSimplified

        var options: ChineseConverter.Options {
            switch self {
            case .simplifiedToTaiwan: return [.traditionalize, .twStandard, .twIdiom]
            case .traditionalToSimplified: return [.simplify]
            }
        }

        var id: String {
            switch self {
            case .simplifiedToTaiwan: return "opencc_s2twp"
            case .traditionalToSimplified: return "opencc_t2s"
            }
        }
    }

    public let id: String
    public let displayName: String
    public let processorRevision = "SwiftyOpenCC@2.0.0-beta"
    public var processorConfig: String? { id }
    private let direction: Direction
    private let lock = NSLock()
    private var converter: ChineseConverter?

    public init(direction: Direction = .simplifiedToTaiwan) {
        self.direction = direction
        self.id = direction.id
        self.displayName = direction == .simplifiedToTaiwan ? "簡轉繁（台灣用語）" : "繁轉簡"
    }

    public func process(_ text: String) throws -> String {
        lock.lock()
        defer { lock.unlock() }
        if converter == nil {
            converter = try ChineseConverter(options: direction.options)
        }
        return converter!.convert(text)
    }
}
