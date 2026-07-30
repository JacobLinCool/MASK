import Foundation

/// 盤古之白：在 CJK 與拉丁字母／數字之間補半形空格。
/// 自行實作（現成 pangu.swift 已停更多年），規則保持最小核心：
/// 只處理「CJK ↔ 英數」相鄰，不動標點與既有空白。
public struct PanguStep: PostProcessStep {
    public let id = "pangu"
    public let displayName = "盤古之白（中英加空格）"
    public let processorRevision = "milk-transcribe@1"

    public init() {}

    public func process(_ text: String) -> String {
        Self.spaced(text)
    }

    static func spaced(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        var result = String.UnicodeScalarView()
        result.reserveCapacity(text.unicodeScalars.count + 8)

        var previous: Unicode.Scalar?
        for scalar in text.unicodeScalars {
            if let previous,
                (isCJK(previous) && isLatinOrDigit(scalar))
                    || (isLatinOrDigit(previous) && isCJK(scalar))
            {
                result.append(" ")
            }
            result.append(scalar)
            previous = scalar
        }
        return String(result)
    }

    static func isCJK(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0x2_0000...0x2_A6DF,
            0xF900...0xFAFF, 0x3040...0x30FF, 0xAC00...0xD7AF:
            return true
        default:
            return false
        }
    }

    static func isLatinOrDigit(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x30...0x39, 0x41...0x5A, 0x61...0x7A, 0xC0...0x24F:
            return true
        default:
            return false
        }
    }
}
