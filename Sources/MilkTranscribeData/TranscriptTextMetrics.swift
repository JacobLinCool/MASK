import Foundation

/// 逐字稿的統計字數規則。
///
/// 放在 MilkTranscribeData 的理由：`segments.charCount` 是 `textCurrent` 的物化投影，
/// 而唯一的寫入者是 `ArtifactRepository.activate`（在 SQL transaction 內）。
/// 投影的維護者必須自己算得出這個數字，否則切版本／人工編修後統計會停留在
/// 轉錄當下的舊值。
///
/// 規則本身與 `MilkTranscribeCore.TextMetrics.charCount` 相同，且以這一份為準——
/// MilkTranscribeCore 的同名 API 應轉呼叫這裡，避免兩份規則各自漂移。
public enum TranscriptTextMetrics {
    /// 統計用字數：CJK（漢字／假名／諺文）逐字計，拉丁與數字以詞計，忽略標點空白。
    public static func charCount(_ text: String) -> Int {
        var cjkCount = 0
        var wordCount = 0
        var inWord = false

        for scalar in text.unicodeScalars {
            if isCJK(scalar) {
                cjkCount += 1
                inWord = false
            } else if isWordCharacter(scalar) {
                if !inWord {
                    wordCount += 1
                    inWord = true
                }
            } else {
                inWord = false
            }
        }
        return cjkCount + wordCount
    }

    private static func isCJK(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x4E00...0x9FFF,  // CJK Unified Ideographs
            0x3400...0x4DBF,  // Extension A
            0x2_0000...0x2_A6DF,  // Extension B
            0xF900...0xFAFF,  // Compatibility Ideographs
            0x3040...0x30FF,  // ひらがな・カタカナ
            0xAC00...0xD7AF:  // 한글
            return true
        default:
            return false
        }
    }

    private static func isWordCharacter(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x30...0x39, 0x41...0x5A, 0x61...0x7A:  // 0-9 A-Z a-z
            return true
        case 0xC0...0x24F:  // Latin-1 Supplement + Extended（帶變音符的歐文）
            return true
        default:
            return false
        }
    }
}
