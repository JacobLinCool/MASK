import Foundation

/// 轉錄引擎輸出的單一片段（typed，取代上游的 [[String: Any]]）。
public struct MossSegment: Sendable, Equatable, Codable {
    public var start: Double
    public var end: Double
    /// 模型輸出的 local 語者標籤，如 "S01"。僅同一 chunk 內一致。
    public var speakerLabel: String?
    /// 已剝除 "[S01] " 前綴的純文字。
    public var text: String
    /// 來自長音訊切塊的第幾塊（單塊＝0）。speakerLabel 僅在同 chunkIndex 內一致。
    public var chunkIndex: Int

    public init(start: Double, end: Double, speakerLabel: String?, text: String, chunkIndex: Int = 0) {
        self.start = start
        self.end = end
        self.speakerLabel = speakerLabel
        self.text = text
        self.chunkIndex = chunkIndex
    }
}

/// 容錯解析 mlx-audio-swift `STTOutput.segments`（[[String: Any]]）。
/// 上游型別未定，key 缺漏、數值型別不定（NSNumber/String）都要吃得下。
public enum MossSegmentParser {

    public static func parse(_ raw: [[String: Any]]) -> [MossSegment] {
        raw.compactMap { parseOne($0) }
    }

    /// 測試 fixture 用：從 JSON data 解析。
    public static func parse(jsonData: Data) throws -> [MossSegment] {
        guard let array = try JSONSerialization.jsonObject(with: jsonData) as? [[String: Any]]
        else { return [] }
        return parse(array)
    }

    static func parseOne(_ dict: [String: Any]) -> MossSegment? {
        guard let start = doubleValue(dict["start"]),
            let end = doubleValue(dict["end"]),
            var text = dict["text"] as? String
        else { return nil }

        var speaker = dict["speaker_id"] as? String
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let speakerPrefix = /^\[(S\d+)\]\s*/
        if let match = text.firstMatch(of: speakerPrefix) {
            if speaker == nil { speaker = String(match.1) }
            text = String(text[match.range.upperBound...])
        }
        return MossSegment(start: start, end: end, speakerLabel: speaker, text: text)
    }

    static func doubleValue(_ any: Any?) -> Double? {
        switch any {
        case let d as Double: return d
        case let i as Int: return Double(i)
        case let n as NSNumber: return n.doubleValue
        case let s as String: return Double(s)
        default: return nil
        }
    }

    /// 從（串流累積中的）MOSS 原始輸出文字解析「已完成」的 segments。
    /// 正則與上游 parseSegments 一致：`[start][Sxx] text [end]`；
    /// 支援逗號小數與跨行文字；結尾未完成的片段自然不會被匹配。
    public static func parse(streamText: String) -> [MossSegment] {
        let pattern = #"\[(\d+(?:[\.,]\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:[\.,]\d+)?)\]"#
        guard
            let regex = try? NSRegularExpression(
                pattern: pattern, options: [.dotMatchesLineSeparators])
        else { return [] }

        let nsText = streamText as NSString
        let matches = regex.matches(
            in: streamText, options: [], range: NSRange(location: 0, length: nsText.length))

        var segments: [MossSegment] = []
        for match in matches {
            guard match.numberOfRanges == 5,
                let start = timestampValue(nsText.substring(with: match.range(at: 1))),
                let end = timestampValue(nsText.substring(with: match.range(at: 4))),
                end >= start
            else { continue }
            let speaker = nsText.substring(with: match.range(at: 2))
            let text = nsText.substring(with: match.range(at: 3))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            segments.append(
                MossSegment(start: start, end: end, speakerLabel: speaker, text: text))
        }
        return segments
    }

    private static func timestampValue(_ text: String) -> Double? {
        Double(text.replacingOccurrences(of: ",", with: "."))
    }
}
