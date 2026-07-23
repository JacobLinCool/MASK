import Foundation
import MaskData

public enum ExportFormat: String, Sendable, CaseIterable, Codable {
    case txt, md, srt, vtt, json, csv

    public var contentType: String {
        switch self {
        case .txt: return "text/plain; charset=utf-8"
        case .md: return "text/markdown; charset=utf-8"
        case .srt: return "application/x-subrip; charset=utf-8"
        case .vtt: return "text/vtt; charset=utf-8"
        case .json: return "application/json; charset=utf-8"
        case .csv: return "text/csv; charset=utf-8"
        }
    }
}

/// 匯出時取哪一層文字。
public enum ExportTextLayer: String, Sendable, CaseIterable, Codable {
    /// 模型原文
    case raw
    /// 後處理結果（無則退回原文）
    case processed
    /// 顯示優先序：人工編修 > 後處理 > 原文
    case edited

    public func text(from segment: SegmentRecord) -> String {
        switch self {
        case .raw: return segment.textRaw
        case .processed: return segment.textProcessed ?? segment.textRaw
        case .edited: return segment.displayText
        }
    }
}

/// 匯出用的單列資料（與資料層解耦；語者名稱由呼叫端解析——M4 起可帶人物名）。
public struct ExportSegment: Sendable {
    public var start: Double
    public var end: Double
    public var speaker: String?
    public var text: String

    public init(start: Double, end: Double, speaker: String?, text: String) {
        self.start = start
        self.end = end
        self.speaker = speaker
        self.text = text
    }
}

public enum TranscriptExporter {

    public static func export(
        format: ExportFormat,
        title: String,
        durationSeconds: Double,
        segments: [ExportSegment]
    ) -> Data {
        let content: String
        switch format {
        case .txt: content = exportTxt(segments)
        case .md: content = exportMarkdown(title: title, durationSeconds: durationSeconds, segments: segments)
        case .srt: content = exportSRT(segments)
        case .vtt: content = exportVTT(segments)
        case .json: content = exportJSON(title: title, durationSeconds: durationSeconds, segments: segments)
        case .csv: content = exportCSV(segments)
        }
        return Data(content.utf8)
    }

    /// 從 SegmentRecord 建 ExportSegment。speakerNames 以 clusterId 為 key（人名優先，
    /// 未指派用 cluster 標籤）；raw 的 localSpeakerLabel 只在塊內一致，直接輸出會把
    /// 不同塊的同編號混成一人，所以僅作為沒有 cluster 時的退路。
    public static func rows(
        from segments: [SegmentRecord],
        layer: ExportTextLayer,
        speakerNames: [String: String] = [:]
    ) -> [ExportSegment] {
        segments.map { segment in
            let display =
                segment.clusterId.flatMap { speakerNames[$0] } ?? segment.localSpeakerLabel
            return ExportSegment(
                start: segment.startTime,
                end: segment.endTime,
                speaker: display,
                text: layer.text(from: segment)
            )
        }
    }

    // MARK: - 各格式

    static func exportTxt(_ segments: [ExportSegment]) -> String {
        segments.map { segment in
            let speaker = segment.speaker.map { "\($0)：" } ?? ""
            return "[\(clockTime(segment.start))] \(speaker)\(segment.text)"
        }.joined(separator: "\n") + "\n"
    }

    static func exportMarkdown(
        title: String, durationSeconds: Double, segments: [ExportSegment]
    ) -> String {
        var lines = [
            "# \(title)",
            "",
            "時長：\(clockTime(durationSeconds))・\(segments.count) 段",
            "",
        ]
        for segment in segments {
            let speaker = segment.speaker.map { "**\($0)**：" } ?? ""
            lines.append("- `\(clockTime(segment.start))` \(speaker)\(segment.text)")
        }
        return lines.joined(separator: "\n") + "\n"
    }

    static func exportSRT(_ segments: [ExportSegment]) -> String {
        segments.enumerated().map { index, segment in
            let speaker = segment.speaker.map { "\($0): " } ?? ""
            return """
                \(index + 1)
                \(srtTime(segment.start)) --> \(srtTime(segment.end))
                \(speaker)\(segment.text)
                """
        }.joined(separator: "\n\n") + "\n"
    }

    static func exportVTT(_ segments: [ExportSegment]) -> String {
        var blocks = ["WEBVTT"]
        for segment in segments {
            let speakerTag = segment.speaker.map { "<v \($0)>" } ?? ""
            blocks.append(
                """
                \(vttTime(segment.start)) --> \(vttTime(segment.end))
                \(speakerTag)\(segment.text)
                """)
        }
        return blocks.joined(separator: "\n\n") + "\n"
    }

    static func exportJSON(
        title: String, durationSeconds: Double, segments: [ExportSegment]
    ) -> String {
        struct Output: Codable {
            var title: String
            var durationSeconds: Double
            var segments: [Segment]
            struct Segment: Codable {
                var start: Double
                var end: Double
                var speaker: String?
                var text: String
            }
        }
        let output = Output(
            title: title,
            durationSeconds: durationSeconds,
            segments: segments.map {
                .init(start: $0.start, end: $0.end, speaker: $0.speaker, text: $0.text)
            }
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        guard let data = try? encoder.encode(output) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }

    static func exportCSV(_ segments: [ExportSegment]) -> String {
        var lines = ["start,end,speaker,text"]
        for segment in segments {
            lines.append(
                [
                    String(format: "%.2f", segment.start),
                    String(format: "%.2f", segment.end),
                    csvField(segment.speaker ?? ""),
                    csvField(segment.text),
                ].joined(separator: ","))
        }
        return lines.joined(separator: "\n") + "\n"
    }

    // MARK: - 時間格式

    /// H:MM:SS（給人看的）
    public static func clockTime(_ seconds: Double) -> String {
        let total = Int(seconds)
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        return h > 0
            ? String(format: "%d:%02d:%02d", h, m, s)
            : String(format: "%d:%02d", m, s)
    }

    /// HH:MM:SS,mmm（SRT）
    static func srtTime(_ seconds: Double) -> String {
        formattedTime(seconds, separator: ",")
    }

    /// HH:MM:SS.mmm（VTT）
    static func vttTime(_ seconds: Double) -> String {
        formattedTime(seconds, separator: ".")
    }

    private static func formattedTime(_ seconds: Double, separator: String) -> String {
        let clamped = max(0, seconds)
        let total = Int(clamped)
        let ms = Int((clamped - Double(total)) * 1000)
        return String(
            format: "%02d:%02d:%02d%@%03d",
            total / 3600, (total % 3600) / 60, total % 60, separator, ms)
    }

    static func csvField(_ value: String) -> String {
        if value.contains(where: { $0 == "," || $0 == "\"" || $0 == "\n" }) {
            return "\"\(value.replacingOccurrences(of: "\"", with: "\"\""))\""
        }
        return value
    }
}
