import Foundation
import Testing

@testable import MaskCore
@testable import MaskData

@Suite("TranscriptExporter")
struct TranscriptExporterTests {

    private let segments = [
        ExportSegment(start: 0, end: 2.5, speaker: "S01", text: "大家好"),
        ExportSegment(start: 62.5, end: 65.0, speaker: "S02", text: "含,逗號與\"引號\""),
        ExportSegment(start: 3661.25, end: 3663.0, speaker: nil, text: "超過一小時"),
    ]

    @Test("SRT：序號、逗號毫秒、語者前綴")
    func srt() {
        let output = String(
            decoding: TranscriptExporter.export(
                format: .srt, title: "t", durationSeconds: 3663, segments: segments),
            as: UTF8.self)
        #expect(output.contains("1\n00:00:00,000 --> 00:00:02,500\nS01: 大家好"))
        #expect(output.contains("2\n00:01:02,500 --> 00:01:05,000\nS02: 含,逗號與\"引號\""))
        #expect(output.contains("3\n01:01:01,250 --> 01:01:03,000\n超過一小時"))
    }

    @Test("VTT：header、點號毫秒、voice tag")
    func vtt() {
        let output = String(
            decoding: TranscriptExporter.export(
                format: .vtt, title: "t", durationSeconds: 3663, segments: segments),
            as: UTF8.self)
        #expect(output.hasPrefix("WEBVTT\n"))
        #expect(output.contains("00:00:00.000 --> 00:00:02.500\n<v S01>大家好"))
        #expect(output.contains("01:01:01.250 --> 01:01:03.000\n超過一小時"))
    }

    @Test("CSV：逗號與引號跳脫")
    func csv() {
        let output = String(
            decoding: TranscriptExporter.export(
                format: .csv, title: "t", durationSeconds: 100, segments: segments),
            as: UTF8.self)
        let lines = output.split(separator: "\n")
        #expect(lines[0] == "start,end,speaker,text")
        #expect(output.contains("\"含,逗號與\"\"引號\"\"\""))
    }

    @Test("TXT 與 Markdown 基本結構")
    func txtAndMarkdown() {
        let txt = String(
            decoding: TranscriptExporter.export(
                format: .txt, title: "t", durationSeconds: 100, segments: segments),
            as: UTF8.self)
        #expect(txt.contains("[0:00] S01：大家好"))
        #expect(txt.contains("[1:01:01] 超過一小時"))

        let md = String(
            decoding: TranscriptExporter.export(
                format: .md, title: "訪談", durationSeconds: 100, segments: segments),
            as: UTF8.self)
        #expect(md.hasPrefix("# 訪談\n"))
        #expect(md.contains("- `0:00` **S01**：大家好"))
    }

    @Test("JSON 匯出可回讀")
    func json() throws {
        let data = TranscriptExporter.export(
            format: .json, title: "訪談", durationSeconds: 100, segments: segments)
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        #expect(object?["title"] as? String == "訪談")
        #expect((object?["segments"] as? [[String: Any]])?.count == 3)
    }

    @Test("文字層選擇：raw / processed / edited")
    func layers() {
        let segment = SegmentRecord(
            transcriptId: "t", idx: 0, startTime: 0, endTime: 1,
            textRaw: "原文", textProcessed: "處理後", textEdited: "編修後")
        #expect(ExportTextLayer.raw.text(from: segment) == "原文")
        #expect(ExportTextLayer.processed.text(from: segment) == "處理後")
        #expect(ExportTextLayer.edited.text(from: segment) == "編修後")

        let noEdit = SegmentRecord(
            transcriptId: "t", idx: 0, startTime: 0, endTime: 1,
            textRaw: "原文", textProcessed: "處理後")
        #expect(ExportTextLayer.edited.text(from: noEdit) == "處理後")

        let rawOnly = SegmentRecord(
            transcriptId: "t", idx: 0, startTime: 0, endTime: 1, textRaw: "原文")
        #expect(ExportTextLayer.processed.text(from: rawOnly) == "原文")
    }

    @Test("speakerNames 以 clusterId 對映人名；無 cluster 退回塊內標籤")
    func speakerNames() {
        let records = [
            SegmentRecord(
                transcriptId: "t", idx: 0, startTime: 0, endTime: 1,
                textRaw: "hi", localSpeakerLabel: "S01", clusterId: "c1"),
            SegmentRecord(
                transcriptId: "t", idx: 1, startTime: 1, endTime: 2,
                textRaw: "yo", chunkIndex: 1, localSpeakerLabel: "S01"),
        ]
        let rows = TranscriptExporter.rows(
            from: records, layer: .raw, speakerNames: ["c1": "小明"])
        #expect(rows[0].speaker == "小明")
        // 不同塊的 S01 不是同一人——沒有 cluster 對映時保留 raw 標籤而非借用 c1 的名字
        #expect(rows[1].speaker == "S01")
    }
}
