import Foundation
import Testing

@testable import MilkTranscribeCore

@Suite("MossSegmentParser")
struct MossSegmentParserTests {

    @Test("真實輸出 fixture：40 段全部解析成功")
    func parsesRealFixture() throws {
        let url = try #require(
            Bundle.module.url(
                forResource: "moss_segments", withExtension: "json", subdirectory: "Fixtures"))
        let data = try Data(contentsOf: url)
        let segments = try MossSegmentParser.parse(jsonData: data)

        #expect(segments.count == 40)
        for segment in segments {
            #expect(segment.end >= segment.start)
            #expect(!segment.text.isEmpty)
            // 語者標籤應從 "[S01] " 前綴抽出，且前綴要剝乾淨
            #expect(segment.speakerLabel?.hasPrefix("S") == true)
            #expect(!segment.text.hasPrefix("[S"))
        }
        let speakers = Set(segments.compactMap(\.speakerLabel))
        #expect(speakers.contains("S01"))
    }

    @Test("speaker_id key 優先於前綴")
    func prefersSpeakerIdKey() {
        let segment = MossSegmentParser.parseOne([
            "start": 1.0, "end": 2.0, "speaker_id": "S02", "text": "[S02] 你好",
        ])
        #expect(segment?.speakerLabel == "S02")
        #expect(segment?.text == "你好")
    }

    @Test("數值型別容錯：Int、String、NSNumber 都要吃")
    func toleratesNumericTypes() {
        #expect(MossSegmentParser.parseOne(["start": 1, "end": "2.5", "text": "a"]) != nil)
        #expect(
            MossSegmentParser.parseOne([
                "start": NSNumber(value: 0.5), "end": NSNumber(value: 3), "text": "b",
            ]) != nil)
        // 缺 key → nil，不 crash
        #expect(MossSegmentParser.parseOne(["start": 1.0, "text": "c"]) == nil)
        #expect(MossSegmentParser.parseOne(["start": "abc", "end": 2.0, "text": "d"]) == nil)
    }

    @Test("串流文字：完整片段解析、結尾未完成片段忽略")
    func parsesStreamText() {
        let text = "[0.0][S01] 大家好 [2.5][2.5][S02] 哈囉，我是 [5.0][5.0][S01] 那我們開始"
        let segments = MossSegmentParser.parse(streamText: text)
        #expect(segments.count == 2)
        #expect(segments[0].speakerLabel == "S01")
        #expect(segments[0].text == "大家好")
        #expect(segments[0].start == 0.0)
        #expect(segments[0].end == 2.5)
        #expect(segments[1].speakerLabel == "S02")
        #expect(segments[1].text == "哈囉，我是")
    }

    @Test("串流文字：逗號小數與跨行")
    func parsesCommaDecimalAndNewlines() {
        let text = "[1,5][S03] 第一行\n第二行 [3,25]"
        let segments = MossSegmentParser.parse(streamText: text)
        #expect(segments.count == 1)
        #expect(segments[0].start == 1.5)
        #expect(segments[0].end == 3.25)
        #expect(segments[0].text.contains("第二行"))
    }

    @Test("串流文字：空白內容與無效區間跳過")
    func skipsEmptyAndInvalid() {
        // 空文字片段
        #expect(MossSegmentParser.parse(streamText: "[0.0][S01]  [1.0]").isEmpty)
        // end < start
        #expect(MossSegmentParser.parse(streamText: "[5.0][S01] 倒退 [1.0]").isEmpty)
        // 完全不含格式
        #expect(MossSegmentParser.parse(streamText: "純文字沒有時間戳").isEmpty)
    }
}

@Suite("TextMetrics")
struct TextMetricsTests {

    @Test("中文逐字、英文按詞、標點忽略")
    func mixedCounting() {
        #expect(TextMetrics.charCount("你好世界") == 4)
        #expect(TextMetrics.charCount("hello world") == 2)
        #expect(TextMetrics.charCount("我用 MacBook Pro 開發") == 6)  // 4 CJK + 2 words
        #expect(TextMetrics.charCount("，。！？") == 0)
        #expect(TextMetrics.charCount("") == 0)
        #expect(TextMetrics.charCount("易用性測試 usability testing") == 7)  // 5 CJK + 2
    }

    @Test("數字與變音符歐文算詞")
    func numbersAndDiacritics() {
        #expect(TextMetrics.charCount("2026 年") == 2)  // "2026" 一詞 + 年
        #expect(TextMetrics.charCount("café") == 1)
    }
}
