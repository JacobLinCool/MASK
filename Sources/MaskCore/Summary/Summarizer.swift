import Foundation
import MaskData

/// 文字生成引擎抽象（測試用 mock；正式為 FoundationModelSummaryEngine）。
public protocol SummaryEngine: Sendable {
    var engineName: String { get }
    var isAvailable: Bool { get }
    /// instructions＝角色與規則、input＝要處理的內容，回傳生成文字。
    func generate(instructions: String, input: String) async throws -> String
}

/// map-reduce 摘要協調器。
/// Apple Foundation Models context 只有 4096 tokens——長逐字稿必須先逐段濃縮（map）
/// 再合併產出（reduce）；筆記太長時遞迴再濃縮。
public struct Summarizer: Sendable {

    /// map 每段輸入的字元上限（中文 1 字≈1–2 tokens，加上指示留餘裕）。
    public var chunkCharacterLimit: Int
    /// reduce 輸入（全部筆記合併）的字元上限，超過就遞迴合併。
    public var reduceCharacterLimit: Int

    private let engine: any SummaryEngine

    public init(
        engine: any SummaryEngine,
        chunkCharacterLimit: Int = 1600,
        reduceCharacterLimit: Int = 1800
    ) {
        self.engine = engine
        self.chunkCharacterLimit = chunkCharacterLimit
        self.reduceCharacterLimit = reduceCharacterLimit
    }

    /// 逐字稿指紋：內容改了（編修／重跑後處理）就不一致 → 摘要標記過期。
    public static func fingerprint(transcriptId: String, segments: [SegmentRecord]) -> String {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        func mix(_ string: String) {
            for byte in string.utf8 {
                hash ^= UInt64(byte)
                hash = hash &* 0x0000_0100_0000_01B3
            }
        }
        mix(transcriptId)
        for segment in segments {
            mix(segment.displayText)
            mix("|")
        }
        return String(format: "%016llx-%d", hash, segments.count)
    }

    /// 把 segments 組成帶時間與語者名的逐字稿行。
    public static func transcriptLines(
        segments: [SegmentRecord], speakerNames: [String: String]
    ) -> [String] {
        segments.map { segment in
            let name =
                segment.clusterId.flatMap { speakerNames[$0] }
                ?? segment.localSpeakerLabel ?? "？"
            return
                "[\(TranscriptExporter.clockTime(segment.startTime))] \(name)：\(segment.displayText)"
        }
    }

    /// 依字元上限把行切塊（不拆行）。
    static func chunk(lines: [String], limit: Int) -> [String] {
        var chunks: [String] = []
        var current = ""
        for line in lines {
            if !current.isEmpty, current.count + line.count + 1 > limit {
                chunks.append(current)
                current = ""
            }
            current += current.isEmpty ? line : "\n" + line
        }
        if !current.isEmpty { chunks.append(current) }
        return chunks
    }

    /// 產生摘要。progress 回報 0–1。
    public func summarize(
        template: SummaryTemplate,
        segments: [SegmentRecord],
        speakerNames: [String: String],
        title: String,
        progress: @Sendable (Double, String) async -> Void = { _, _ in }
    ) async throws -> String {
        guard engine.isAvailable else {
            throw MaskError.liveSession("摘要引擎不可用（需要啟用 Apple Intelligence）")
        }
        guard !segments.isEmpty else {
            throw MaskError.engineReturnedNoResult
        }

        let lines = Self.transcriptLines(segments: segments, speakerNames: speakerNames)
        let chunks = Self.chunk(lines: lines, limit: chunkCharacterLimit)

        // map：逐塊濃縮（單塊直接跳過 map，原文就夠短）
        var notes: [String]
        if chunks.count == 1 {
            notes = chunks
        } else {
            notes = []
            for (index, chunk) in chunks.enumerated() {
                await progress(
                    0.8 * Double(index) / Double(chunks.count),
                    "濃縮 \(index + 1)/\(chunks.count)")
                let note = try await engine.generate(
                    instructions: SummaryTemplate.mapInstructions, input: chunk)
                notes.append(note)
            }
        }

        // 筆記總長仍超過 reduce 上限 → 遞迴合併
        var rounds = 0
        while notes.joined(separator: "\n").count > reduceCharacterLimit, notes.count > 1,
            rounds < 4
        {
            rounds += 1
            await progress(0.82, "再濃縮（第 \(rounds) 輪）")
            let regrouped = Self.chunk(lines: notes, limit: reduceCharacterLimit)
            var merged: [String] = []
            for group in regrouped {
                let note = try await engine.generate(
                    instructions: SummaryTemplate.mapInstructions, input: group)
                merged.append(note)
            }
            notes = merged
        }

        // reduce：套模板產出最終 Markdown
        await progress(0.9, "彙整輸出")
        let input = "錄音標題：\(title)\n\n" + notes.joined(separator: "\n\n")
        let output = try await engine.generate(
            instructions: template.reduceInstructions, input: input)
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw MaskError.engineReturnedNoResult }
        return trimmed
    }
}
