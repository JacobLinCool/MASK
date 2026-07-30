import AVFoundation
import Foundation
import GRDB
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

// MARK: - 合成向量工具

/// 在單位向量 base 上加一點確定性擾動再 normalize。
private func synthVector(base: Int, jitter: Double, seed: Int, dims: Int = 8) -> [Float] {
    var vector = [Float](repeating: 0, count: dims)
    vector[base] = 1.0
    var state = UInt64(seed &+ 1)
    for i in 0..<dims {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let noise = (Double(state >> 40) / Double(UInt32.max)) - 0.001
        vector[i] += Float(noise * jitter)
    }
    return VectorMath.normalize(vector)
}

@Suite("VectorMath")
struct VectorMathTests {

    @Test("cosine 與 normalize")
    func basics() {
        #expect(abs(VectorMath.cosine([1, 0], [1, 0]) - 1.0) < 1e-9)
        #expect(abs(VectorMath.cosine([1, 0], [0, 1])) < 1e-9)
        #expect(abs(VectorMath.cosine([1, 0], [-1, 0]) + 1.0) < 1e-9)

        let normalized = VectorMath.normalize([3, 4])
        #expect(abs(normalized[0] - 0.6) < 1e-6)
        #expect(abs(normalized[1] - 0.8) < 1e-6)
    }

    @Test("weightedMean 偏向高權重")
    func weightedMean() {
        let mean = VectorMath.weightedMean([
            (vector: [1, 0], weight: 9),
            (vector: [0, 1], weight: 1),
        ])
        #expect(mean[0] > mean[1])
        let norm = (Double(mean[0]) * Double(mean[0]) + Double(mean[1]) * Double(mean[1]))
            .squareRoot()
        #expect(abs(norm - 1.0) < 1e-6)
    }
}

@Suite("RecordingSpeakerAttribution")
struct RecordingSpeakerAttributionTests {
    private let a = synthVector(base: 0, jitter: 0.02, seed: 1)
    private let b = synthVector(base: 1, jitter: 0.02, seed: 2)

    private func observation(
        _ id: String,
        _ start: Double,
        _ label: String,
        chunk: Int,
        vector: [Float],
        fluid: String
    ) -> SpeakerSegmentObservation {
        SpeakerSegmentObservation(
            segment: SpeakerEvidenceSegment(
                id: id, start: start, end: start + 3,
                chunkIndex: chunk, localSpeakerLabel: label),
            embedding: vector,
            fluidSpeakerId: fluid)
    }

    @Test("MOSS rank 取獨立 chunk counts 的下中位數")
    func mossRankUsesLowerMedian() throws {
        let segments = [
            SpeakerEvidenceSegment(id: "a", start: 0, end: 1, chunkIndex: 0, localSpeakerLabel: "S1"),
            SpeakerEvidenceSegment(id: "b", start: 1, end: 2, chunkIndex: 0, localSpeakerLabel: "S2"),
            SpeakerEvidenceSegment(id: "c", start: 2, end: 3, chunkIndex: 1, localSpeakerLabel: "S1"),
            SpeakerEvidenceSegment(id: "d", start: 3, end: 4, chunkIndex: 1, localSpeakerLabel: "S2"),
            SpeakerEvidenceSegment(id: "e", start: 4, end: 5, chunkIndex: 1, localSpeakerLabel: "S3"),
        ]
        #expect(try MossSpeakerRankEstimator.infer(segments: segments) == 2)
    }

    @Test("Fluid under-cluster 可拆開，跨 MOSS chunk label permutation 可對齊")
    func splitsMergedFluidAndAlignsChunks() throws {
        let observations = [
            observation("a0", 0, "S01", chunk: 0, vector: a, fluid: "merged"),
            observation("b0", 3, "S02", chunk: 0, vector: b, fluid: "merged"),
            observation("a1", 6, "S02", chunk: 1, vector: a, fluid: "merged"),
            observation("b1", 9, "S01", chunk: 1, vector: b, fluid: "merged"),
        ]
        let result = try RecordingSpeakerAttribution.solve(
            observations: observations,
            fluidSpeakerCentroids: ["merged": VectorMath.weightedMean([(a, 1), (b, 1)])],
            dimensions: 8)
        let map = Dictionary(uniqueKeysWithValues: result.assignments.map { ($0.segmentId, $0.speakerId) })
        #expect(map["a0"] == map["a1"])
        #expect(map["b0"] == map["b1"])
        #expect(map["a0"] != map["b0"])
        #expect(result.diagnostics.selectedSpeakerCount == 2)
    }

    @Test("Fluid over-cluster 可 many-to-one 合併")
    func mergesSplitFluidClusters() throws {
        let observations = [
            observation("a0", 0, "S01", chunk: 0, vector: a, fluid: "a-left"),
            observation("b0", 3, "S02", chunk: 0, vector: b, fluid: "b"),
            observation("a1", 6, "S01", chunk: 1, vector: a, fluid: "a-right"),
            observation("b1", 9, "S02", chunk: 1, vector: b, fluid: "b"),
        ]
        let result = try RecordingSpeakerAttribution.solve(
            observations: observations,
            fluidSpeakerCentroids: ["a-left": a, "a-right": a, "b": b],
            dimensions: 8)
        let map = Dictionary(uniqueKeysWithValues: result.assignments.map { ($0.segmentId, $0.speakerId) })
        #expect(map["a0"] == map["a1"])
        #expect(map["a0"] != map["b0"])
        #expect(result.diagnostics.selectedSpeakerCount == 2)
    }

    @Test("單一 MOSS chunk label 漂移不會把 global speaker rank 從 2 膨脹成 3")
    func robustRankAcrossIndependentViews() throws {
        let observations = [
            observation("a0", 0, "S01", chunk: 0, vector: a, fluid: "A"),
            observation("b0", 3, "S02", chunk: 0, vector: b, fluid: "B"),
            observation("a1", 6, "S01", chunk: 1, vector: a, fluid: "A"),
            observation("a2", 9, "S03", chunk: 1, vector: a, fluid: "A"),
            observation("b1", 12, "S02", chunk: 1, vector: b, fluid: "B"),
        ]
        let result = try RecordingSpeakerAttribution.solve(
            observations: observations,
            fluidSpeakerCentroids: ["A": a, "B": b],
            dimensions: 8)
        let map = Dictionary(uniqueKeysWithValues: result.assignments.map { ($0.segmentId, $0.speakerId) })
        #expect(map["a1"] == map["a2"])
        #expect(map["a0"] == map["a1"])
        #expect(map["a0"] != map["b0"])
        #expect(result.diagnostics.selectedSpeakerCount == 2)
    }

    @Test("segment acoustic 與 Fluid 共同修正 MOSS tracklet 內污染")
    func repairsContaminatedLocalTracklet() throws {
        let observations = [
            observation("a0", 0, "S01", chunk: 0, vector: a, fluid: "A"),
            observation("a1", 3, "S01", chunk: 0, vector: a, fluid: "A"),
            observation("wrong", 6, "S01", chunk: 0, vector: b, fluid: "B"),
            observation("b0", 9, "S02", chunk: 0, vector: b, fluid: "B"),
        ]
        let result = try RecordingSpeakerAttribution.solve(
            observations: observations,
            fluidSpeakerCentroids: ["A": a, "B": b],
            dimensions: 8)
        let map = Dictionary(uniqueKeysWithValues: result.assignments.map { ($0.segmentId, $0.speakerId) })
        #expect(map["wrong"] == map["b0"])
        #expect(map["wrong"] != map["a0"])
    }

    @Test("單一 acoustic disagreement 不得破壞 tracklet continuity")
    func acousticOutlierDoesNotBreakTrackletContinuity() throws {
        let observations = [
            observation("a0", 0, "S01", chunk: 0, vector: a, fluid: "A"),
            observation("a1", 3, "S01", chunk: 0, vector: a, fluid: "A"),
            observation("b0", 6, "S02", chunk: 0, vector: b, fluid: "B"),
            observation("b1", 9, "S02", chunk: 0, vector: b, fluid: "B"),
            observation("wrong-local-and-fluid", 12, "S01", chunk: 0, vector: b, fluid: "A"),
        ]
        let result = try RecordingSpeakerAttribution.solve(
            observations: observations,
            fluidSpeakerCentroids: ["A": a, "B": b],
            dimensions: 8)
        let map = Dictionary(uniqueKeysWithValues: result.assignments.map { ($0.segmentId, $0.speakerId) })
        #expect(map["wrong-local-and-fluid"] == map["a0"])
        #expect(map["wrong-local-and-fluid"] != map["b0"])
    }

    @Test("高容量 representation 用最長一半 anchors 並以三路多數修正污染")
    func highCapacityRepresentationRefinesContamination() throws {
        let observations = [
            SpeakerRepresentationObservation(
                segmentId: "a-long-1", start: 0, end: 10, embedding: a,
                localSpeakerId: "A", timelineSpeakerId: "A"),
            SpeakerRepresentationObservation(
                segmentId: "a-long-2", start: 10, end: 19, embedding: a,
                localSpeakerId: "A", timelineSpeakerId: "A"),
            SpeakerRepresentationObservation(
                segmentId: "a-short-contaminated", start: 19, end: 20, embedding: b,
                localSpeakerId: "A", timelineSpeakerId: "B"),
            SpeakerRepresentationObservation(
                segmentId: "b-long-1", start: 20, end: 30, embedding: b,
                localSpeakerId: "B", timelineSpeakerId: "B"),
            SpeakerRepresentationObservation(
                segmentId: "b-long-2", start: 30, end: 39, embedding: b,
                localSpeakerId: "B", timelineSpeakerId: "B"),
        ]
        let result = try RecordingSpeakerRepresentationRefinement.solve(
            observations: observations, identityIds: ["A", "B"], dimensions: 8)
        let map = Dictionary(
            uniqueKeysWithValues: result.assignments.map { ($0.segmentId, $0.speakerId) })
        #expect(map["a-long-1"] == "A")
        #expect(map["b-long-1"] == "B")
        #expect(map["a-short-contaminated"] == "B")
        #expect(result.speakerCentroids["A"].map { VectorMath.cosine($0, a) > 0.99 } == true)
        #expect(result.evidence.count == observations.count)
    }

    @Test("每個 identity 都必須有獨立 local anchor")
    func highCapacityRepresentationRejectsMissingAnchor() {
        let observations = [
            SpeakerRepresentationObservation(
                segmentId: "only-a", start: 0, end: 2, embedding: a,
                localSpeakerId: "A", timelineSpeakerId: "A")
        ]
        #expect(throws: MilkTranscribeError.self) {
            try RecordingSpeakerRepresentationRefinement.solve(
                observations: observations, identityIds: ["A", "B"], dimensions: 8)
        }
    }
}

@Suite("PCAProjector")
struct PCAProjectorTests {

    @Test("兩群分離、變異遞減、確定性")
    func separatesClusters() {
        let groupA = (0..<20).map { synthVector(base: 0, jitter: 0.15, seed: $0) }
        let groupB = (0..<20).map { synthVector(base: 1, jitter: 0.15, seed: 100 + $0) }
        let projection = PCAProjector.project(groupA + groupB, components: 3)

        #expect(projection.coordinates.count == 40)
        #expect(projection.coordinates.allSatisfy { $0.count == 3 })

        // PC1 應把兩群分開（各群 PC1 均值符號相反）
        let meanA = projection.coordinates[0..<20].map { $0[0] }.reduce(0, +) / 20
        let meanB = projection.coordinates[20..<40].map { $0[0] }.reduce(0, +) / 20
        #expect(meanA * meanB < 0)
        #expect(abs(meanA - meanB) > 0.5)

        // 變異解釋比例遞減、皆在 [0,1]
        let ve = projection.varianceExplained
        #expect(ve.count == 3)
        #expect(ve[0] >= ve[1] && ve[1] >= ve[2])
        #expect(ve.allSatisfy { $0 >= 0 && $0 <= 1 })
        #expect(ve[0] > 0.3)

        // 同輸入必得同輸出
        let again = PCAProjector.project(groupA + groupB, components: 3)
        #expect(again.coordinates == projection.coordinates)
    }

    @Test("退化輸入不炸：空集合與單點")
    func degenerateInputs() {
        let empty = PCAProjector.project([], components: 3)
        #expect(empty.coordinates.isEmpty)

        let single = PCAProjector.project([synthVector(base: 0, jitter: 0, seed: 1)])
        #expect(single.coordinates.count == 1)
        // 單點置中後為零向量 → 座標全 0
        #expect(single.coordinates[0].allSatisfy { abs($0) < 1e-9 })
    }
}

@Suite("PersonColorPalette")
struct PersonColorPaletteTests {

    @Test("前 10 位不撞色，第 11 位回到用量最少的首色")
    func distinctColors() {
        var existing: [String?] = [nil]  // 沒配色的不影響計數
        for _ in 0..<10 {
            let next = PersonColorPalette.next(existing: existing)
            #expect(!existing.contains(next))
            existing.append(next)
        }
        #expect(Set(existing.compactMap { $0 }).count == 10)
        #expect(PersonColorPalette.next(existing: existing) == PersonColorPalette.hexes[0])
    }
}

@Suite("PersonMatcher")
struct PersonMatcherTests {
    private let modelId = "pyannote/wespeaker@abc123"

    private let alice = PersonMatcher.Candidate(
        personId: "alice",
        centroid: synthVector(base: 0, jitter: 0, seed: 0),
        modelId: "pyannote/wespeaker@abc123")
    private let bob = PersonMatcher.Candidate(
        personId: "bob",
        centroid: synthVector(base: 1, jitter: 0, seed: 0),
        modelId: "pyannote/wespeaker@abc123")

    @Test("高分＋margin → auto")
    func autoMatch() {
        let probe = synthVector(base: 0, jitter: 0.1, seed: 7)
        let result = PersonMatcher.match(
            centroid: probe, modelId: modelId, candidates: [alice, bob])
        guard case .auto(let personId, let score) = result else {
            Issue.record("預期 auto，得到 \(result)")
            return
        }
        #expect(personId == "alice")
        #expect(score > 0.9)
    }

    @Test("中等分數 → suggested；低分 → none")
    func suggestedAndNone() {
        // 介於 suggest(0.50) 與 auto(0.62) 之間：cos(alice)≈0.596、cos(bob)≈0.298
        let between = VectorMath.normalize([0.6, 0.3, 0.75, 0, 0, 0, 0, 0])
        let result = PersonMatcher.match(
            centroid: between, modelId: modelId, candidates: [alice, bob])
        guard case .suggested(let personId, _) = result else {
            Issue.record("預期 suggested，得到 \(result)")
            return
        }
        #expect(personId == "alice")

        let far = synthVector(base: 4, jitter: 0, seed: 0)
        #expect(
            PersonMatcher.match(
                centroid: far, modelId: modelId, candidates: [alice, bob]) == .none)
    }

    @Test("margin 不足 → 降為 suggested")
    func marginGate() {
        let aliceTwin = PersonMatcher.Candidate(
            personId: "alice2",
            centroid: synthVector(base: 0, jitter: 0.05, seed: 3),
            modelId: modelId)
        let probe = synthVector(base: 0, jitter: 0.05, seed: 9)
        let result = PersonMatcher.match(
            centroid: probe, modelId: modelId, candidates: [alice, aliceTwin])
        if case .auto = result {
            Issue.record("兩個幾乎相同的候選不該 auto")
        }
    }

    @Test("不同模型空間不可比")
    func rejectsDifferentModelSpace() {
        let probe = synthVector(base: 0, jitter: 0, seed: 0)
        #expect(
            PersonMatcher.match(
                centroid: probe,
                modelId: "pyannote/wespeaker@def456",
                candidates: [alice]) == .none)
    }
}

@Suite("EmbeddingWindowBuilder")
struct EmbeddingWindowBuilderTests {

    private func segment(
        _ idx: Int, _ start: Double, _ end: Double, _ label: String?, chunk: Int = 0
    ) -> SegmentRecord {
        SegmentRecord(
            id: "seg\(idx)", transcriptId: "t", idx: idx,
            startTime: start, endTime: end, textRaw: "x",
            chunkIndex: chunk, localSpeakerLabel: label)
    }

    private func speakerMap(_ segments: [SegmentRecord]) -> [String: String] {
        Dictionary(
            uniqueKeysWithValues: segments.compactMap { segment in
                segment.localSpeakerLabel.map { (segment.id, $0) }
            })
    }

    @Test("連續同語者合併到 ≥3 秒")
    func mergesConsecutive() {
        let segments = [
            segment(0, 0.0, 1.5, "S01"),
            segment(1, 1.5, 3.5, "S01"),  // 累積 3.5s → 關窗
            segment(2, 3.5, 5.0, "S01"),  // 新窗（run 尾端 1.5s，≥1s 保留）
            segment(3, 5.0, 9.0, "S02"),
        ]
        let windows = EmbeddingWindowBuilder.build(
            segments: segments, speakerBySegmentId: speakerMap(segments))
        #expect(windows.count == 3)
        #expect(windows[0].segmentIds == ["seg0", "seg1"])
        #expect(abs(windows[0].seconds - 3.5) < 1e-9)
        #expect(windows[1].segmentIds == ["seg2"])
        #expect(windows[2].label == "S02")
        #expect(windows[2].anchorSegmentId == "seg3")
    }

    @Test("超長單段截到 10 秒、過短片段丟棄")
    func capsAndDrops() {
        let segments = [
            segment(0, 0, 25, "S01"),  // 單段 25s → 截 10s
            segment(1, 25, 25.4, "S02"),  // 0.4s → 丟
        ]
        let windows = EmbeddingWindowBuilder.build(
            segments: segments, speakerBySegmentId: speakerMap(segments))
        #expect(windows.count == 1)
        #expect(abs(windows[0].seconds - 10.0) < 1e-9)
    }
}

// MARK: - 端到端（mock 後端）

/// 兩位語者的 mock：S01 講 0–4s與8–12s、S02 講 4–8s與12–16s。
private struct TwoSpeakerMockBackend: TranscriptionBackend {
    let location: ComputeLocation = .local

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: true,
            modelId: "milk-transcribe-tests/transcriber@abc123",
            needsDownload: false)
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let globalSegments = [
                MossSegment(start: 0, end: 4, speakerLabel: "S01", text: "甲的第一段"),
                MossSegment(start: 4, end: 8, speakerLabel: "S02", text: "乙的第一段"),
                MossSegment(start: 8, end: 12, speakerLabel: "S01", text: "甲的第二段"),
                MossSegment(start: 12, end: 16, speakerLabel: "S02", text: "乙的第二段"),
            ]
            let segments = globalSegments.compactMap { segment -> MossSegment? in
                guard segment.start >= chunk.startSeconds,
                    segment.end <= chunk.endSeconds
                else { return nil }
                var local = segment
                local.start -= chunk.startSeconds
                local.end -= chunk.startSeconds
                return local
            }
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments,
                        fullText: "",
                        modelId: "milk-transcribe-tests/transcriber@abc123")))
            continuation.finish()
        }
    }
}

/// 模擬長音訊切塊：兩塊、且 chunk1 的標籤與 chunk0 對調
/// （chunk0 的 S01=大聲者；chunk1 的 S01=小聲者）——照塊內編號直連就會把兩人混在一起。
private struct SwappedChunkMockBackend: TranscriptionBackend {
    let location: ComputeLocation = .local

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: true,
            modelId: "milk-transcribe-tests/transcriber@abc123",
            needsDownload: false)
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let segments: [MossSegment]
            switch chunk.index {
            case 0:
                segments = [
                    MossSegment(
                        start: 0, end: 4,
                        speakerLabel: "S01", text: "甲之一"),
                    MossSegment(
                        start: 4, end: 8,
                        speakerLabel: "S02", text: "乙之一"),
                ]
            case 1:
                segments = [
                    MossSegment(
                        start: 0, end: 4,
                        speakerLabel: "S02", text: "甲之二"),
                    MossSegment(
                        start: 4, end: 8,
                        speakerLabel: "S01", text: "乙之二"),
                ]
            default:
                continuation.finish(throwing: MilkTranscribeError.engineReturnedNoResult)
                return
            }
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments,
                        fullText: "",
                        modelId: "milk-transcribe-tests/transcriber@abc123")))
            continuation.finish()
        }
    }
}

/// 此測試要固定驗證兩個 planner-visible chunk；不讓能量搜尋把測試資料形狀混進來。
private struct TwoEqualChunkPlanner: ChunkPlanning {
    func plan(
        audioURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions
    ) async throws -> ChunkPlan {
        let midpoint = durationSeconds / 2
        return try ChunkPlan(chunks: [
            .init(index: 0, startSeconds: 0, endSeconds: midpoint),
            .init(index: 1, startSeconds: midpoint, endSeconds: durationSeconds),
        ]).validated(durationSeconds: durationSeconds)
    }
}

/// 完整 mock speaker engine：timeline 可修正 MOSS labels，embedding 仍與音訊內容綁定。
private struct TwoSpeakerMockAnalysisEngine: SpeakerAttributionEngine {
    let dimensions = 8
    let modelId = "milk-transcribe-tests/two-speaker@0000000000000000000000000000000000000001"

    func attribute(
        audioURL: URL,
        segments: [SpeakerEvidenceSegment],
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> SpeakerAttributionResult {
        progress(1, 1)
        return SpeakerAttributionResult(
            assignments: segments.map {
                SpeakerAttribution(
                    segmentId: $0.id,
                    speakerId: ($0.start < 4 || ($0.start >= 8 && $0.start < 12)) ? "A" : "B",
                    confidence: 1)
            },
            speakerCentroids: [
                "A": synthVector(base: 0, jitter: 0, seed: 0),
                "B": synthVector(base: 1, jitter: 0, seed: 0),
            ],
            diagnostics: SpeakerAttributionDiagnostics(
                localTrackletCount: 4,
                mossSpeakerCountByChunk: [0: 2, 1: 2],
                fluidEvidenceSpeakerCount: 2,
                selectedSpeakerCount: 2,
                acousticObservationCount: segments.count))
    }

    func embeddings(for windows: [[Float]]) async throws -> [[Float]] {
        windows.map { samples in
            let meanAmplitude =
                samples.map { abs($0) }.reduce(0, +)
                / Float(max(samples.count, 1))
            let loud = meanAmplitude > 0.3
            return synthVector(
                base: loud ? 0 : 1,
                jitter: 0.05,
                seed: samples.count)
        }
    }
}

private actor CountingSpeakerAnalysisEngine: SpeakerAttributionEngine {
    nonisolated let dimensions = 8
    nonisolated let modelId =
        "milk-transcribe-tests/counting-speaker@0000000000000000000000000000000000000002"
    private var embeddingBatchCalls = 0
    private var embeddedWindowCount = 0

    func attribute(
        audioURL: URL,
        segments: [SpeakerEvidenceSegment],
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> SpeakerAttributionResult {
        try await TwoSpeakerMockAnalysisEngine().attribute(
            audioURL: audioURL, segments: segments, progress: progress)
    }

    func embeddings(for windows: [[Float]]) async throws -> [[Float]] {
        embeddingBatchCalls += 1
        embeddedWindowCount += windows.count
        return try await TwoSpeakerMockAnalysisEngine().embeddings(for: windows)
    }

    func embeddingBatchCallCount() -> Int { embeddingBatchCalls }
    func embeddedWindows() -> Int { embeddedWindowCount }
}

/// 產生 16 秒 wav：S01 區間大振幅、S02 區間小振幅。
private func makeTwoSpeakerWav(at url: URL) throws {
    let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    let file = try AVAudioFile(
        forWriting: url, settings: format.settings,
        commonFormat: .pcmFormatFloat32, interleaved: false)
    let totalFrames = 16 * 16000
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(totalFrames))!
    buffer.frameLength = AVAudioFrameCount(totalFrames)
    for i in 0..<totalFrames {
        let second = Double(i) / 16000.0
        let inS01 = (second < 4) || (second >= 8 && second < 12)
        let amplitude: Float = inS01 ? 0.8 : 0.1
        buffer.floatChannelData![0][i] =
            sin(2 * .pi * 220 * Double(i) / 16000.0) > 0 ? amplitude : -amplitude
    }
    try file.write(from: buffer)
}

@Suite("人物識別 pipeline 整合", .serialized, .timeLimit(.minutes(1)))
struct IdentifyPipelineTests {

    private func makeEnvironment(
        backend: any TranscriptionBackend = TwoSpeakerMockBackend(),
        chunkPlanner: any ChunkPlanning = EnergyAwareChunkPlanner(),
        speakerEngine: (any SpeakerAttributionEngine)? = nil
    ) throws -> (services: MilkTranscribeServices, temp: URL) {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-id-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: backend,
            chunkPlanner: chunkPlanner,
            speakerEngine: speakerEngine ?? TwoSpeakerMockAnalysisEngine(),
            dataDirectory: temp)
        return (services, temp)
    }

    private func transcribeAndWait(
        _ services: MilkTranscribeServices, _ source: URL
    ) async throws -> (recordingId: String, transcriptId: String) {
        let stream = await services.events.subscribe()
        let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, chain: [])
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed(_, _, let tid) = event { return (recordingId, tid) }
            if case .failed(_, let message) = event {
                throw MilkTranscribeError.audioDecodeFailed(message)
            }
        }
        throw MilkTranscribeError.engineReturnedNoResult
    }

    /// 等到指定 job 進入終態；失敗會當場記成 issue 而不是靜默通過。
    private func waitForJob(
        _ services: MilkTranscribeServices, _ jobId: String
    ) async throws {
        let finished = try await services.orchestrator.waitUntilFinished(jobId: jobId)
        if finished.state == .failed {
            Issue.record(Comment(rawValue: finished.error ?? "job failed"))
        }
    }

    @Test("錄音A確認人物 → 錄音B自動辨識為同一人")
    func crossRecordingIdentification() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)

        // 錄音 A：轉錄＋identify，應有 2 個 cluster、皆未指派
        let (recordingA, _) = try await transcribeAndWait(services, wav)
        var clustersA = try await services.speakers.clusters(recordingId: recordingA)
        #expect(clustersA.count == 2)
        #expect(clustersA.allSatisfy { $0.personId == nil })

        // segments 已掛 cluster
        let recording = try await services.recordings.fetch(id: recordingA)
        let segmentsA = try await services.transcripts.segments(
            transcriptId: recording!.activeTranscriptId!)
        #expect(segmentsA.allSatisfy { $0.clusterId != nil })

        // 人工確認：最長的 cluster 指派為新人物「王小明」
        let target = clustersA[0]
        let personId = try await services.identity.assign(
            clusterId: target.id, personId: nil, newPersonName: "王小明")

        // voiceprints 已回寫、centroid 已算
        let person = try await services.persons.fetch(id: personId)
        #expect(person?.name == "王小明")
        #expect((person?.voiceprintCount ?? 0) > 0)
        #expect(person?.centroid != nil)
        clustersA = try await services.speakers.clusters(recordingId: recordingA)
        #expect(clustersA.first { $0.id == target.id }?.assignmentMethod == .manual)

        // 錄音 B：同一音檔重新轉錄 → 對應語者應自動辨識為王小明
        let (recordingB, _) = try await transcribeAndWait(services, wav)
        let clustersB = try await services.speakers.clusters(recordingId: recordingB)
        #expect(clustersB.count == 2)
        let matched = clustersB.filter { $0.personId == personId }
        #expect(matched.count == 1)
        #expect(matched.first?.assignmentMethod == .auto)
        #expect((matched.first?.assignmentConfidence ?? 0) > 0.9)

        // 另一個 cluster 沒有被誤指派
        #expect(clustersB.filter { $0.personId == nil }.count == 1)
    }

    @Test("完整 diarizer 修正跨塊 label 對調並直接產生兩位 recording-level speakers")
    func chunkedFileUsesRecordingLevelSpeakers() async throws {
        let (services, temp) = try makeEnvironment(
            backend: SwappedChunkMockBackend(),
            chunkPlanner: TwoEqualChunkPlanner())
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("long-meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, transcriptId) = try await transcribeAndWait(services, wav)

        // MOSS 有 2 塊 × 2 個 local labels，但完整 timeline 應直接得到兩位真人。
        var clusters = try await services.speakers.clusters(recordingId: recordingId)
        #expect(clusters.count == 2)
        #expect(Set(clusters.map(\.displayLabel)) == ["S01", "S02"])
        #expect(clusters.allSatisfy { $0.personId == nil })

        let segments = try await services.transcripts.segments(transcriptId: transcriptId)
        func clusterId(_ chunk: Int, _ label: String) -> String? {
            segments.first { $0.chunkIndex == chunk && $0.localSpeakerLabel == label }?
                .clusterId
        }

        #expect(clusterId(0, "S01") == clusterId(1, "S02"))
        #expect(clusterId(0, "S02") == clusterId(1, "S01"))
        #expect(clusterId(0, "S01") != clusterId(0, "S02"))

        // 指派大聲者為老王；跨塊已是同一 recording-level cluster。
        let loudA = try #require(clusterId(0, "S01"))
        let personId = try await services.identity.assign(
            clusterId: loudA, personId: nil, newPersonName: "老王")

        clusters = try await services.speakers.clusters(recordingId: recordingId)
        #expect(clusters.first { $0.id == loudA }?.assignmentMethod == .manual)
        #expect(clusters.first { $0.id == loudA }?.personId == personId)
        let quietId = try #require(clusterId(0, "S02"))
        #expect(clusters.first { $0.id == quietId }?.personId == nil)

        // 重跑辨識：人工指派保留、兩位不分裂。
        let stream = await services.events.subscribe()
        let jobId = try await services.orchestrator.enqueueIdentify(recordingId: recordingId)
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break
            }
        }
        let after = try await services.speakers.clusters(recordingId: recordingId)
        let segmentsAfter = try await services.transcripts.segments(transcriptId: transcriptId)
        func personOf(_ chunk: Int, _ label: String) -> String? {
            let id = segmentsAfter.first {
                $0.chunkIndex == chunk && $0.localSpeakerLabel == label
            }?.clusterId
            return id.flatMap { cid in after.first { $0.id == cid }?.personId }
        }
        #expect(personOf(0, "S01") == personId)
        #expect(personOf(1, "S02") == personId)
        #expect(personOf(0, "S02") == nil)
        #expect(personOf(1, "S01") == nil)
        #expect(after.count == 2)
    }

    @Test("重新轉錄：下游全部重置，人物與聲紋保留並自動再比對")
    func retranscribeResetsDownstream() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, oldTranscriptId) = try await transcribeAndWait(services, wav)

        // 人工指派＋人工編修——重新轉錄後都應被重置
        let oldClusters = try await services.speakers.clusters(recordingId: recordingId)
        let personId = try await services.identity.assign(
            clusterId: oldClusters[0].id, personId: nil, newPersonName: "老李")
        let personBefore = try await services.persons.fetch(id: personId)
        let oldSegments = try await services.transcripts.segments(
            transcriptId: oldTranscriptId)
        try await services.setSegmentText(
            segmentId: oldSegments[0].id, text: "人工改過")

        let stream = await services.events.subscribe()
        let jobId = try await services.orchestrator.enqueueRetranscribe(
            recordingId: recordingId)
        var newTranscriptId: String?
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed(_, _, let tid) = event {
                newTranscriptId = tid
                break
            }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break
            }
        }
        let freshTranscriptId = try #require(newTranscriptId)
        #expect(freshTranscriptId != oldTranscriptId)

        // 舊 transcript（連同 segments、embeddings、人工編修）已清除，僅剩新的一份
        let allTranscripts = try await services.transcripts.transcripts(
            recordingId: recordingId)
        #expect(allTranscripts.map(\.id) == [freshTranscriptId])
        #expect(allTranscripts.first?.chunking == .file)
        #expect(try await services.transcripts.segments(transcriptId: oldTranscriptId).isEmpty)
        let recording = try await services.recordings.fetch(id: recordingId)
        #expect(recording?.activeTranscriptId == freshTranscriptId)

        // cluster 全部重建：舊 id 不存在、無人工指派殘留
        let newClusters = try await services.speakers.clusters(recordingId: recordingId)
        #expect(newClusters.count == 2)
        #expect(Set(newClusters.map(\.id)).isDisjoint(with: oldClusters.map(\.id)))
        #expect(!newClusters.contains { $0.assignmentMethod == .manual })

        // 人物與聲紋保留 → 同一把聲音自動再比對回老李
        let personAfter = try await services.persons.fetch(id: personId)
        #expect(personAfter?.voiceprintCount == personBefore?.voiceprintCount)
        let rematched = newClusters.filter { $0.personId == personId }
        #expect(rematched.count == 1)
        #expect(rematched.first?.assignmentMethod == .auto)

        // 新 segments 掛上新 cluster、人工編修已不存在
        let newSegments = try await services.transcripts.segments(
            transcriptId: freshTranscriptId)
        #expect(!newSegments.isEmpty)
        #expect(
            newSegments.allSatisfy {
                $0.clusterId != nil && !$0.textCurrentIsEdited
            })
    }

    @Test("場景候選：空場景 fallback 全部人物；有成員後限縮；衍生成員自動入列")
    func sceneCandidates() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)

        // 建立已知人物（無場景錄音 A 確認）
        let (recordingA, _) = try await transcribeAndWait(services, wav)
        let clustersA = try await services.speakers.clusters(recordingId: recordingA)
        let personId = try await services.identity.assign(
            clusterId: clustersA[0].id, personId: nil, newPersonName: "小華")

        // 案例 1：空場景（無衍生、無預加）→ fallback 全部人物 → 小華被認出
        let scene = CollectionRecord(name: "每週會議")
        try await services.collections.insert(scene)
        let stream = await services.events.subscribe()
        let (jobId, recordingB) = try await services.orchestrator.enqueueTranscription(
            fileURL: wav, collectionId: scene.id, chain: [])
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break loop }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop
            }
        }
        let clustersB = try await services.speakers.clusters(recordingId: recordingB)
        #expect(clustersB.count == 2)
        #expect(
            clustersB.contains { $0.personId == personId },
            "空場景第一段錄音應以全部人物辨識（bootstrap）")

        // 案例 2：小華已因案例 1 成為衍生成員——不需 collection_members 就是候選
        let derived = try await services.persons.appearing(inCollection: scene.id)
        #expect(derived.contains { $0.id == personId }, "被確認過的人自動成為場景衍生成員")

        // 案例 3：場景有成員後限縮——只預加「別人」的新場景不會認出小華
        let stranger = PersonRecord(name: "路人甲")
        try await services.persons.insert(stranger)
        let otherScene = CollectionRecord(name: "別的團隊")
        try await services.collections.insert(otherScene)
        try await services.collections.setMembers(
            collectionId: otherScene.id, personIds: [stranger.id])
        let stream2 = await services.events.subscribe()
        let (jobId2, recordingC) = try await services.orchestrator.enqueueTranscription(
            fileURL: wav, collectionId: otherScene.id, chain: [])
        loop2: for await event in stream2 {
            guard event.jobId == jobId2 else { continue }
            if case .completed = event { break loop2 }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop2
            }
        }
        let clustersC = try await services.speakers.clusters(recordingId: recordingC)
        #expect(
            clustersC.allSatisfy { $0.personId == nil },
            "場景已有成員（預加路人甲）→ 不再 fallback，小華不在候選內不應被指派")
    }

    @Test("enqueueIdentify 重跑：重新抽取 voiceprints、人工指派保留")
    func rerunPreservesManual() async throws {
        let countingEngine = CountingSpeakerAnalysisEngine()
        let (services, temp) = try makeEnvironment(speakerEngine: countingEngine)
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)
        let batchesBeforeRerun = await countingEngine.embeddingBatchCallCount()
        let windowsBeforeRerun = await countingEngine.embeddedWindows()
        #expect(batchesBeforeRerun == 1)
        #expect(windowsBeforeRerun > 0)

        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        let personId = try await services.identity.assign(
            clusterId: clusters[0].id, personId: nil, newPersonName: "阿花")

        // 重跑 identify
        let stream = await services.events.subscribe()
        let jobId = try await services.orchestrator.enqueueIdentify(recordingId: recordingId)
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break
            }
        }

        let after = try await services.speakers.clusters(recordingId: recordingId)
        #expect(
            await countingEngine.embeddingBatchCallCount()
                == batchesBeforeRerun * 2)
        #expect(await countingEngine.embeddedWindows() == windowsBeforeRerun * 2)
        // 人工指派的 cluster 還在
        #expect(after.contains { $0.id == clusters[0].id && $0.assignmentMethod == .manual })
        // 不分裂：重跑不得為同一聲音另開新 cluster（總數不變）
        #expect(after.count == clusters.count)
        // 併回：人工 cluster 仍擁有自己的 segments（不是空殼），且所有 segment 都有歸屬
        let recording = try await services.recordings.fetch(id: recordingId)
        let segs = try await services.transcripts.segments(
            transcriptId: recording!.activeTranscriptId!)
        #expect(segs.contains { $0.clusterId == clusters[0].id })
        #expect(segs.allSatisfy { $0.clusterId != nil })
        _ = personId
    }

    @Test("legacy 人工身分重跑後原子升級到目前 speaker model")
    func rerunRefreshesLegacyManualIdentity() async throws {
        let engine = TwoSpeakerMockAnalysisEngine()
        let (services, temp) = try makeEnvironment(speakerEngine: engine)
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("legacy-meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)
        let beforeClusters = try await services.speakers.clusters(
            recordingId: recordingId)
        let manualCluster = try #require(beforeClusters.first)
        let personId = try await services.identity.assign(
            clusterId: manualCluster.id,
            personId: nil,
            newPersonName: "既有人物")

        // Reproduce the exact post-v6 state of records that predate provenance.
        // The retained manual cluster/person/segment relationships remain authoritative,
        // while every vector is deliberately unusable for current-model comparison.
        try await services.database.writer.write { database in
            try database.execute(
                sql: """
                    UPDATE persons
                    SET centroidModelId = 'legacy'
                    WHERE id = ?
                    """,
                arguments: [personId])
            try database.execute(
                sql: """
                    UPDATE voiceprints
                    SET modelId = 'legacy'
                    WHERE personId = ?
                    """,
                arguments: [personId])
            try database.execute(
                sql: """
                    UPDATE speaker_clusters
                    SET centroidModelId = 'legacy'
                    WHERE id = ?
                    """,
                arguments: [manualCluster.id])
            try database.execute(
                sql: """
                    UPDATE segment_embeddings
                    SET modelId = 'legacy'
                    WHERE segmentId IN (
                      SELECT s.id
                      FROM segments s
                      JOIN transcripts t ON t.id = s.transcriptId
                      WHERE t.recordingId = ?
                    )
                    """,
                arguments: [recordingId])
        }
        #expect(try await services.identity.matchCandidates(collectionId: nil).isEmpty)

        let stream = await services.events.subscribe()
        let jobId = try await services.orchestrator.enqueueIdentify(
            recordingId: recordingId)
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break
            }
        }

        let refreshedPerson = try #require(
            try await services.persons.fetch(id: personId))
        let refreshedVoiceprints = try await services.persons.voiceprints(
            personId: personId)
        let refreshedClusters = try await services.speakers.clusters(
            recordingId: recordingId)
        let refreshedManualCluster = try #require(
            refreshedClusters.first { $0.id == manualCluster.id })

        #expect(refreshedPerson.centroidModelId == engine.modelId)
        #expect(refreshedPerson.centroid != nil)
        #expect(refreshedPerson.voiceprintCount == refreshedVoiceprints.count)
        #expect(!refreshedVoiceprints.isEmpty)
        #expect(refreshedVoiceprints.allSatisfy { $0.modelId == engine.modelId })
        #expect(
            refreshedVoiceprints.allSatisfy {
                $0.sourceRecordingId == recordingId
                    && $0.sourceSegmentId != nil
            })
        #expect(refreshedManualCluster.assignmentMethod == .manual)
        #expect(refreshedManualCluster.personId == personId)
        #expect(refreshedManualCluster.centroidModelId == engine.modelId)
        #expect(refreshedClusters.count == beforeClusters.count)
        #expect(
            try await services.identity.matchCandidates(collectionId: nil)
                .contains {
                    $0.personId == personId && $0.modelId == engine.modelId
                })
    }

    @Test("enqueueIdentify 重跑：單段人工搬移不被自動 diarization 覆寫或分裂")
    func rerunPreservesManualSegmentMove() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, transcriptId) = try await transcribeAndWait(services, wav)

        let before = try await services.transcripts.segments(transcriptId: transcriptId)
        let moved = try #require(before.first)
        let targetClusterId = try #require(before.first { $0.id != moved.id }?.clusterId)
        #expect(moved.clusterId != targetClusterId)
        try await services.speakers.assignSegment(
            segmentId: moved.id,
            clusterId: targetClusterId)

        let stream = await services.events.subscribe()
        let jobId = try await services.orchestrator.enqueueIdentify(recordingId: recordingId)
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break
            }
        }

        let after = try await services.transcripts.segments(transcriptId: transcriptId)
        #expect(after.first { $0.id == moved.id }?.clusterId == targetClusterId)
        #expect(after.first { $0.id == moved.id }?.clusterAssignedBy == .manual)
        #expect(try await services.speakers.clusters(recordingId: recordingId).count == 2)
    }

    @Test("enqueueIdentify 重跑：人工改名不被自動標籤覆寫")
    func rerunPreservesRename() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)

        let cluster = try #require(
            try await services.speakers.clusters(recordingId: recordingId).first)
        let autoLabel = cluster.displayLabel
        try await services.renameSpeaker(clusterId: cluster.id, label: "主持人")

        let stream = await services.events.subscribe()
        let jobId = try await services.orchestrator.enqueueIdentify(recordingId: recordingId)
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break
            }
        }

        let after = try #require(try await services.speakers.fetchCluster(id: cluster.id))
        #expect(after.displayLabelOverride == "主持人")
        #expect(after.effectiveLabel == "主持人", "顯示名稱必須用人工改的名字")
        // 自動標籤本身仍可被更新（只是不再是顯示來源）
        #expect(after.displayLabel.hasPrefix("S") || after.displayLabel == autoLabel)

        // 還原
        try await services.renameSpeaker(clusterId: cluster.id, label: nil)
        let reverted = try #require(try await services.speakers.fetchCluster(id: cluster.id))
        #expect(reverted.displayLabelOverride == nil)
        #expect(reverted.effectiveLabel == reverted.displayLabel)
    }

    @Test("語者提案：接受寫入並鎖成人工、駁回保留原指派也鎖住")
    func suggestionFlow() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, transcriptId) = try await transcribeAndWait(services, wav)

        let segments = try await services.transcripts.segments(transcriptId: transcriptId)
        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        #expect(clusters.count >= 2)
        let a = try #require(segments.first)
        let other = try #require(clusters.first { $0.id != a.clusterId })

        try await services.speakers.replaceSuggestions(
            transcriptId: transcriptId,
            suggestions: [(segmentId: a.id, clusterId: other.id, confidence: 0.42)])
        let proposed = try #require(try await services.transcripts.fetchSegment(id: a.id))
        #expect(proposed.suggestedClusterId == other.id)
        #expect(proposed.hasOpenSuggestion)
        #expect(proposed.clusterId == a.clusterId, "提案不得改動現行指派")

        // 接受 → 寫入並鎖成人工
        try await services.resolveSegmentSuggestion(segmentId: a.id, accept: true)
        let accepted = try #require(try await services.transcripts.fetchSegment(id: a.id))
        #expect(accepted.clusterId == other.id)
        #expect(accepted.clusterAssignedBy == .manual)
        #expect(accepted.suggestedClusterId == nil)

        // 駁回另一段 → 指派不動但同樣鎖成人工
        let b = try #require(segments.dropFirst().first)
        let bCluster = b.clusterId
        try await services.speakers.replaceSuggestions(
            transcriptId: transcriptId,
            suggestions: [(segmentId: b.id, clusterId: other.id, confidence: 0.2)])
        try await services.resolveSegmentSuggestion(segmentId: b.id, accept: false)
        let rejected = try #require(try await services.transcripts.fetchSegment(id: b.id))
        #expect(rejected.clusterId == bCluster, "駁回不得改動指派")
        #expect(rejected.clusterAssignedBy == .manual)
        #expect(rejected.suggestedClusterId == nil)
    }

    @Test("人工新增語者並把句子搬進去")
    func addSpeakerAndMove() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, transcriptId) = try await transcribeAndWait(services, wav)

        let created = try await services.addSpeaker(recordingId: recordingId, label: "旁聽者")
        #expect(created.effectiveLabel == "旁聽者")
        #expect(created.assignmentMethod == .manual)

        let segment = try #require(
            try await services.transcripts.segments(transcriptId: transcriptId).first)
        try await services.setSegmentSpeaker(segmentId: segment.id, clusterId: created.id)
        let moved = try #require(try await services.transcripts.fetchSegment(id: segment.id))
        #expect(moved.clusterId == created.id)
        #expect(moved.clusterAssignedBy == .manual)

        // 解除指派
        try await services.setSegmentSpeaker(segmentId: segment.id, clusterId: nil)
        let cleared = try #require(try await services.transcripts.fetchSegment(id: segment.id))
        #expect(cleared.clusterId == nil)
    }

    @Test("時間邊界可人工修正；結束早於開始要擋掉")
    func segmentTiming() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (_, transcriptId) = try await transcribeAndWait(services, wav)
        let segment = try #require(
            try await services.transcripts.segments(transcriptId: transcriptId).first)

        try await services.setSegmentTiming(
            segmentId: segment.id, startTime: 1.25, endTime: 3.5)
        let updated = try #require(try await services.transcripts.fetchSegment(id: segment.id))
        #expect(updated.startTime == 1.25)
        #expect(updated.endTime == 3.5)

        await #expect(throws: MilkTranscribeDataError.self) {
            try await services.setSegmentTiming(
                segmentId: segment.id, startTime: 5.0, endTime: 2.0)
        }
    }

    @Test("聲紋空間：視窗／入選聲紋／centroid 分類正確")
    func embeddingSpace() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)

        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        let personId = try await services.identity.assign(
            clusterId: clusters[0].id, personId: nil, newPersonName: "阿明")
        let person = try await services.persons.fetch(id: personId)

        // 新人物自動分配持久配色
        #expect(person?.colorHex != nil)

        let result = try await services.identity.embeddingSpace(personIds: [personId])
        #expect(result.series.count == 1)
        let series = try #require(result.series.first)
        #expect(series.name == "阿明")
        #expect(series.colorHex == person?.colorHex)

        // 入選聲紋數 == person.voiceprintCount；centroid 恰一個；其餘為視窗
        let byKind = Dictionary(grouping: series.points, by: \.kind)
        #expect(byKind[.voiceprint]?.count == person?.voiceprintCount)
        #expect(byKind[.centroid]?.count == 1)
        // 該 cluster 的視窗全數入圍（voiceprint 是視窗的子集標記，兩者相加＝全部視窗＋centroid）
        let windowTotal =
            (byKind[.window]?.count ?? 0) + (byKind[.voiceprint]?.count ?? 0)
        let rows = try await services.speakers.embeddingRows(personIds: [personId])
        #expect(windowTotal == rows.count)
        // 座標皆有限值
        #expect(
            series.points.allSatisfy {
                $0.x.isFinite && $0.y.isFinite && $0.z.isFinite
            })

        // personIds 空 → 全部人物（此處只有一位，結果等價）
        let all = try await services.identity.embeddingSpace(personIds: [])
        #expect(all.series.count == 1)
    }

    @Test("legacy centroid 不阻止啟動時補人物配色")
    func legacyCentroidAllowsColorBackfill() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let person = PersonRecord(name: "舊人物")
        try await services.persons.insert(person)
        let centroid = EmbeddingCodec.encode([Float](repeating: 0.25, count: 8))
        try await services.database.writer.write { database in
            try database.execute(
                sql: """
                    UPDATE persons
                    SET centroid = ?, dims = 8, centroidModelId = 'legacy'
                    WHERE id = ?
                    """,
                arguments: [centroid, person.id])
        }

        try await services.ensurePersonColors()

        let updated = try #require(
            try await services.persons.fetch(id: person.id))
        #expect(updated.colorHex != nil)
        #expect(updated.centroid == centroid)
        #expect(updated.dims == 8)
        #expect(updated.centroidModelId == ModelIdentifier.legacy)

        var edited = updated
        edited.name = "  舊人物（已編輯）  "
        edited.note = "  備註  "
        edited.aliases = ["  老朋友  ", ""]
        let saved = try await services.updatePersonProfile(edited)
        #expect(saved.name == "舊人物（已編輯）")
        #expect(saved.note == "備註")
        #expect(saved.aliases == ["老朋友"])
        #expect(saved.centroid == centroid)
        #expect(saved.centroidModelId == ModelIdentifier.legacy)
    }

    // MARK: - 語者層的 manualOverride

    @Test("enqueueIdentify 預設是 preserve——policy 由 payload 帶著走，重試才重建得出來")
    func identifyDefaultsToPreserve() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)

        let defaultJobId = try await services.runIdentification(recordingId: recordingId)
        let defaultPayload = try JSONDecoder().decode(
            IdentifyJobPayload.self,
            from: Data(
                try #require(
                    try await services.jobs.fetch(id: defaultJobId)?.payload
                ).utf8))
        #expect(defaultPayload.manualOverride == .preserve)
        try await waitForJob(services, defaultJobId)

        let overwriteJobId = try await services.runIdentification(
            recordingId: recordingId, manualOverride: .overwrite)
        let overwritePayload = try JSONDecoder().decode(
            IdentifyJobPayload.self,
            from: Data(
                try #require(
                    try await services.jobs.fetch(id: overwriteJobId)?.payload
                ).utf8))
        #expect(overwritePayload.manualOverride == .overwrite)
        try await waitForJob(services, overwriteJobId)
    }

    @Test("enqueueIdentify(.overwrite)：人工語者結果真的被清掉；人物與聲紋留著")
    func identifyOverwriteClearsManualSpeakerWork() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, transcriptId) = try await transcribeAndWait(services, wav)

        // 佈下四種人工痕跡：指派人物、改名、人工搬段落、人工新增語者。
        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        let assigned = try #require(clusters.first)
        let personId = try await services.identity.assign(
            clusterId: assigned.id, personId: nil, newPersonName: "王小明")
        try await services.renameSpeaker(clusterId: assigned.id, label: "主持人")
        let extra = try await services.addSpeaker(
            recordingId: recordingId, label: "旁聽者")
        let movedSegment = try #require(
            try await services.transcripts.segments(transcriptId: transcriptId).first)
        try await services.setSegmentSpeaker(
            segmentId: movedSegment.id, clusterId: extra.id)

        // 確認對話框拿到的數字要對得上實際會消失的東西：
        // 人工新增的語者本身就同時算「人工指派」與「人工命名」（createCluster 兩者都寫）。
        let footprint = try await services.manualFootprint(recordingId: recordingId)
        #expect(footprint.hasSpeakerEdits)
        #expect(footprint.manualSpeakerSegmentCount == 1)
        #expect(footprint.manualClusterCount == 2)
        #expect(footprint.renamedClusterCount == 2)
        let voiceprintsBefore = try await services.persons.voiceprints(personId: personId)
        #expect(!voiceprintsBefore.isEmpty)

        // 使用者明示且已在 UI 確認的破壞性重跑。
        let jobId = try await services.runIdentification(
            recordingId: recordingId, manualOverride: .overwrite)
        try await waitForJob(services, jobId)

        let after = try await services.speakers.clusters(recordingId: recordingId)
        #expect(
            !after.contains { $0.id == assigned.id || $0.id == extra.id },
            "overwrite 沒有真的覆寫人工結果——那使用者按下的確認就是一場空")
        #expect(after.allSatisfy { $0.displayLabelOverride == nil })
        #expect(after.allSatisfy { $0.assignmentMethod != .manual })
        let segments = try await services.transcripts.segments(transcriptId: transcriptId)
        #expect(segments.allSatisfy { $0.clusterAssignedBy == .auto })
        #expect(
            segments.allSatisfy { $0.clusterId != nil },
            "降級人工標記與刪除 cluster 的順序反了 → 自動指派全部落空、語者整批消失")

        // 保留：人物本身與聲紋樣本。這是 UI 對話框對使用者的承諾。
        #expect(try await services.persons.fetch(id: personId)?.name == "王小明")
        #expect(
            try await services.persons.voiceprints(personId: personId).count
                == voiceprintsBefore.count)
    }

    // MARK: - DATA-6

    @Test("DATA-6：人工解除指派後重跑辨識，不得又自動指派回同一個人")
    func unassignSurvivesRerun() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)
        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        let target = try #require(clusters.first)
        let personId = try await services.identity.assign(
            clusterId: target.id, personId: nil, newPersonName: "王小明")

        // 使用者看了一眼，說「這不是他」。這是一個必須被記住的人工決定。
        try await services.unassignSpeakerIdentity(clusterId: target.id)
        let unassigned = try #require(
            try await services.speakers.fetchCluster(id: target.id))
        #expect(unassigned.personId == nil)
        #expect(
            unassigned.assignmentMethod == .manual,
            "解除指派必須留下 manual 痕跡，否則重跑辨識會把人自動指派回去")

        let jobId = try await services.runIdentification(recordingId: recordingId)
        try await waitForJob(services, jobId)

        let after = try #require(
            try await services.speakers.fetchCluster(id: target.id))
        #expect(
            after.personId == nil,
            "使用者的否決被忘記了：自動比對又把王小明指派回這個語者")
        #expect(after.assignmentMethod == .manual)
        // 人物本身沒有被順手刪掉——否決的是這一段錄音的關聯，不是這個人。
        #expect(try await services.persons.fetch(id: personId) != nil)
    }

    // MARK: - DATA-7

    @Test("DATA-7：人物不可合併到自己；合併會搬移場景成員資格與聲紋")
    func mergeRejectsSelfAndTransfersMembership() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)
        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        #expect(clusters.count == 2)
        let sourceId = try await services.identity.assign(
            clusterId: clusters[0].id, personId: nil, newPersonName: "小明")
        let targetId = try await services.identity.assign(
            clusterId: clusters[1].id, personId: nil, newPersonName: "明哥")

        // self-merge 會走到「先搬走全部關聯、再刪掉 source」的路徑上——
        // source 與 target 是同一人時等於把那個人的東西刪光。必須在入口擋掉。
        await #expect(throws: MilkTranscribeError.self) {
            try await services.mergePerson(sourceId: sourceId, into: sourceId)
        }
        #expect(try await services.persons.fetch(id: sourceId) != nil)
        #expect(
            try await services.persons.voiceprints(personId: sourceId).isEmpty == false)

        let scene = CollectionRecord(name: "週會")
        try await services.collections.insert(scene)
        try await services.addCollectionMember(
            collectionId: scene.id, personId: sourceId)
        let sourceVoiceprints = try await services.persons.voiceprints(
            personId: sourceId
        ).count
        let targetVoiceprints = try await services.persons.voiceprints(
            personId: targetId
        ).count

        try await services.mergePerson(sourceId: sourceId, into: targetId)

        #expect(try await services.persons.fetch(id: sourceId) == nil)
        let merged = try #require(try await services.persons.fetch(id: targetId))
        #expect(
            merged.voiceprintCount == sourceVoiceprints + targetVoiceprints,
            "聲紋沒有搬過去 → 合併後的人物比合併前更難被認出來")
        #expect(
            try await services.collectionMemberIds(collectionId: scene.id)
                == [targetId],
            "場景成員資格是人工維護的名單，合併必須搬移而不是丟棄")
        let afterClusters = try await services.speakers.clusters(recordingId: recordingId)
        #expect(afterClusters.allSatisfy { $0.personId == targetId })
    }
}
