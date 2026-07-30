import Foundation
import MilkTranscribeCore

/// MOSS local tracklets + independent segment WeSpeaker + Fluid timeline evidence 的
/// recording-level speaker attribution engine。
public actor HybridSpeakerAttributionEngine: SpeakerAttributionEngine {
    public nonisolated let dimensions = 256
    public nonisolated let modelId: String

    private let fluid: FluidSpeakerEngine

    public init(fluidConfiguration: FluidSpeakerConfiguration = .production) {
        self.modelId = FluidSpeakerEngine.defaultModelId
        fluid = FluidSpeakerEngine(configuration: fluidConfiguration)
    }

    public func preload() async throws {
        try await fluid.preload()
    }

    public func unload() async {
        await fluid.unload()
    }

    public func embeddings(for windows: [[Float]]) async throws -> [[Float]] {
        try await fluid.embeddings(for: windows)
    }

    public func attribute(
        audioURL: URL,
        segments: [SpeakerEvidenceSegment],
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> SpeakerAttributionResult {
        let ordered = segments.sorted {
            ($0.start, $0.end, $0.id) < ($1.start, $1.end, $1.id)
        }
        guard !ordered.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "逐字稿沒有可分析的 segment"))
        }

        // 1000 個固定 progress units 給完整 Fluid evidence pass；其後每個 MOSS
        // segment 一個 unit，避免兩階段的 progress denominator 改變。
        let totalUnits = 1000 + ordered.count
        progress(0, totalUnits)
        let inferredSpeakerCount = try MossSpeakerRankEstimator.infer(segments: ordered)
        let diarization = try await fluid.diarize(
            audioURL: audioURL,
            inferredSpeakerCount: inferredSpeakerCount,
            progress: { completed, total in
                let fraction = Double(completed) / Double(max(total, 1))
                progress(min(Int(fraction * 1000), 999), totalUnits)
            })
        progress(1000, totalUnits)

        let validTurns = diarization.turns.filter {
            !$0.speakerId.isEmpty && $0.start.isFinite && $0.end.isFinite && $0.end > $0.start
        }.sorted { ($0.start, $0.end, $0.speakerId) < ($1.start, $1.end, $1.speakerId) }
        guard !validTurns.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "Fluid timeline 沒有有效 speech evidence"))
        }

        /// 只先算出取樣視窗；samples 分批讀取，取回向量後立刻釋放該批。
        /// 一次把整份錄音的視窗讀進記憶體，長會議會是每段 10 秒 × 640KB 的常駐峰值。
        struct PendingWindow {
            var segmentIndex: Int
            var start: Double
            var end: Double
        }

        var pendingWindows: [PendingWindow] = []
        pendingWindows.reserveCapacity(ordered.count)
        for (index, segment) in ordered.enumerated() {
            let duration = segment.end - segment.start
            guard duration >= 0.5 else { continue }
            let windowSeconds = min(duration, 10)
            let midpoint = (segment.start + segment.end) / 2
            let start = max(segment.start, midpoint - windowSeconds / 2)
            let end = min(segment.end, start + windowSeconds)
            pendingWindows.append(
                PendingWindow(segmentIndex: index, start: start, end: end))
        }

        var vectorBySegmentIndex: [Int: [Float]] = [:]
        vectorBySegmentIndex.reserveCapacity(pendingWindows.count)
        let batchSize = 128
        var batchStart = 0
        while batchStart < pendingWindows.count {
            try Task.checkCancellation()
            let batchEnd = min(batchStart + batchSize, pendingWindows.count)
            var batchSamples: [[Float]] = []
            var batchIndices: [Int] = []
            batchSamples.reserveCapacity(batchEnd - batchStart)
            batchIndices.reserveCapacity(batchEnd - batchStart)
            for window in pendingWindows[batchStart..<batchEnd] {
                let start = window.start
                let end = window.end
                let samples = try await Task.detached(priority: .userInitiated) {
                    try AudioSliceReader.read(url: audioURL, start: start, end: end)
                }.value
                guard samples.count >= 8000 else { continue }
                batchSamples.append(samples)
                batchIndices.append(window.segmentIndex)
            }
            if !batchSamples.isEmpty {
                let vectors = try await fluid.embeddings(for: batchSamples)
                guard vectors.count == batchSamples.count else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "批次聲紋數量錯誤：預期 \(batchSamples.count)，實際 \(vectors.count)")
                }
                for (segmentIndex, vector) in zip(batchIndices, vectors) {
                    guard vector.count == dimensions, vector.allSatisfy(\.isFinite) else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "segment \(segmentIndex) 聲紋無效：維度 \(vector.count)")
                    }
                    vectorBySegmentIndex[segmentIndex] = vector
                }
            }
            batchStart = batchEnd
        }

        var observations: [SpeakerSegmentObservation] = []
        observations.reserveCapacity(ordered.count)
        for (index, segment) in ordered.enumerated() {
            observations.append(
                SpeakerSegmentObservation(
                    segment: segment,
                    embedding: vectorBySegmentIndex[index],
                    fluidSpeakerId: fluidSpeaker(for: segment, turns: validTurns)))
            progress(1000 + index + 1, totalUnits)
        }

        var result = try RecordingSpeakerAttribution.solve(
            observations: observations,
            fluidSpeakerCentroids: diarization.speakerCentroids,
            dimensions: dimensions)
        result.speakerTimeline = validTurns.compactMap { turn in
            result.sourceSpeakerIdMapping[turn.speakerId].map {
                DiarizedSpeakerTurn(speakerId: $0, start: turn.start, end: turn.end)
            }
        }
        return result
    }

    private func fluidSpeaker(
        for segment: SpeakerEvidenceSegment,
        turns: [DiarizedSpeakerTurn]
    ) -> String? {
        var overlap: [String: Double] = [:]
        for turn in turns where turn.start < segment.end && turn.end > segment.start {
            let seconds = min(turn.end, segment.end) - max(turn.start, segment.start)
            if seconds > 0 { overlap[turn.speakerId, default: 0] += seconds }
        }
        if let best = overlap.max(by: {
            if $0.value != $1.value { return $0.value < $1.value }
            return $0.key > $1.key
        })?.key {
            return best
        }
        let midpoint = (segment.start + segment.end) / 2
        return turns.min {
            let lhs = distance(midpoint, to: $0)
            let rhs = distance(midpoint, to: $1)
            if lhs != rhs { return lhs < rhs }
            return $0.speakerId < $1.speakerId
        }?.speakerId
    }

    private func distance(_ time: Double, to turn: DiarizedSpeakerTurn) -> Double {
        if time < turn.start { return turn.start - time }
        if time > turn.end { return time - turn.end }
        return 0
    }
}

extension HybridSpeakerAttributionEngine: ComputeBackend {
    public nonisolated var location: ComputeLocation { .local }

    public func state() async -> BackendState {
        let status = ModelCatalog.statuses().first { $0.id == "fluid" }
        let snapshotComplete = FluidSpeakerModelSnapshot.isComplete(
            at: ModelCatalog.fluidModelDirectory())
        return BackendState(
            location: .local,
            isAvailable: true,
            modelId: modelId,
            needsDownload: !snapshotComplete,
            downloadFraction: status?.fraction)
    }

    public func prepare() async throws {
        try await preload()
    }

    public func release() async {
        await unload()
    }
}
