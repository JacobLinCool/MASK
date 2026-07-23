import Foundation
import MaskCore

/// MOSS local tracklets + independent segment WeSpeaker + Fluid timeline evidence 的
/// recording-level speaker attribution engine。
public actor HybridSpeakerAttributionEngine: SpeakerAttributionEngine {
    public nonisolated let dimensions = 256

    private let fluid: FluidSpeakerEngine

    public init(fluidConfiguration: FluidSpeakerConfiguration = .production) {
        fluid = FluidSpeakerEngine(configuration: fluidConfiguration)
    }

    public func preload() async throws {
        try await fluid.preload()
    }

    public func unload() async {
        await fluid.unload()
    }

    public func embedding(for samples: [Float]) async throws -> [Float] {
        try await fluid.embedding(for: samples)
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
            throw MaskError.speakerAnalysisFailed(String(localized: "逐字稿沒有可分析的 segment"))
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
            throw MaskError.speakerAnalysisFailed(String(localized: "Fluid timeline 沒有有效 speech evidence"))
        }

        var observations: [SpeakerSegmentObservation] = []
        observations.reserveCapacity(ordered.count)
        for (index, segment) in ordered.enumerated() {
            let duration = segment.end - segment.start
            let vector: [Float]?
            if duration >= 0.5 {
                let windowSeconds = min(duration, 10)
                let midpoint = (segment.start + segment.end) / 2
                let start = max(segment.start, midpoint - windowSeconds / 2)
                let end = min(segment.end, start + windowSeconds)
                let samples = try await Task.detached(priority: .userInitiated) {
                    try AudioSliceReader.read(url: audioURL, start: start, end: end)
                }.value
                vector = samples.count >= 8000 ? try await fluid.embedding(for: samples) : nil
            } else {
                vector = nil
            }
            observations.append(
                SpeakerSegmentObservation(
                    segment: segment,
                    embedding: vector,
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
