import Foundation

/// A transcript interval intentionally carries no upstream speaker label.
public struct TimedTranscriptSegment: Codable, Sendable, Equatable {
    public var id: String
    public var start: Double
    public var end: Double

    public init(id: String, start: Double, end: Double) {
        self.id = id
        self.start = start
        self.end = end
    }
}

/// Deterministically projects an independently decoded speaker timeline onto text timestamps.
/// Speaker identity is chosen by maximum intersecting activity duration; a stable ID resolves an
/// exact tie. Missing activity is an explicit model failure, never a MOSS-label fallback.
public enum TranscriptSpeakerAlignment {
    public static func align(
        segments: [TimedTranscriptSegment],
        activity: SpeakerActivityResult
    ) throws -> [SpeakerAttribution] {
        let ordered = segments.sorted {
            ($0.start, $0.end, $0.id) < ($1.start, $1.end, $1.id)
        }
        guard !ordered.isEmpty, Set(ordered.map(\.id)).count == ordered.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                String(localized: "transcript speaker alignment 輸入無效"))
        }

        var assignments: [SpeakerAttribution] = []
        assignments.reserveCapacity(ordered.count)
        for segment in ordered {
            guard segment.start.isFinite, segment.end.isFinite, segment.end > segment.start else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    String(localized: "transcript segment 時間範圍無效"))
            }

            var secondsBySpeaker: [String: Double] = [:]
            for turn in activity.turns where turn.start < segment.end && turn.end > segment.start {
                let intersection = min(turn.end, segment.end) - max(turn.start, segment.start)
                if intersection > 0 {
                    secondsBySpeaker[turn.speakerId, default: 0] += intersection
                }
            }
            let totalActivity = secondsBySpeaker.values.reduce(0, +)
            guard totalActivity > 0,
                let selected = secondsBySpeaker.sorted(by: {
                    if $0.value != $1.value { return $0.value > $1.value }
                    return $0.key < $1.key
                }).first
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    String(localized: "transcript segment 沒有 speaker activity"))
            }
            assignments.append(
                SpeakerAttribution(
                    segmentId: segment.id,
                    speakerId: selected.key,
                    confidence: selected.value / totalActivity))
        }
        return assignments
    }
}
