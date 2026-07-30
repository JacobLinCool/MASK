import Foundation

/// Builds a threshold-free natural conversation carrier for every MOSS occurrence.
///
/// The carrier is the smallest source interval containing the occurrence immediately
/// before the target, the target itself, and the occurrence immediately after it in
/// the same MOSS context window. At a window edge it contains the available pair.
/// The audited interval remains the target occurrence; neighboring audio exists only
/// to preserve turn-taking and timestamp observability when MOSS sees the montage.
public enum MossConversationContextPlanner {
    public static func contextsByOccurrenceId(
        windows: [MossContextWindow],
        occurrences: [MossWindowSegmentOccurrence]
    ) throws -> [String: MossSourceInterval] {
        guard Set(windows.map(\.index)).count == windows.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "conversation context window index 重複")
        }
        guard Set(occurrences.map(\.id)).count == occurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "conversation context occurrence ID 重複")
        }
        let windowByIndex = Dictionary(
            uniqueKeysWithValues: windows.map { ($0.index, $0) })
        let byWindow = Dictionary(grouping: occurrences, by: \.windowIndex)
        var result: [String: MossSourceInterval] = [:]
        for windowIndex in byWindow.keys.sorted() {
            guard let window = windowByIndex[windowIndex] else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "conversation context 找不到 occurrence window")
            }
            let ordered = byWindow[windowIndex, default: []].sorted {
                ($0.start, $0.end, $0.id) < ($1.start, $1.end, $1.id)
            }
            for index in ordered.indices {
                let first = max(ordered.startIndex, index - 1)
                let last = min(ordered.index(before: ordered.endIndex), index + 1)
                let neighborhood = ordered[first...last]
                let context = MossSourceInterval(
                    start: neighborhood.map(\.start).min()!,
                    end: neighborhood.map(\.end).max()!)
                let target = ordered[index]
                guard context.start >= window.context.start,
                    context.end <= window.context.end,
                    context.start <= target.start,
                    target.end <= context.end
                else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "conversation context 超出 MOSS source window")
                }
                result[target.id] = context
            }
        }
        guard result.count == occurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "conversation context 未覆蓋所有 occurrences")
        }
        return result
    }
}
