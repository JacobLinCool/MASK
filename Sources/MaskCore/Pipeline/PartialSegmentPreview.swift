import Foundation

/// Reducer for the transient transcript shown while independent chunks run.
///
/// Final persistence is ordered separately by `ChunkTranscriptionPipeline`;
/// this type gives every UI consumer the same deterministic preview semantics.
public struct PartialSegmentPreview: Sendable {
    public private(set) var segments: [MossSegment]

    public init(segments: [MossSegment] = []) {
        self.segments = segments.sorted(by: Self.precedes)
    }

    public mutating func append(_ newSegments: [MossSegment]) {
        segments.append(contentsOf: newSegments)
        segments.sort(by: Self.precedes)
    }

    public mutating func reset(chunkIndex: Int) {
        segments.removeAll { $0.chunkIndex == chunkIndex }
    }

    private static func precedes(_ lhs: MossSegment, _ rhs: MossSegment) -> Bool {
        if lhs.chunkIndex != rhs.chunkIndex {
            return lhs.chunkIndex < rhs.chunkIndex
        }
        if lhs.start != rhs.start { return lhs.start < rhs.start }
        if lhs.end != rhs.end { return lhs.end < rhs.end }
        return (lhs.speakerLabel ?? "", lhs.text)
            < (rhs.speakerLabel ?? "", rhs.text)
    }
}
