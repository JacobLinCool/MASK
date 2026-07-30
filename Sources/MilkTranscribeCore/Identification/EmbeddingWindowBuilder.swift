import Foundation
import MilkTranscribeData

/// 聲紋抽取視窗：同一 speaker key 的相鄰發言合併成 3–10 秒。
public struct EmbeddingWindow: Sendable, Equatable {
    public var segmentIds: [String]
    /// segment_embeddings 以此為 key（視窗第一個 segment）。
    public var anchorSegmentId: String
    public var chunkIndex: Int
    public var label: String
    public var start: Double
    public var end: Double

    public var seconds: Double { end - start }
}

public enum EmbeddingWindowBuilder {
    /// 依高精度 diarization 的 recording-level speaker assignment 建 voiceprint 視窗。
    public static func build(
        segments: [SegmentRecord],
        speakerBySegmentId: [String: String],
        minSeconds: Double = 3.0,
        maxSeconds: Double = 10.0,
        dropShorterThan: Double = 1.0
    ) -> [EmbeddingWindow] {
        var windows: [EmbeddingWindow] = []
        var current: EmbeddingWindow?

        func close() {
            if let window = current, window.seconds >= dropShorterThan {
                windows.append(window)
            }
            current = nil
        }

        for segment in segments.sorted(by: { $0.idx < $1.idx }) {
            guard let label = speakerBySegmentId[segment.id] else {
                close()
                continue
            }
            let sameRun =
                current != nil && current!.chunkIndex == segment.chunkIndex
                && current!.label == label
                && segment.startTime - current!.end <= 1.0

            if !sameRun {
                close()
            }
            if current == nil {
                current = EmbeddingWindow(
                    segmentIds: [segment.id],
                    anchorSegmentId: segment.id,
                    chunkIndex: segment.chunkIndex,
                    label: label,
                    start: segment.startTime,
                    end: min(segment.endTime, segment.startTime + maxSeconds)
                )
                if current!.seconds >= minSeconds { close() }
                continue
            }

            // 同一 run：延長視窗
            let extendedEnd = min(segment.endTime, current!.start + maxSeconds)
            current!.segmentIds.append(segment.id)
            current!.end = max(current!.end, extendedEnd)
            if current!.seconds >= minSeconds {
                close()
            }
        }
        close()
        return windows
    }
}
