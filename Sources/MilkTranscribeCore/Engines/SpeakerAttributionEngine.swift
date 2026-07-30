import Foundation

/// ASR 已確認的語音區間。`localSpeakerLabel` 只在同一個 `chunkIndex` 內有意義；
/// recording-level attribution 不得把它當成跨 chunk 的人物 ID。
public struct SpeakerEvidenceSegment: Codable, Sendable, Equatable {
    public var id: String
    public var start: Double
    public var end: Double
    public var chunkIndex: Int
    public var localSpeakerLabel: String?

    public init(
        id: String,
        start: Double,
        end: Double,
        chunkIndex: Int,
        localSpeakerLabel: String?
    ) {
        self.id = id
        self.start = start
        self.end = end
        self.chunkIndex = chunkIndex
        self.localSpeakerLabel = localSpeakerLabel
    }
}

/// 從 MOSS 的 chunk-local label views 推定 recording speaker rank。
/// 每個 chunk 是一個獨立 count observation；下中位數可容忍少於一半的
/// over-clustered views，且不需要 cosine／accuracy threshold。
public enum MossSpeakerRankEstimator {
    public static func counts(
        segments: [SpeakerEvidenceSegment]
    ) -> [Int: Int] {
        var labels: [Int: Set<String>] = [:]
        for segment in segments {
            if let label = segment.localSpeakerLabel {
                labels[segment.chunkIndex, default: []].insert(label)
            }
        }
        return labels.mapValues(\.count)
    }

    public static func infer(
        segments: [SpeakerEvidenceSegment]
    ) throws -> Int {
        let values = counts(segments: segments).values.filter { $0 > 0 }.sorted()
        guard !values.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "MOSS 沒有 speaker rank evidence"))
        }
        return values[(values.count - 1) / 2]
    }
}

/// 最終 recording-level speaker identity；不是任何上游模型的原始 cluster label。
public struct SpeakerAttribution: Codable, Sendable, Equatable {
    public var segmentId: String
    public var speakerId: String
    public var confidence: Double

    public init(segmentId: String, speakerId: String, confidence: Double) {
        self.segmentId = segmentId
        self.speakerId = speakerId
        self.confidence = confidence
    }
}

public struct SpeakerAttributionDiagnostics: Codable, Sendable, Equatable {
    public var localTrackletCount: Int
    public var mossSpeakerCountByChunk: [Int: Int]
    public var fluidEvidenceSpeakerCount: Int
    public var selectedSpeakerCount: Int
    public var acousticObservationCount: Int

    public init(
        localTrackletCount: Int,
        mossSpeakerCountByChunk: [Int: Int],
        fluidEvidenceSpeakerCount: Int,
        selectedSpeakerCount: Int,
        acousticObservationCount: Int
    ) {
        self.localTrackletCount = localTrackletCount
        self.mossSpeakerCountByChunk = mossSpeakerCountByChunk
        self.fluidEvidenceSpeakerCount = fluidEvidenceSpeakerCount
        self.selectedSpeakerCount = selectedSpeakerCount
        self.acousticObservationCount = acousticObservationCount
    }
}

/// 不含真值的 inference trace。用來稽核各 evidence path 如何指向最終 identity，
/// 並讓 benchmark 能在不重做模型推論的情況下分析架構錯誤。
public struct SpeakerAttributionEvidence: Codable, Sendable, Equatable {
    public var segmentId: String
    public var embedding: [Float]?
    public var acousticSpeakerId: String?
    public var localSpeakerId: String?
    public var fluidSpeakerId: String?
    public var acousticSimilarityBySpeaker: [String: Double]

    public init(
        segmentId: String,
        embedding: [Float]?,
        acousticSpeakerId: String?,
        localSpeakerId: String?,
        fluidSpeakerId: String?,
        acousticSimilarityBySpeaker: [String: Double]
    ) {
        self.segmentId = segmentId
        self.embedding = embedding
        self.acousticSpeakerId = acousticSpeakerId
        self.localSpeakerId = localSpeakerId
        self.fluidSpeakerId = fluidSpeakerId
        self.acousticSimilarityBySpeaker = acousticSimilarityBySpeaker
    }
}

public struct SpeakerAttributionResult: Codable, Sendable, Equatable {
    public var assignments: [SpeakerAttribution]
    public var speakerCentroids: [String: [Float]]
    public var diagnostics: SpeakerAttributionDiagnostics
    public var evidence: [SpeakerAttributionEvidence]
    public var sourceSpeakerIdMapping: [String: String]
    public var speakerTimeline: [DiarizedSpeakerTurn]

    public init(
        assignments: [SpeakerAttribution],
        speakerCentroids: [String: [Float]],
        diagnostics: SpeakerAttributionDiagnostics,
        evidence: [SpeakerAttributionEvidence] = [],
        sourceSpeakerIdMapping: [String: String] = [:],
        speakerTimeline: [DiarizedSpeakerTurn] = []
    ) {
        self.assignments = assignments
        self.speakerCentroids = speakerCentroids
        self.diagnostics = diagnostics
        self.evidence = evidence
        self.sourceSpeakerIdMapping = sourceSpeakerIdMapping
        self.speakerTimeline = speakerTimeline
    }
}

/// 把 MOSS 的文字時間軸與 chunk-local labels 轉成整段錄音一致的 speaker identity。
///
/// 實作者必須一次分析整段錄音；不得要求 oracle speaker count，也不得把任何單一
/// clustering backend 的輸出直接當作最終身份。
public protocol SpeakerAttributionEngine: SpeakerEmbeddingEngine {
    func attribute(
        audioURL: URL,
        segments: [SpeakerEvidenceSegment],
        progress: @escaping @Sendable (_ completed: Int, _ total: Int) -> Void
    ) async throws -> SpeakerAttributionResult
}
