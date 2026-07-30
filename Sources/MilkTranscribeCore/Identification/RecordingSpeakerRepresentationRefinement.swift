import Foundation

/// 一個已對齊 MOSS/Fluid identity space 的高容量 speaker-representation observation。
/// `localSpeakerId` 與 `timelineSpeakerId` 皆為 recording-global identity，不是上游 raw ID。
public struct SpeakerRepresentationObservation: Sendable, Equatable {
    public var segmentId: String
    public var start: Double
    public var end: Double
    public var embedding: [Float]
    public var localSpeakerId: String?
    public var timelineSpeakerId: String?

    public init(
        segmentId: String,
        start: Double,
        end: Double,
        embedding: [Float],
        localSpeakerId: String?,
        timelineSpeakerId: String?
    ) {
        self.segmentId = segmentId
        self.start = start
        self.end = end
        self.embedding = embedding
        self.localSpeakerId = localSpeakerId
        self.timelineSpeakerId = timelineSpeakerId
    }
}

public struct SpeakerRepresentationRefinementResult: Sendable, Equatable {
    public var assignments: [SpeakerAttribution]
    public var speakerCentroids: [String: [Float]]
    public var evidence: [SpeakerAttributionEvidence]

    public init(
        assignments: [SpeakerAttribution],
        speakerCentroids: [String: [Float]],
        evidence: [SpeakerAttributionEvidence]
    ) {
        self.assignments = assignments
        self.speakerCentroids = speakerCentroids
        self.evidence = evidence
    }
}

/// Threshold-free ERes2NetV2 refinement after MOSS/Fluid identity registration.
///
/// 每個 identity 以 duration 最長的一半 observations 建立加權 prototype；segment 最終
/// identity 是 acoustic、MOSS-local、Fluid-timeline 三個離散 views 的 stable majority。
/// 此 solver 沒有相似度 gate、clustering threshold 或 oracle speaker count。
public enum RecordingSpeakerRepresentationRefinement {
    public static func solve(
        observations: [SpeakerRepresentationObservation],
        identityIds: [String],
        dimensions: Int
    ) throws -> SpeakerRepresentationRefinementResult {
        let identities = Array(Set(identityIds)).sorted()
        guard dimensions > 0, !observations.isEmpty, !identities.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                String(localized: "缺少高容量 speaker representation 證據"))
        }
        let ordered = observations.sorted {
            ($0.start, $0.end, $0.segmentId) < ($1.start, $1.end, $1.segmentId)
        }
        guard Set(ordered.map(\.segmentId)).count == ordered.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "segment ID 重複"))
        }
        let identitySet = Set(identities)
        for observation in ordered {
            guard observation.start.isFinite, observation.end.isFinite,
                observation.end > observation.start,
                observation.embedding.count == dimensions,
                observation.embedding.allSatisfy(\.isFinite),
                observation.embedding.contains(where: { $0 != 0 }),
                observation.localSpeakerId.map(identitySet.contains) ?? true,
                observation.timelineSpeakerId.map(identitySet.contains) ?? true
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    String(localized: "speaker representation observation 無效"))
            }
        }

        var prototypes: [String: [Float]] = [:]
        for identity in identities {
            let members = ordered.filter { $0.localSpeakerId == identity }.sorted {
                let lhsDuration = $0.end - $0.start
                let rhsDuration = $1.end - $1.start
                if lhsDuration != rhsDuration { return lhsDuration > rhsDuration }
                return ($0.start, $0.end, $0.segmentId) < ($1.start, $1.end, $1.segmentId)
            }
            guard !members.isEmpty else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    String(localized: "identity \(identity) 缺少獨立 representation anchor"))
            }
            let selected = members.prefix((members.count + 1) / 2)
            prototypes[identity] = VectorMath.weightedMean(selected.map {
                ($0.embedding, max($0.end - $0.start, 0.001))
            })
        }

        var assignments: [SpeakerAttribution] = []
        var evidence: [SpeakerAttributionEvidence] = []
        for observation in ordered {
            let similarities = Dictionary(uniqueKeysWithValues: identities.map { identity in
                (identity, VectorMath.cosine(observation.embedding, prototypes[identity]!))
            })
            let acoustic = identities.max {
                let lhs = similarities[$0]!
                let rhs = similarities[$1]!
                if lhs != rhs { return lhs < rhs }
                return $0 > $1
            }!
            let views = [acoustic, observation.localSpeakerId, observation.timelineSpeakerId]
                .compactMap { $0 }
            var votes: [String: Int] = [:]
            for view in views { votes[view, default: 0] += 1 }
            let maximum = votes.values.max()!
            let tied = Set(votes.filter { $0.value == maximum }.map(\.key))
            let selected = views.first(where: tied.contains)!
            assignments.append(
                SpeakerAttribution(
                    segmentId: observation.segmentId,
                    speakerId: selected,
                    confidence: Double(maximum) / Double(views.count)))
            evidence.append(
                SpeakerAttributionEvidence(
                    segmentId: observation.segmentId,
                    embedding: observation.embedding,
                    acousticSpeakerId: acoustic,
                    localSpeakerId: observation.localSpeakerId,
                    fluidSpeakerId: observation.timelineSpeakerId,
                    acousticSimilarityBySpeaker: similarities))
        }
        return SpeakerRepresentationRefinementResult(
            assignments: assignments,
            speakerCentroids: prototypes,
            evidence: evidence)
    }
}
