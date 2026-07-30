import Foundation

/// Commits a local MOSS boundary only after recording-global paths exist and every
/// independent source context that can observe the span agrees with that path.
///
/// This resolver uses categorical identities and exact interval intersections only.
/// It has no acoustic score, confidence threshold, majority vote, or nearest-speaker
/// fallback.
public struct MossDeferredBoundaryResolver: Sendable {
    public init() {}

    public func resolve(
        canonicalOccurrences: [MossWindowSegmentOccurrence],
        problem: MossSpeakerPathProblem,
        resolution: MossSpeakerPathResolution
    ) throws -> [MossBoundaryResolutionAudit] {
        let occurrenceById = Dictionary(
            uniqueKeysWithValues: problem.occurrences.map { ($0.id, $0) })
        guard occurrenceById.count == problem.occurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "deferred boundary resolver 收到重複 occurrence ID")
        }
        let hypothesisByOccurrence = Dictionary(
            uniqueKeysWithValues: problem.boundaryHypotheses.map {
                ($0.sourceOccurrenceId, $0)
            })
        guard hypothesisByOccurrence.count == problem.boundaryHypotheses.count
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 occurrence 最多只能有一個 boundary hypothesis")
        }
        let stableSpeakerIds = Set(
            resolution.observerPathStabilityAudits.compactMap {
                $0.disposition == .stable ? $0.speakerId : nil
            })

        return try canonicalOccurrences.sorted {
            ($0.start, $0.end, $0.id) < ($1.start, $1.end, $1.id)
        }.map { occurrence in
            guard let originalSpeaker =
                resolution.speakerIdByOccurrence[occurrence.id]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "canonical occurrence 缺少 global path")
            }
            guard let hypothesis =
                hypothesisByOccurrence[occurrence.id],
                !hypothesis.spans.isEmpty
            else {
                return retained(
                    occurrence: occurrence,
                    speakerId: originalSpeaker,
                    hypothesisId:
                        hypothesisByOccurrence[occurrence.id]?.id
                        ?? "no-boundary-hypothesis")
            }

            let orderedSpans = hypothesis.spans.sorted {
                ($0.source.start, $0.source.end, $0.montageLabel)
                    < ($1.source.start, $1.source.end, $1.montageLabel)
            }
            guard zip(orderedSpans, orderedSpans.dropFirst()).allSatisfy({
                $0.source.end <= $1.source.start
            }) else {
                return rejected(
                    occurrence: occurrence,
                    speakerId: originalSpeaker,
                    hypothesis: hypothesis,
                    disposition: .rejectedContextDisagreement)
            }

            var speakerBySpan: [String] = []
            for span in orderedSpans {
                guard span.candidateIdentityIds.count == 1,
                    let identity = span.candidateIdentityIds.first,
                    let parsed =
                        MossIdentityMontagePlanner.parseIdentityId(identity),
                    let speakerId = resolution.speakerIdByTracklet[
                        MossSpeakerTrackletID(
                            windowIndex: parsed.windowIndex,
                            localSpeakerLabel: parsed.localLabel,
                            purityFragmentIndex: 0)
                    ]
                else {
                    return rejected(
                        occurrence: occurrence,
                        speakerId: originalSpeaker,
                        hypothesis: hypothesis,
                        disposition: .rejectedAmbiguousIdentity)
                }
                guard stableSpeakerIds.contains(speakerId) else {
                    return rejected(
                        occurrence: occurrence,
                        speakerId: originalSpeaker,
                        hypothesis: hypothesis,
                        disposition: .rejectedUnstablePath)
                }
                speakerBySpan.append(speakerId)
            }
            let distinctSpeakers = Set(speakerBySpan)
            var commonSupportingWindows: Set<Int>?
            for (span, speakerId) in zip(orderedSpans, speakerBySpan) {
                let supportInterval =
                    distinctSpeakers.count == 1
                    ? MossSourceInterval(
                        start: occurrence.start,
                        end: occurrence.end)
                    : span.source
                let support = observerSupport(
                    span: supportInterval,
                    expectedSpeakerId: speakerId,
                    sourceWindowIndex: occurrence.windowIndex,
                    problem: problem,
                    resolution: resolution)
                guard support.disagreeingWindowIndices.isEmpty else {
                    return rejected(
                        occurrence: occurrence,
                        speakerId: originalSpeaker,
                        hypothesis: hypothesis,
                        disposition: .rejectedContextDisagreement)
                }
                guard support.supportingWindowIndices.count >= 2 else {
                    return rejected(
                        occurrence: occurrence,
                        speakerId: originalSpeaker,
                        hypothesis: hypothesis,
                        disposition:
                            .rejectedInsufficientIndependentContexts)
                }
                if let existing = commonSupportingWindows {
                    commonSupportingWindows =
                        existing.intersection(
                            support.supportingWindowIndices)
                } else {
                    commonSupportingWindows =
                        support.supportingWindowIndices
                }
            }
            guard let commonSupportingWindows,
                commonSupportingWindows.count >= 2
            else {
                return rejected(
                    occurrence: occurrence,
                    speakerId: originalSpeaker,
                    hypothesis: hypothesis,
                    disposition:
                        .rejectedInsufficientIndependentContexts)
            }
            if distinctSpeakers == [originalSpeaker] {
                return retained(
                    occurrence: occurrence,
                    speakerId: originalSpeaker,
                    hypothesisId: hypothesis.id)
            }
            let segments: [MossRecordingSegment]
            if distinctSpeakers.count == 1,
                let reassignedSpeaker = distinctSpeakers.first
            {
                segments = [
                    MossRecordingSegment(
                        id: "\(occurrence.id)-reassigned",
                        start: occurrence.start,
                        end: occurrence.end,
                        text: occurrence.text,
                        speakerId: reassignedSpeaker,
                        sourceOccurrenceIds: [occurrence.id])
                ]
            } else {
                segments = partition(
                    occurrence: occurrence,
                    spans: orderedSpans,
                    speakerIds: speakerBySpan)
            }
            return MossBoundaryResolutionAudit(
                sourceOccurrenceId: occurrence.id,
                hypothesisId: hypothesis.id,
                disposition: .committed,
                resolvedSegments: segments,
                supportingWindowIndices:
                    commonSupportingWindows.sorted())
        }
    }

    private struct ObserverSupport {
        var supportingWindowIndices: Set<Int>
        var disagreeingWindowIndices: Set<Int>
    }

    private func observerSupport(
        span: MossSourceInterval,
        expectedSpeakerId: String,
        sourceWindowIndex: Int,
        problem: MossSpeakerPathProblem,
        resolution: MossSpeakerPathResolution
    ) -> ObserverSupport {
        let midpoint = (span.start + span.end) / 2
        var supporting: Set<Int> = []
        var disagreeing: Set<Int> = []
        for window in problem.windows
        where window.index != sourceWindowIndex
            && midpoint >= window.context.start
            && midpoint <= window.context.end
        {
            let speakers = Set(
                problem.occurrences.compactMap { occurrence -> String? in
                    guard occurrence.windowIndex == window.index,
                        occurrence.start <= midpoint,
                        midpoint < occurrence.end
                    else { return nil }
                    return resolution.speakerIdByOccurrence[occurrence.id]
                })
            if speakers == [expectedSpeakerId] {
                supporting.insert(window.index)
            } else if !speakers.isEmpty {
                disagreeing.insert(window.index)
            }
        }
        return ObserverSupport(
            supportingWindowIndices: supporting,
            disagreeingWindowIndices: disagreeing)
    }

    private func partition(
        occurrence: MossWindowSegmentOccurrence,
        spans: [MossOccurrenceIdentitySpanHypothesis],
        speakerIds: [String]
    ) -> [MossRecordingSegment] {
        precondition(spans.count == speakerIds.count && spans.count >= 2)
        var boundaries = [occurrence.start]
        for index in 1..<spans.count {
            boundaries.append(
                (spans[index - 1].source.end + spans[index].source.start)
                    / 2)
        }
        boundaries.append(occurrence.end)

        var result: [MossRecordingSegment] = []
        for index in spans.indices {
            let segment = MossRecordingSegment(
                id: "\(occurrence.id)-boundary-\(String(format: "%03d", index))",
                start: boundaries[index],
                end: boundaries[index + 1],
                text: spans[index].text,
                speakerId: speakerIds[index],
                sourceOccurrenceIds: [occurrence.id])
            if let last = result.indices.last,
                result[last].speakerId == segment.speakerId
            {
                result[last].end = segment.end
                if !segment.text.isEmpty {
                    if !result[last].text.isEmpty {
                        result[last].text += " "
                    }
                    result[last].text += segment.text
                }
            } else {
                result.append(segment)
            }
        }
        return result
    }

    private func retained(
        occurrence: MossWindowSegmentOccurrence,
        speakerId: String,
        hypothesisId: String
    ) -> MossBoundaryResolutionAudit {
        MossBoundaryResolutionAudit(
            sourceOccurrenceId: occurrence.id,
            hypothesisId: hypothesisId,
            disposition: .retainedOriginalOccurrence,
            resolvedSegments: [
                MossRecordingSegment(
                    id: "\(occurrence.id)-retained",
                    start: occurrence.start,
                    end: occurrence.end,
                    text: occurrence.text,
                    speakerId: speakerId,
                    sourceOccurrenceIds: [occurrence.id])
            ],
            supportingWindowIndices: [])
    }

    private func rejected(
        occurrence: MossWindowSegmentOccurrence,
        speakerId: String,
        hypothesis: MossOccurrenceBoundaryHypothesis,
        disposition: MossBoundaryResolutionDisposition
    ) -> MossBoundaryResolutionAudit {
        var audit = retained(
            occurrence: occurrence,
            speakerId: speakerId,
            hypothesisId: hypothesis.id)
        audit.disposition = disposition
        return audit
    }
}
