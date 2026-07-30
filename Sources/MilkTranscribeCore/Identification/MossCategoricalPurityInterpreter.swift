import Foundation

private struct MossLocalPurityDecision {
    var occurrence: MossWindowSegmentOccurrence
    var claimedIdentityId: String
    var spans: [MossLocalPurityDecisionSpan]
    var transcript: MossIdentityMontageTranscript
    var anchorItems: [MossIdentityMontageItem]
}

private struct MossLocalPurityDecisionSpan {
    var start: Double
    var end: Double
    var montageLabel: String
    var candidateIdentityIds: [String]
    var text: String
}

private struct MossLocalIdentityPair: Hashable {
    var left: String
    var right: String

    init(_ first: String, _ second: String) {
        left = min(first, second)
        right = max(first, second)
    }
}

/// Converts categorical montage timelines into deferred source-aligned boundary
/// hypotheses over unmodified raw occurrences.
///
/// A single local montage cannot create a permanent speaker or split a path atom. It
/// records what MOSS observed; global multi-context reconstruction later decides
/// whether a proposed boundary is reproducible.
public struct MossCategoricalPurityInterpreter: Sendable {
    public init() {}

    public func interpretLocal(
        windowTranscripts: [MossWindowTranscript],
        montageTranscripts: [MossIdentityMontageTranscript]
    ) throws -> MossLocalLabelPurityResult {
        let sourceOccurrences = windowTranscripts.flatMap(\.occurrences)
        let sourceOccurrenceById = Dictionary(
            uniqueKeysWithValues: sourceOccurrences.map { ($0.id, $0) })
        guard sourceOccurrenceById.count == sourceOccurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed("MOSS occurrence ID 重複")
        }
        guard montageTranscripts.allSatisfy({ $0.purpose == .localPurity }) else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "local purity interpreter 收到非 local montage")
        }

        var anchorLabelByIdentityByMontageId:
            [String: [String: String]] = [:]
        for transcript in montageTranscripts.sorted(by: { $0.id < $1.id }) {
            guard Set(transcript.items.map(\.id)).count == transcript.items.count else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "montage item ID 重複：\(transcript.id)")
            }
            guard Set(transcript.labelSecondsByItemId.keys)
                    == Set(transcript.items.map(\.id))
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "montage 每個 item 都必須保留 categorical observation map")
            }
            let anchors = transcript.items.filter { $0.role == .anchor }
            guard anchors.allSatisfy({
                !(transcript.labelSecondsByItemId[$0.id] ?? [:]).isEmpty
            }) else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "local purity anchor 不可為 unobserved")
            }
            anchorLabelByIdentityByMontageId[transcript.id] =
                try anchorLabelByIdentity(
                anchors: anchors,
                localLabelByItemId: transcript.localLabelByItemId,
                montageId: transcript.id)
        }
        let anchorRelationAudits = anchorRelationAudits(
            anchorLabelByIdentityByMontageId:
                anchorLabelByIdentityByMontageId)
        let canonicalIdentityByIdentity = try canonicalIdentityComponents(
            relationAudits: anchorRelationAudits,
            identities: Set(
                anchorLabelByIdentityByMontageId.values.flatMap(\.keys)))

        var decisions: [MossLocalPurityDecision] = []
        for transcript in montageTranscripts.sorted(by: { $0.id < $1.id }) {
            let anchors = transcript.items.filter { $0.role == .anchor }
            guard let anchorLabelByIdentity =
                anchorLabelByIdentityByMontageId[transcript.id]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "montage anchor relation evidence 遺失")
            }
            var identitiesByMontageLabel: [String: Set<String>] = [:]
            for (identity, label) in anchorLabelByIdentity {
                identitiesByMontageLabel[label, default: []].insert(
                    canonicalIdentityByIdentity[identity] ?? identity)
            }
            for target in transcript.items where target.role == .heldOutOccurrence {
                guard let claimedIdentityId = target.expectedIdentityId,
                    let sourceOccurrence =
                        sourceOccurrenceById[target.occurrenceId]
                else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "held-out montage target 缺少 identity 或 source occurrence")
                }
                guard !anchors.contains(where: {
                    $0.occurrenceId == target.occurrenceId
                }) else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "held-out occurrence 被用作自己的 anchor")
                }
                let spans = observedSourceSpans(
                    target: target,
                    transcript: transcript
                ).map { span in
                    MossLocalPurityDecisionSpan(
                        start: span.start,
                        end: span.end,
                        montageLabel: span.label,
                        candidateIdentityIds:
                            identitiesByMontageLabel[
                                span.label, default: []
                            ].sorted(),
                        text: span.text)
                }
                decisions.append(
                    MossLocalPurityDecision(
                        occurrence: sourceOccurrence,
                        claimedIdentityId: claimedIdentityId,
                        spans: spans,
                        transcript: transcript,
                        anchorItems: anchors))
            }
        }

        let sourceDecisionIds = decisions.map(\.occurrence.id)
        guard Set(sourceDecisionIds) == Set(sourceOccurrences.map(\.id)),
            sourceDecisionIds.count == sourceOccurrences.count
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 source occurrence 必須恰好有一個 held-out categorical observation")
        }

        var audits: [MossLocalLabelPurityAudit] = []
        var boundaryHypotheses: [MossOccurrenceBoundaryHypothesis] = []
        var witnesses: [MossOccurrencePurityWitness] = []
        var occurrenceIdsByTracklet: [MossSpeakerTrackletID: [String]] = [:]

        for decision in decisions.sorted(by: {
            ($0.occurrence.start, $0.occurrence.end, $0.occurrence.id)
                < ($1.occurrence.start, $1.occurrence.end, $1.occurrence.id)
        }) {
            let sourceOccurrence = decision.occurrence
            let claimed = MossIdentityMontagePlanner.identityId(
                windowIndex: sourceOccurrence.windowIndex,
                localLabel: sourceOccurrence.localSpeakerLabel)
            guard decision.claimedIdentityId == claimed else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "montage claimed identity 與 occurrence provenance 不一致")
            }

            let resolvedTracklet = MossSpeakerTrackletID(
                windowIndex: sourceOccurrence.windowIndex,
                localSpeakerLabel: sourceOccurrence.localSpeakerLabel,
                purityFragmentIndex: 0)
            let canonicalClaimed =
                canonicalIdentityByIdentity[claimed] ?? claimed
            let disposition: MossOccurrencePurityDisposition
            if decision.spans.isEmpty {
                disposition = .unobservedPathDeferred
            } else if decision.spans.contains(where: {
                $0.candidateIdentityIds.count > 1
            }) {
                disposition = .ambiguousPathDeferred
            } else if decision.spans.allSatisfy({
                $0.candidateIdentityIds == [canonicalClaimed]
            }) {
                disposition = .inlier
            } else {
                disposition = .candidateBoundaryDeferred
            }
            occurrenceIdsByTracklet[resolvedTracklet, default: []].append(
                sourceOccurrence.id)

            boundaryHypotheses.append(
                MossOccurrenceBoundaryHypothesis(
                    id: "boundary-hypothesis-\(sourceOccurrence.id)",
                    sourceOccurrenceId: sourceOccurrence.id,
                    montageId: decision.transcript.id,
                    claimedIdentityId: claimed,
                    spans: decision.spans.map {
                        MossOccurrenceIdentitySpanHypothesis(
                            source: MossSourceInterval(
                                start: $0.start,
                                end: $0.end),
                            montageLabel: $0.montageLabel,
                            candidateIdentityIds: $0.candidateIdentityIds,
                            text: $0.text)
                    }))

            var witnessIds: [String] = []
            for (spanIndex, span) in decision.spans.enumerated() {
                for anchor in decision.anchorItems.sorted(by: { $0.id < $1.id }) {
                    guard anchor.expectedIdentityId != nil,
                        let anchorLabel =
                            decision.transcript.localLabelByItemId[anchor.id]
                    else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "purity anchor 缺少 expected identity 或 categorical label")
                    }
                    let witnessId =
                        "\(decision.transcript.id)-test-\(sourceOccurrence.id)-span-\(String(format: "%03d", spanIndex))-anchor-\(anchor.occurrenceId)"
                    witnessIds.append(witnessId)
                    witnesses.append(
                        MossOccurrencePurityWitness(
                            id: witnessId,
                            kind: .localAuditMontage,
                            testedOccurrenceId: sourceOccurrence.id,
                            comparisonOccurrenceId: anchor.occurrenceId,
                            supportsSameIdentity:
                                span.montageLabel == anchorLabel,
                            sourceSeconds: span.end - span.start))
                }
            }
            audits.append(
                MossLocalLabelPurityAudit(
                    id: "local-audit-\(sourceOccurrence.id)",
                    occurrenceId: sourceOccurrence.id,
                    sourceOccurrenceId: sourceOccurrence.id,
                    originalLocalSpeakerLabel:
                        sourceOccurrence.localSpeakerLabel,
                    resolvedTrackletId: resolvedTracklet,
                    disposition: disposition,
                    anchorOccurrenceIds:
                        decision.anchorItems.map(\.occurrenceId).sorted(),
                    witnessIds: witnessIds.sorted()))
        }

        let tracklets = occurrenceIdsByTracklet.map { id, occurrenceIds in
            MossSpeakerTracklet(
                id: id,
                occurrenceIds: occurrenceIds.sorted())
        }.sorted { $0.id < $1.id }
        return MossLocalLabelPurityResult(
            auditedOccurrences: sourceOccurrences.sorted {
                ($0.start, $0.end, $0.windowIndex, $0.id)
                    < ($1.start, $1.end, $1.windowIndex, $1.id)
            },
            tracklets: tracklets,
            audits: audits.sorted { $0.id < $1.id },
            boundaryHypotheses: boundaryHypotheses.sorted { $0.id < $1.id },
            anchorRelationAudits: anchorRelationAudits,
            witnesses: witnesses.sorted { $0.id < $1.id },
            montageTranscripts: montageTranscripts.sorted { $0.id < $1.id })
    }

    private struct ObservedSourceSpan {
        var start: Double
        var end: Double
        var label: String
        var text: String
    }

    private func observedSourceSpans(
        target: MossIdentityMontageItem,
        transcript: MossIdentityMontageTranscript
    ) -> [ObservedSourceSpan] {
        guard target.montageCopies.count == 1,
            let observation = target.montageCopies.first
        else {
            return []
        }
        let observationDuration = observation.end - observation.start
        let sourceDuration = target.source.end - target.source.start
        guard observationDuration > 0, sourceDuration > 0 else {
            return []
        }
        let scale = sourceDuration / observationDuration
        var spans: [ObservedSourceSpan] = []
        for occurrence in transcript.occurrences {
            let start = max(observation.start, occurrence.start)
            let end = min(observation.end, occurrence.end)
            guard start < end else { continue }
            spans.append(
                ObservedSourceSpan(
                    start:
                        target.source.start
                        + (start - observation.start) * scale,
                    end:
                        target.source.start
                        + (end - observation.start) * scale,
                    label: occurrence.localSpeakerLabel,
                    text: occurrence.text))
        }
        guard !spans.isEmpty else { return [] }

        var merged: [ObservedSourceSpan] = []
        for label in Set(spans.map(\.label)).sorted() {
            let ordered = spans.filter { $0.label == label }.sorted {
                ($0.start, $0.end, $0.text) < ($1.start, $1.end, $1.text)
            }
            for span in ordered {
                if let last = merged.indices.last,
                    merged[last].label == label,
                    span.start <= merged[last].end
                {
                    merged[last].end = max(merged[last].end, span.end)
                    if !span.text.isEmpty,
                        !merged[last].text.contains(span.text)
                    {
                        merged[last].text += " " + span.text
                    }
                } else {
                    merged.append(span)
                }
            }
        }
        return merged.sorted {
            ($0.start, $0.end, $0.label, $0.text)
                < ($1.start, $1.end, $1.label, $1.text)
        }
    }

    private func anchorLabelByIdentity(
        anchors: [MossIdentityMontageItem],
        localLabelByItemId: [String: String],
        montageId: String
    ) throws -> [String: String] {
        var labelCountsByIdentity: [String: [String: Int]] = [:]
        for anchor in anchors {
            guard let identity = anchor.expectedIdentityId,
                let label = localLabelByItemId[anchor.id]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "montage anchor 缺少 identity 或 categorical label")
            }
            labelCountsByIdentity[identity, default: [:]][label, default: 0] += 1
        }

        var montageLabelByIdentity: [String: String] = [:]
        for (identity, counts) in labelCountsByIdentity {
            let ranked = counts.sorted {
                if $0.value != $1.value { return $0.value > $1.value }
                return $0.key < $1.key
            }
            guard let winner = ranked.first,
                ranked.count == 1 || winner.value > ranked[1].value
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "MOSS anchor identity 沒有唯一 categorical plurality：\(montageId)")
            }
            montageLabelByIdentity[identity] = winner.key
        }

        return montageLabelByIdentity
    }

    private func anchorRelationAudits(
        anchorLabelByIdentityByMontageId:
            [String: [String: String]]
    ) -> [MossAnchorIdentityRelationAudit] {
        var observationsByPair:
            [MossLocalIdentityPair: [MossAnchorIdentityRelationObservation]] = [:]
        for montageId in anchorLabelByIdentityByMontageId.keys.sorted() {
            let labels =
                anchorLabelByIdentityByMontageId[montageId, default: [:]]
            let identities = labels.keys.sorted()
            for leftIndex in identities.indices {
                for rightIndex in identities.indices
                where rightIndex > leftIndex
                {
                    let left = identities[leftIndex]
                    let right = identities[rightIndex]
                    observationsByPair[
                        MossLocalIdentityPair(left, right), default: []
                    ].append(
                        MossAnchorIdentityRelationObservation(
                            montageId: montageId,
                            supportsSameIdentity:
                                labels[left] == labels[right]))
                }
            }
        }
        return observationsByPair.map { pair, observations in
            let sameValues = Set(
                observations.map(\.supportsSameIdentity))
            let disposition: MossAnchorIdentityRelationDisposition
            if sameValues == [true] {
                disposition = .unanimousSame
            } else if sameValues == [false] {
                disposition = .unanimousDifferent
            } else {
                disposition = .unstable
            }
            return MossAnchorIdentityRelationAudit(
                id: "anchor-relation-\(pair.left)-\(pair.right)",
                leftIdentityId: pair.left,
                rightIdentityId: pair.right,
                observations: observations.sorted {
                    $0.montageId < $1.montageId
                },
                disposition: disposition)
        }.sorted { $0.id < $1.id }
    }

    private func canonicalIdentityComponents(
        relationAudits: [MossAnchorIdentityRelationAudit],
        identities: Set<String>
    ) throws -> [String: String] {
        var sameNeighbors: [String: Set<String>] = Dictionary(
            uniqueKeysWithValues: identities.map { ($0, []) })
        for audit in relationAudits
        where audit.disposition == .unanimousSame
        {
            sameNeighbors[audit.leftIdentityId, default: []].insert(
                audit.rightIdentityId)
            sameNeighbors[audit.rightIdentityId, default: []].insert(
                audit.leftIdentityId)
        }
        var result: [String: String] = [:]
        var visited: Set<String> = []
        for identity in identities.sorted() where !visited.contains(identity) {
            var stack = [identity]
            var component: Set<String> = []
            while let current = stack.popLast() {
                guard visited.insert(current).inserted else { continue }
                component.insert(current)
                stack.append(
                    contentsOf:
                        sameNeighbors[current, default: []].sorted().reversed())
            }
            let representative = component.min()!
            for member in component { result[member] = representative }
        }
        for audit in relationAudits
        where audit.disposition == .unanimousDifferent
        {
            guard result[audit.leftIdentityId]
                != result[audit.rightIdentityId]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchor same/different relations 具有傳遞矛盾")
            }
        }
        return result
    }

}
