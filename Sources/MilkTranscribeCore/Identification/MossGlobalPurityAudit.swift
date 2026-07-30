import Foundation

/// Plans the mandatory second, recording-global leave-one-out audit for canonical
/// transcript occurrences.
public struct MossGlobalPurityMontagePlanner: Sendable {
    public let configuration: MossSpeakerPathConfiguration

    public init(configuration: MossSpeakerPathConfiguration = .init()) {
        self.configuration = configuration
    }

    public func plan(
        problem: MossSpeakerPathProblem,
        resolution: MossSpeakerPathResolution
    ) throws -> [MossIdentityMontagePlan] {
        try configuration.validate()
        let windowByIndex = Dictionary(
            uniqueKeysWithValues: problem.windows.map { ($0.index, $0) })
        let canonicalOccurrences = problem.occurrences.filter { occurrence in
            guard let window = windowByIndex[occurrence.windowIndex],
                window.role == .canonical,
                let ownership = window.ownership
            else { return false }
            let midpoint = (occurrence.start + occurrence.end) / 2
            return midpoint >= ownership.start && midpoint <= ownership.end
        }
        guard !canonicalOccurrences.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "global purity 沒有 canonical occurrences")
        }
        let groups = Dictionary(
            grouping: canonicalOccurrences
        ) { occurrence in
            resolution.speakerIdByOccurrence[occurrence.id]
        }
        guard !groups.keys.contains(nil) else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "global purity occurrence 缺少 preliminary path")
        }
        let rankedBySpeaker: [String: [MossWindowSegmentOccurrence]] = Dictionary(
            uniqueKeysWithValues: groups.map { optionalSpeakerId, members in
                let speakerId = optionalSpeakerId!
                return (
                    speakerId,
                    members.sorted {
                        rank(
                            $0,
                            before: $1,
                            windowByIndex: windowByIndex)
                    }
                )
            })
        var foldByOccurrenceId: [String: Int] = [:]
        for members in rankedBySpeaker.values {
            for (index, occurrence) in members.enumerated() {
                foldByOccurrenceId[occurrence.id] =
                    index % configuration.heldOutAuditFolds
            }
        }
        let occurrenceById = Dictionary(
            uniqueKeysWithValues: canonicalOccurrences.map { ($0.id, $0) })
        let speakerByOccurrenceId = Dictionary(
            uniqueKeysWithValues: rankedBySpeaker.flatMap { entry in
                entry.value.map { ($0.id, entry.key) }
            })
        let sourceContextByOccurrenceId =
            try MossConversationContextPlanner.contextsByOccurrenceId(
                windows: problem.windows,
                occurrences: problem.occurrences)

        var plans: [MossIdentityMontagePlan] = []
        for auditPass in 0..<configuration.globalAuditPasses {
            for fold in 0..<configuration.heldOutAuditFolds {
                let targetIds = canonicalOccurrences.sorted {
                    ($0.start, $0.end, $0.id) < ($1.start, $1.end, $1.id)
                }.filter {
                    foldByOccurrenceId[$0.id] == fold
                }.map(\.id)
                guard !targetIds.isEmpty else { continue }
                let anchorIds = try rankedBySpeaker.keys.sorted().flatMap {
                    speakerId -> [String] in
                    let candidates = rankedBySpeaker[
                        speakerId, default: []
                    ].filter { foldByOccurrenceId[$0.id] != fold }
                    let start =
                        auditPass
                        * configuration.anchorCountPerIdentityPerFold
                    let end =
                        start
                        + configuration.anchorCountPerIdentityPerFold
                    guard candidates.count >= end else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "global purity 缺少兩組不重疊 anchor banks：\(speakerId)")
                    }
                    return candidates[start..<end].map(\.id)
                }
                let anchorSeconds = anchorIds.reduce(0.0) {
                    guard let occurrence = occurrenceById[$1] else {
                        return $0
                    }
                    return $0 + occurrence.end - occurrence.start
                        + configuration.montageSilenceSeconds
                }
                guard anchorSeconds
                    < configuration.maxMontageSourceSeconds
                        + configuration.montageSilenceSeconds
                else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "global purity anchor roster 超出 montage 容量")
                }
                let batches = try targetBatches(
                    targetIds,
                    occurrenceById: occurrenceById,
                    sourceContextByOccurrenceId:
                        sourceContextByOccurrenceId,
                    reservedSeconds: anchorSeconds)
                for (batchIndex, batch) in batches.enumerated() {
                    let planId =
                        "global-purity-p\(auditPass)-f\(fold)-b\(batchIndex)"
                    var cursor = 0.0
                    var items: [MossIdentityMontageItem] = []
                    for anchorId in anchorIds {
                        guard let occurrence = occurrenceById[anchorId],
                            let speakerId =
                                speakerByOccurrenceId[anchorId]
                        else {
                            throw MilkTranscribeError.speakerAnalysisFailed(
                                "global purity anchor provenance 不完整")
                        }
                        items.append(
                            makeItem(
                                id: "\(planId)-item\(items.count)",
                                role: .anchor,
                                speakerId: speakerId,
                                occurrence: occurrence,
                                sourceContext: MossSourceInterval(
                                    start: occurrence.start,
                                    end: occurrence.end),
                                cursor: &cursor))
                    }
                    for targetId in batch {
                        guard let occurrence = occurrenceById[targetId],
                            let speakerId =
                                speakerByOccurrenceId[targetId]
                        else {
                            throw MilkTranscribeError.speakerAnalysisFailed(
                                "global purity target provenance 不完整")
                        }
                        items.append(
                            makeItem(
                                id: "\(planId)-item\(items.count)",
                                role: .heldOutOccurrence,
                                speakerId: speakerId,
                                occurrence: occurrence,
                                sourceContext:
                                    sourceContextByOccurrenceId[targetId]!,
                                cursor: &cursor))
                    }
                    let anchorOccurrenceIds = Set(
                        items.filter { $0.role == .anchor }
                            .map(\.occurrenceId))
                    guard items.filter({
                        $0.role == .heldOutOccurrence
                    }).allSatisfy({
                        !anchorOccurrenceIds.contains($0.occurrenceId)
                    }) else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "global held-out occurrence 不可成為自己的 anchor")
                    }
                    plans.append(
                        MossIdentityMontagePlan(
                            id: planId,
                            purpose: .globalPurity,
                            foldIndex: fold,
                            auditPassIndex: auditPass,
                            items: items))
                }
            }
        }
        let plannedTargets = plans.flatMap(\.items)
            .filter { $0.role == .heldOutOccurrence }
            .map(\.occurrenceId)
        let targetCounts = Dictionary(
            grouping: plannedTargets, by: { $0 }).mapValues(\.count)
        guard plannedTargets.count
            == canonicalOccurrences.count
                * configuration.globalAuditPasses,
            Set(plannedTargets) == Set(canonicalOccurrences.map(\.id)),
            targetCounts.values.allSatisfy({
                $0 == configuration.globalAuditPasses
            })
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "global purity 必須以兩組獨立 anchors audit 每個 occurrence")
        }
        return plans
    }

    private func targetBatches(
        _ targetIds: [String],
        occurrenceById: [String: MossWindowSegmentOccurrence],
        sourceContextByOccurrenceId: [String: MossSourceInterval],
        reservedSeconds: Double
    ) throws -> [[String]] {
        var result: [[String]] = []
        var current: [String] = []
        var used = reservedSeconds
        let maximumWithTrailingSeparator =
            configuration.maxMontageSourceSeconds
            + configuration.montageSilenceSeconds
        for id in targetIds {
            guard occurrenceById[id] != nil else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "global purity target 不存在")
            }
            guard let sourceContext = sourceContextByOccurrenceId[id] else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "global purity target context 不存在")
            }
            let seconds =
                sourceContext.end - sourceContext.start
                + configuration.montageSilenceSeconds
            guard reservedSeconds + seconds
                <= maximumWithTrailingSeparator
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "單一 global purity target 超出 montage 容量")
            }
            if !current.isEmpty,
                used + seconds > maximumWithTrailingSeparator
            {
                result.append(current)
                current = []
                used = reservedSeconds
            }
            current.append(id)
            used += seconds
        }
        if !current.isEmpty { result.append(current) }
        return result
    }

    private func makeItem(
        id: String,
        role: MossIdentityMontageItemRole,
        speakerId: String,
        occurrence: MossWindowSegmentOccurrence,
        sourceContext: MossSourceInterval,
        cursor: inout Double
    ) -> MossIdentityMontageItem {
        let contextDuration = sourceContext.end - sourceContext.start
        let montage = MossSourceInterval(
            start: cursor,
            end: cursor + contextDuration)
        let observation = MossSourceInterval(
            start: cursor + occurrence.start - sourceContext.start,
            end: cursor + occurrence.end - sourceContext.start)
        cursor += contextDuration + configuration.montageSilenceSeconds
        return MossIdentityMontageItem(
            id: id,
            role: role,
            expectedIdentityId: speakerId,
            occurrenceId: occurrence.id,
            source: MossSourceInterval(
                start: occurrence.start,
                end: occurrence.end),
            sourceContext: sourceContext,
            montage: montage,
            montageCopies: [observation],
            montageContextCopies: [montage])
    }

    private func rank(
        _ left: MossWindowSegmentOccurrence,
        before right: MossWindowSegmentOccurrence,
        windowByIndex: [Int: MossContextWindow]
    ) -> Bool {
        let leftDuration = left.end - left.start
        let rightDuration = right.end - right.start
        if leftDuration != rightDuration { return leftDuration > rightDuration }
        let leftContext = windowByIndex[left.windowIndex]!.context
        let rightContext = windowByIndex[right.windowIndex]!.context
        let leftEdge = min(
            left.start - leftContext.start,
            leftContext.end - left.end)
        let rightEdge = min(
            right.start - rightContext.start,
            rightContext.end - right.end)
        if leftEdge != rightEdge { return leftEdge > rightEdge }
        return left.id < right.id
    }
}

public struct MossGlobalPurityMontageInterpreter: Sendable {
    public init() {}

    public func interpret(
        canonicalOccurrenceIds: Set<String>,
        montageTranscripts: [MossIdentityMontageTranscript]
    ) throws -> MossGlobalPathPurityResult {
        struct Decision {
            var occurrenceId: String
            var claimedSpeakerId: String
            var auditPassIndex: Int
            var resolvedKey: String?
            var targetLabel: String?
            var transcript: MossIdentityMontageTranscript
            var anchors: [MossIdentityMontageItem]
        }
        struct IdentityPair: Hashable {
            var left: String
            var right: String

            init(_ first: String, _ second: String) {
                left = min(first, second)
                right = max(first, second)
            }
        }

        var anchorLabelsByMontageId: [String: [String: String]] = [:]
        for transcript in montageTranscripts.sorted(by: { $0.id < $1.id }) {
            guard transcript.purpose == .globalPurity,
                transcript.auditPassIndex != nil
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "global purity montage 缺少 audit pass provenance")
            }
            anchorLabelsByMontageId[transcript.id] =
                try anchorLabelBySpeaker(
                    anchors: transcript.items.filter {
                        $0.role == .anchor
                    },
                    transcript: transcript)
        }

        var relationObservations:
            [IdentityPair: [MossAnchorIdentityRelationObservation]] = [:]
        for montageId in anchorLabelsByMontageId.keys.sorted() {
            let labels = anchorLabelsByMontageId[montageId, default: [:]]
            let speakers = labels.keys.sorted()
            for leftIndex in speakers.indices {
                for rightIndex in speakers.indices
                where rightIndex > leftIndex
                {
                    let left = speakers[leftIndex]
                    let right = speakers[rightIndex]
                    relationObservations[
                        IdentityPair(left, right), default: []
                    ].append(
                        MossAnchorIdentityRelationObservation(
                            montageId: montageId,
                            supportsSameIdentity:
                                labels[left] == labels[right]))
                }
            }
        }
        let relationAudits = relationObservations.map {
            pair, observations in
            let values = Set(observations.map(\.supportsSameIdentity))
            let disposition: MossAnchorIdentityRelationDisposition
            if values == [true] {
                disposition = .unanimousSame
            } else if values == [false] {
                disposition = .unanimousDifferent
            } else {
                disposition = .unstable
            }
            return MossAnchorIdentityRelationAudit(
                id: "global-anchor-relation-\(pair.left)-\(pair.right)",
                leftIdentityId: pair.left,
                rightIdentityId: pair.right,
                observations: observations.sorted {
                    $0.montageId < $1.montageId
                },
                disposition: disposition)
        }.sorted { $0.id < $1.id }

        var decisions: [Decision] = []
        for transcript in montageTranscripts.sorted(by: { $0.id < $1.id }) {
            guard transcript.purpose == .globalPurity,
                let auditPassIndex = transcript.auditPassIndex,
                let anchorLabelBySpeaker =
                    anchorLabelsByMontageId[transcript.id]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "global purity montage evidence 不完整")
            }
            let anchors = transcript.items.filter { $0.role == .anchor }
            let expectedSpeakers = Set(
                anchors.compactMap(\.expectedIdentityId))
            let rosterIsComplete =
                Set(anchorLabelBySpeaker.keys) == expectedSpeakers
            var speakersByLabel: [String: Set<String>] = [:]
            for (speakerId, label) in anchorLabelBySpeaker {
                speakersByLabel[label, default: []].insert(speakerId)
            }
            for target in transcript.items where target.role == .heldOutOccurrence {
                guard let claimed = target.expectedIdentityId else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "global purity target 缺少 claimed path")
                }
                let label = transcript.localLabelByItemId[target.id]
                let candidates =
                    label.map { speakersByLabel[$0, default: []] } ?? []
                let resolvedKey: String?
                if rosterIsComplete, candidates.count == 1 {
                    resolvedKey = candidates.first
                } else if rosterIsComplete, let label,
                    candidates.isEmpty
                {
                    resolvedKey = "novel:\(transcript.id):\(label)"
                } else {
                    resolvedKey = nil
                }
                decisions.append(
                    Decision(
                        occurrenceId: target.occurrenceId,
                        claimedSpeakerId: claimed,
                        auditPassIndex: auditPassIndex,
                        resolvedKey: resolvedKey,
                        targetLabel: label,
                        transcript: transcript,
                        anchors: anchors))
            }
        }
        let decisionsByOccurrence = Dictionary(
            grouping: decisions, by: \.occurrenceId)
        guard Set(decisionsByOccurrence.keys) == canonicalOccurrenceIds,
            decisionsByOccurrence.values.allSatisfy({
                $0.count == 2
                    && Set($0.map(\.auditPassIndex)) == [0, 1]
                    && Set($0.map(\.claimedSpeakerId)).count == 1
            })
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "global purity 必須有兩筆獨立 target observations")
        }

        var audits: [MossGlobalPathPurityAudit] = []
        var witnesses: [MossOccurrencePurityWitness] = []
        var resolved: [String: String] = [:]
        for occurrenceId in decisionsByOccurrence.keys.sorted() {
            let occurrenceDecisions =
                decisionsByOccurrence[occurrenceId]!.sorted {
                    $0.auditPassIndex < $1.auditPassIndex
                }
            let claimedSpeaker = occurrenceDecisions[0].claimedSpeakerId
            let keys = occurrenceDecisions.compactMap(\.resolvedKey)
            let accepted =
                keys.count == 2 && Set(keys).count == 1
                    && !keys[0].hasPrefix("novel:")
                ? keys[0] : nil
            let resolvedSpeaker = accepted ?? claimedSpeaker
            let disposition: MossOccurrencePurityDisposition
            if accepted == claimedSpeaker {
                disposition = .inlier
            } else if accepted != nil {
                disposition = .globalPathReassigned
            } else {
                disposition = .ambiguousPathDeferred
            }
            resolved[occurrenceId] = resolvedSpeaker
            var witnessIds: [String] = []
            var anchorOccurrenceIds: Set<String> = []
            for decision in occurrenceDecisions {
                for anchor in decision.anchors.sorted(by: {
                    $0.id < $1.id
                }) {
                    guard let targetLabel = decision.targetLabel,
                        let anchorLabel =
                            decision.transcript.localLabelByItemId[anchor.id]
                    else { continue }
                    let witnessId =
                        "\(decision.transcript.id)-test-\(occurrenceId)-anchor-\(anchor.occurrenceId)"
                    witnessIds.append(witnessId)
                    anchorOccurrenceIds.insert(anchor.occurrenceId)
                    witnesses.append(
                        MossOccurrencePurityWitness(
                            id: witnessId,
                            kind: .globalPathAuditMontage,
                            testedOccurrenceId: occurrenceId,
                            comparisonOccurrenceId:
                                anchor.occurrenceId,
                            supportsSameIdentity:
                                targetLabel == anchorLabel,
                            sourceSeconds:
                                anchor.source.end
                                - anchor.source.start))
                }
            }
            audits.append(
                MossGlobalPathPurityAudit(
                    id: "global-audit-\(occurrenceId)",
                    occurrenceId: occurrenceId,
                    claimedSpeakerId: claimedSpeaker,
                    resolvedSpeakerId: resolvedSpeaker,
                    disposition: disposition,
                    anchorOccurrenceIds: anchorOccurrenceIds.sorted(),
                    witnessIds: witnessIds.sorted()))
        }
        return MossGlobalPathPurityResult(
            audits: audits.sorted { $0.id < $1.id },
            witnesses: witnesses.sorted { $0.id < $1.id },
            resolvedSpeakerIdByOccurrence: resolved,
            anchorRelationAudits: relationAudits,
            montageTranscripts: montageTranscripts.sorted { $0.id < $1.id })
    }

    private func anchorLabelBySpeaker(
        anchors: [MossIdentityMontageItem],
        transcript: MossIdentityMontageTranscript
    ) throws -> [String: String] {
        var counts: [String: [String: Int]] = [:]
        for anchor in anchors {
            guard let speakerId = anchor.expectedIdentityId,
                let label = transcript.localLabelByItemId[anchor.id]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "global purity anchor provenance 不完整")
            }
            counts[speakerId, default: [:]][label, default: 0] += 1
        }
        var labelBySpeaker: [String: String] = [:]
        for (speakerId, labelCounts) in counts {
            let ranked = labelCounts.sorted {
                if $0.value != $1.value { return $0.value > $1.value }
                return $0.key < $1.key
            }
            guard let winner = ranked.first,
                ranked.count == 1 || winner.value > ranked[1].value
            else {
                continue
            }
            labelBySpeaker[speakerId] = winner.key
        }
        return labelBySpeaker
    }
}
