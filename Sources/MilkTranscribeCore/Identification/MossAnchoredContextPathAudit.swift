import Foundation

/// One source-preserving MOSS path reconstruction plan.
///
/// Roster anchors are copied first. The complete conversation window is then copied
/// exactly once, in its original order. Only occurrences in `targetOccurrences` are
/// interpreted; every target belongs to the opposite cross-fit fold from every
/// anchor.
public struct MossAnchoredContextPlan:
    Codable, Hashable, Sendable
{
    public var id: String
    public var sourceWindow: MossContextWindow
    public var foldIndex: Int
    public var auditPassIndex: Int
    public var anchorItems: [MossIdentityMontageItem]
    public var targetOccurrences: [MossWindowSegmentOccurrence]
    public var conversationMontage: MossSourceInterval

    public init(
        id: String,
        sourceWindow: MossContextWindow,
        foldIndex: Int,
        auditPassIndex: Int,
        anchorItems: [MossIdentityMontageItem],
        targetOccurrences: [MossWindowSegmentOccurrence],
        conversationMontage: MossSourceInterval
    ) {
        self.id = id
        self.sourceWindow = sourceWindow
        self.foldIndex = foldIndex
        self.auditPassIndex = auditPassIndex
        self.anchorItems = anchorItems
        self.targetOccurrences = targetOccurrences
        self.conversationMontage = conversationMontage
    }
}

/// Complete timestamped MOSS evidence for one anchored, uninterrupted conversation.
public struct MossAnchoredContextTranscript:
    Codable, Hashable, Sendable
{
    public var id: String
    public var sourceWindow: MossContextWindow
    public var foldIndex: Int
    public var auditPassIndex: Int
    public var anchorItems: [MossIdentityMontageItem]
    public var targetOccurrences: [MossWindowSegmentOccurrence]
    public var conversationMontage: MossSourceInterval
    public var montageOccurrences: [MossWindowSegmentOccurrence]
    public var conversationOccurrences: [MossWindowSegmentOccurrence]
    public var labelSecondsByAnchorItemId:
        [String: [String: Double]]
    public var localLabelByAnchorItemId: [String: String]
    public var labelSecondsByTargetOccurrenceId:
        [String: [String: Double]]
    public var localLabelByTargetOccurrenceId: [String: String]

    public init(
        id: String,
        sourceWindow: MossContextWindow,
        foldIndex: Int,
        auditPassIndex: Int,
        anchorItems: [MossIdentityMontageItem],
        targetOccurrences: [MossWindowSegmentOccurrence],
        conversationMontage: MossSourceInterval,
        montageOccurrences: [MossWindowSegmentOccurrence],
        conversationOccurrences: [MossWindowSegmentOccurrence],
        labelSecondsByAnchorItemId:
            [String: [String: Double]],
        localLabelByAnchorItemId: [String: String],
        labelSecondsByTargetOccurrenceId:
            [String: [String: Double]],
        localLabelByTargetOccurrenceId: [String: String]
    ) {
        self.id = id
        self.sourceWindow = sourceWindow
        self.foldIndex = foldIndex
        self.auditPassIndex = auditPassIndex
        self.anchorItems = anchorItems
        self.targetOccurrences = targetOccurrences
        self.conversationMontage = conversationMontage
        self.montageOccurrences = montageOccurrences
        self.conversationOccurrences = conversationOccurrences
        self.labelSecondsByAnchorItemId =
            labelSecondsByAnchorItemId
        self.localLabelByAnchorItemId =
            localLabelByAnchorItemId
        self.labelSecondsByTargetOccurrenceId =
            labelSecondsByTargetOccurrenceId
        self.localLabelByTargetOccurrenceId =
            localLabelByTargetOccurrenceId
    }
}

public struct MossAnchoredContextPathObservation:
    Codable, Hashable, Sendable
{
    public var transcriptId: String
    public var sourceWindowIndex: Int
    public var auditPassIndex: Int
    public var montageLabel: String?
    public var candidateSpeakerIds: [String]

    public init(
        transcriptId: String,
        sourceWindowIndex: Int,
        auditPassIndex: Int,
        montageLabel: String?,
        candidateSpeakerIds: [String]
    ) {
        self.transcriptId = transcriptId
        self.sourceWindowIndex = sourceWindowIndex
        self.auditPassIndex = auditPassIndex
        self.montageLabel = montageLabel
        self.candidateSpeakerIds = candidateSpeakerIds
    }
}

public struct MossAnchoredContextPathAudit:
    Codable, Hashable, Sendable
{
    public var occurrenceId: String
    public var claimedSpeakerId: String
    public var resolvedSpeakerId: String
    public var disposition: MossOccurrencePurityDisposition
    public var observations: [MossAnchoredContextPathObservation]

    public init(
        occurrenceId: String,
        claimedSpeakerId: String,
        resolvedSpeakerId: String,
        disposition: MossOccurrencePurityDisposition,
        observations: [MossAnchoredContextPathObservation]
    ) {
        self.occurrenceId = occurrenceId
        self.claimedSpeakerId = claimedSpeakerId
        self.resolvedSpeakerId = resolvedSpeakerId
        self.disposition = disposition
        self.observations = observations
    }
}

public struct MossAnchoredContextPathResult:
    Codable, Hashable, Sendable
{
    public var audits: [MossAnchoredContextPathAudit]
    public var resolvedSpeakerIdByOccurrence: [String: String]
    public var anchorRelationAudits:
        [MossAnchorIdentityRelationAudit]
    public var transcripts: [MossAnchoredContextTranscript]

    public init(
        audits: [MossAnchoredContextPathAudit],
        resolvedSpeakerIdByOccurrence: [String: String],
        anchorRelationAudits:
            [MossAnchorIdentityRelationAudit],
        transcripts: [MossAnchoredContextTranscript]
    ) {
        self.audits = audits
        self.resolvedSpeakerIdByOccurrence =
            resolvedSpeakerIdByOccurrence
        self.anchorRelationAudits = anchorRelationAudits
        self.transcripts = transcripts
    }
}

/// Plans two disjoint anchor banks for each target fold and the uninterrupted
/// full-hour conversation context.
public struct MossAnchoredContextPlanner: Sendable {
    public let configuration: MossSpeakerPathConfiguration

    public init(
        configuration: MossSpeakerPathConfiguration = .init()
    ) {
        self.configuration = configuration
    }

    public func plan(
        problem: MossSpeakerPathProblem,
        resolution: MossSpeakerPathResolution
    ) throws -> [MossAnchoredContextPlan] {
        try configuration.validate()
        let windowByIndex = Dictionary(
            uniqueKeysWithValues: problem.windows.map {
                ($0.index, $0)
            })
        let canonicalOccurrences =
            problem.occurrences.filter { occurrence in
                guard
                    let window =
                        windowByIndex[occurrence.windowIndex],
                    window.role == .canonical,
                    let ownership = window.ownership
                else { return false }
                let midpoint =
                    (occurrence.start + occurrence.end) / 2
                return midpoint >= ownership.start
                    && midpoint <= ownership.end
            }
        guard !canonicalOccurrences.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context 沒有 canonical occurrences")
        }
        let groups = Dictionary(
            grouping: canonicalOccurrences
        ) { occurrence in
            resolution.speakerIdByOccurrence[occurrence.id]
        }
        guard !groups.keys.contains(nil) else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context occurrence 缺少 global path")
        }
        let stableSpeakerIds = Set(
            resolution.observerPathStabilityAudits.compactMap {
                $0.disposition == .stable
                    ? $0.speakerId : nil
            })
        let rankedBySpeaker: [String: [MossWindowSegmentOccurrence]] =
            Dictionary(
                uniqueKeysWithValues: groups.map {
                    optionalSpeakerId, members in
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
        guard Set(rankedBySpeaker.keys).isSubset(
            of: stableSpeakerIds)
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context 只能使用 stable global paths")
        }

        var foldByOccurrenceId: [String: Int] = [:]
        for members in rankedBySpeaker.values {
            for (index, occurrence) in members.enumerated() {
                foldByOccurrenceId[occurrence.id] =
                    index % configuration.heldOutAuditFolds
            }
        }
        let conversationWindows = try configuration
            .anchoredConversationContextsForOneHour.map { context in
                guard
                    let window = problem.windows.first(where: {
                        $0.context == context
                    })
                else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "anchored context 找不到 frozen full-hour window")
                }
                return window
            }.sorted { $0.index < $1.index }
        guard conversationWindows.count == 1,
            conversationWindows[0].context
                == MossSourceInterval(
                    start: 0,
                    end: configuration.canonicalContextSeconds)
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context 必須使用一個完整 canonical source context")
        }

        var plans: [MossAnchoredContextPlan] = []
        for window in conversationWindows {
            for auditPass in 0..<configuration.globalAuditPasses {
                for fold in 0..<configuration.heldOutAuditFolds {
                    let targets = canonicalOccurrences.filter {
                        occurrence in
                        let midpoint =
                            (occurrence.start + occurrence.end) / 2
                        return midpoint >= window.context.start
                            && midpoint <= window.context.end
                            && foldByOccurrenceId[occurrence.id]
                                == fold
                    }.sorted {
                        ($0.start, $0.end, $0.id)
                            < ($1.start, $1.end, $1.id)
                    }
                    guard !targets.isEmpty else { continue }
                    let planId =
                        "anchored-context-w\(window.index)-p\(auditPass)-f\(fold)"
                    var cursor = 0.0
                    var anchorItems: [MossIdentityMontageItem] = []
                    for speakerId in rankedBySpeaker.keys.sorted() {
                        let candidates =
                            rankedBySpeaker[
                                speakerId, default: []
                            ].filter {
                                foldByOccurrenceId[$0.id] != fold
                            }
                        let start =
                            auditPass
                            * configuration
                                .anchorCountPerIdentityPerFold
                        let end =
                            start
                            + configuration
                                .anchorCountPerIdentityPerFold
                        guard candidates.count >= end else {
                            throw MilkTranscribeError.speakerAnalysisFailed(
                                "anchored context 缺少兩組不重疊 anchors：\(speakerId)")
                        }
                        for occurrence in candidates[start..<end] {
                            let duration =
                                occurrence.end - occurrence.start
                            let montage = MossSourceInterval(
                                start: cursor,
                                end: cursor + duration)
                            anchorItems.append(
                                MossIdentityMontageItem(
                                    id:
                                        "\(planId)-anchor-\(anchorItems.count)",
                                    role: .anchor,
                                    expectedIdentityId: speakerId,
                                    occurrenceId: occurrence.id,
                                    source: MossSourceInterval(
                                        start: occurrence.start,
                                        end: occurrence.end),
                                    montage: montage))
                            cursor =
                                montage.end
                                + configuration
                                    .montageSilenceSeconds
                        }
                    }
                    let conversationMontage = MossSourceInterval(
                        start: cursor,
                        end:
                            cursor + window.context.end
                            - window.context.start)
                    guard conversationMontage.end
                        <= configuration
                            .anchoredContextMaxSourceSeconds
                    else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "anchored context 超出 MOSS context 容量")
                    }
                    let anchorIds = Set(
                        anchorItems.map(\.occurrenceId))
                    guard targets.allSatisfy({
                        !anchorIds.contains($0.id)
                    }) else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "anchored context target 不可成為自己的 anchor")
                    }
                    plans.append(
                        MossAnchoredContextPlan(
                            id: planId,
                            sourceWindow: window,
                            foldIndex: fold,
                            auditPassIndex: auditPass,
                            anchorItems: anchorItems,
                            targetOccurrences: targets,
                            conversationMontage:
                                conversationMontage))
                }
            }
        }
        try validateCoverage(
            plans: plans,
            canonicalOccurrences: canonicalOccurrences)
        return plans.sorted { $0.id < $1.id }
    }

    private func validateCoverage(
        plans: [MossAnchoredContextPlan],
        canonicalOccurrences: [MossWindowSegmentOccurrence]
    ) throws {
        let targetObservations = Dictionary(
            grouping: plans.flatMap { plan in
                plan.targetOccurrences.map {
                    (
                        occurrenceId: $0.id,
                        windowIndex: plan.sourceWindow.index,
                        auditPassIndex: plan.auditPassIndex
                    )
                }
            },
            by: \.occurrenceId)
        guard Set(targetObservations.keys)
            == Set(canonicalOccurrences.map(\.id))
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context 未覆蓋全部 canonical occurrences")
        }
        for observations in targetObservations.values {
            let byWindow = Dictionary(
                grouping: observations, by: \.windowIndex)
            guard byWindow.values.allSatisfy({
                $0.count == configuration.globalAuditPasses
                    && Set($0.map(\.auditPassIndex)) == [0, 1]
            }) else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchored context 每個 source context 必須有兩個 passes")
            }
        }
        for fold in 0..<configuration.heldOutAuditFolds {
            let passZero = Set(
                plans.filter {
                    $0.foldIndex == fold
                        && $0.auditPassIndex == 0
                }.flatMap(\.anchorItems)
                    .map(\.occurrenceId))
            let passOne = Set(
                plans.filter {
                    $0.foldIndex == fold
                        && $0.auditPassIndex == 1
                }.flatMap(\.anchorItems)
                    .map(\.occurrenceId))
            guard !passZero.isEmpty,
                !passOne.isEmpty,
                passZero.isDisjoint(with: passOne)
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchored context anchor banks 必須不重疊")
            }
        }
    }

    private func rank(
        _ left: MossWindowSegmentOccurrence,
        before right: MossWindowSegmentOccurrence,
        windowByIndex: [Int: MossContextWindow]
    ) -> Bool {
        let leftDuration = left.end - left.start
        let rightDuration = right.end - right.start
        if leftDuration != rightDuration {
            return leftDuration > rightDuration
        }
        let leftContext =
            windowByIndex[left.windowIndex]!.context
        let rightContext =
            windowByIndex[right.windowIndex]!.context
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

/// Resolves source-preserving path observations only when both anchor banks and every
/// observing long context agree.
public struct MossAnchoredContextInterpreter: Sendable {
    public init() {}

    public func interpret(
        canonicalOccurrenceIds: Set<String>,
        preliminarySpeakerIdByOccurrence: [String: String],
        transcripts: [MossAnchoredContextTranscript]
    ) throws -> MossAnchoredContextPathResult {
        struct IdentityPair: Hashable {
            var left: String
            var right: String

            init(_ first: String, _ second: String) {
                left = min(first, second)
                right = max(first, second)
            }
        }

        var labelByPathByTranscriptId:
            [String: [String: String]] = [:]
        var relationObservations:
            [IdentityPair:
                [MossAnchorIdentityRelationObservation]] = [:]
        for transcript in transcripts.sorted(by: { $0.id < $1.id }) {
            let labels = try anchorLabelByPath(transcript)
            labelByPathByTranscriptId[transcript.id] = labels
            let paths = labels.keys.sorted()
            for leftIndex in paths.indices {
                for rightIndex in paths.indices
                where rightIndex > leftIndex
                {
                    let left = paths[leftIndex]
                    let right = paths[rightIndex]
                    relationObservations[
                        IdentityPair(left, right),
                        default: []
                    ].append(
                        MossAnchorIdentityRelationObservation(
                            montageId: transcript.id,
                            supportsSameIdentity:
                                labels[left] == labels[right]))
                }
            }
        }
        let relationAudits = relationObservations.map {
            pair, observations in
            let values = Set(
                observations.map(\.supportsSameIdentity))
            let disposition:
                MossAnchorIdentityRelationDisposition
            if values == [true] {
                disposition = .unanimousSame
            } else if values == [false] {
                disposition = .unanimousDifferent
            } else {
                disposition = .unstable
            }
            return MossAnchorIdentityRelationAudit(
                id:
                    "anchored-relation-\(pair.left)-\(pair.right)",
                leftIdentityId: pair.left,
                rightIdentityId: pair.right,
                observations: observations.sorted {
                    $0.montageId < $1.montageId
                },
                disposition: disposition)
        }.sorted { $0.id < $1.id }
        let relationByPair = Dictionary(
            uniqueKeysWithValues: relationAudits.map {
                (
                    IdentityPair(
                        $0.leftIdentityId,
                        $0.rightIdentityId),
                    $0
                )
            })

        var observationsByOccurrence:
            [String: [MossAnchoredContextPathObservation]] = [:]
        for transcript in transcripts.sorted(by: { $0.id < $1.id }) {
            guard
                let labelByPath =
                    labelByPathByTranscriptId[transcript.id]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchored context 缺少 anchor mapping")
            }
            let expectedPaths = Set(
                transcript.anchorItems.compactMap(
                    \.expectedIdentityId))
            let rosterIsComplete =
                Set(labelByPath.keys) == expectedPaths
            var pathsByLabel: [String: Set<String>] = [:]
            for (speakerId, label) in labelByPath {
                pathsByLabel[label, default: []].insert(
                    speakerId)
            }
            for target in transcript.targetOccurrences {
                let label =
                    transcript
                    .localLabelByTargetOccurrenceId[target.id]
                let candidates =
                    rosterIsComplete
                    ? label.map {
                        pathsByLabel[$0, default: []]
                    } ?? []
                    : []
                observationsByOccurrence[
                    target.id, default: []
                ].append(
                    MossAnchoredContextPathObservation(
                        transcriptId: transcript.id,
                        sourceWindowIndex:
                            transcript.sourceWindow.index,
                        auditPassIndex:
                            transcript.auditPassIndex,
                        montageLabel: label,
                        candidateSpeakerIds:
                            candidates.sorted()))
            }
        }
        guard Set(observationsByOccurrence.keys)
            == canonicalOccurrenceIds
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context observations 未覆蓋 canonical occurrences")
        }

        var audits: [MossAnchoredContextPathAudit] = []
        var resolvedByOccurrence: [String: String] = [:]
        for occurrenceId in canonicalOccurrenceIds.sorted() {
            guard
                let claimed =
                    preliminarySpeakerIdByOccurrence[
                        occurrenceId]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchored context target 缺少 preliminary path")
            }
            let observations =
                observationsByOccurrence[
                    occurrenceId, default: []
                ].sorted {
                    (
                        $0.sourceWindowIndex,
                        $0.auditPassIndex,
                        $0.transcriptId
                    ) < (
                        $1.sourceWindowIndex,
                        $1.auditPassIndex,
                        $1.transcriptId
                    )
                }
            let byWindow = Dictionary(
                grouping: observations,
                by: \.sourceWindowIndex)
            var contextCandidates: [String] = []
            var allContextsResolved = true
            for windowIndex in byWindow.keys.sorted() {
                let contextObservations =
                    byWindow[windowIndex]!
                guard contextObservations.count == 2,
                    Set(
                        contextObservations.map(
                            \.auditPassIndex)
                    ) == [0, 1],
                    contextObservations.allSatisfy({
                        $0.candidateSpeakerIds.count == 1
                    }),
                    Set(
                        contextObservations.compactMap {
                            $0.candidateSpeakerIds.first
                        }
                    ).count == 1,
                    let candidate =
                        contextObservations.first?
                        .candidateSpeakerIds.first
                else {
                    allContextsResolved = false
                    continue
                }
                contextCandidates.append(candidate)
            }
            let unanimousCandidate: String?
            if allContextsResolved,
                contextCandidates.count == byWindow.count,
                Set(contextCandidates).count == 1
            {
                unanimousCandidate = contextCandidates.first
            } else {
                unanimousCandidate = nil
            }
            let accepted: String?
            if let unanimousCandidate,
                unanimousCandidate == claimed
            {
                accepted = claimed
            } else if let unanimousCandidate,
                relationByPair[
                    IdentityPair(claimed, unanimousCandidate)
                ]?.disposition == .unanimousDifferent
            {
                accepted = unanimousCandidate
            } else {
                accepted = nil
            }
            let resolved = accepted ?? claimed
            let disposition:
                MossOccurrencePurityDisposition
            if accepted == claimed {
                disposition = .inlier
            } else if accepted != nil {
                disposition = .globalPathReassigned
            } else {
                disposition = .ambiguousPathDeferred
            }
            resolvedByOccurrence[occurrenceId] = resolved
            audits.append(
                MossAnchoredContextPathAudit(
                    occurrenceId: occurrenceId,
                    claimedSpeakerId: claimed,
                    resolvedSpeakerId: resolved,
                    disposition: disposition,
                    observations: observations))
        }
        return MossAnchoredContextPathResult(
            audits: audits,
            resolvedSpeakerIdByOccurrence:
                resolvedByOccurrence,
            anchorRelationAudits: relationAudits,
            transcripts: transcripts.sorted { $0.id < $1.id })
    }

    private func anchorLabelByPath(
        _ transcript: MossAnchoredContextTranscript
    ) throws -> [String: String] {
        var counts: [String: [String: Int]] = [:]
        for anchor in transcript.anchorItems {
            guard
                let speakerId = anchor.expectedIdentityId,
                let label =
                    transcript
                    .localLabelByAnchorItemId[anchor.id]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchored context anchor provenance 不完整")
            }
            counts[speakerId, default: [:]][
                label, default: 0
            ] += 1
        }
        var result: [String: String] = [:]
        for (speakerId, labelCounts) in counts {
            let ranked = labelCounts.sorted {
                if $0.value != $1.value {
                    return $0.value > $1.value
                }
                return $0.key < $1.key
            }
            guard let winner = ranked.first,
                ranked.count == 1
                    || winner.value > ranked[1].value
            else {
                continue
            }
            result[speakerId] = winner.key
        }
        return result
    }
}
