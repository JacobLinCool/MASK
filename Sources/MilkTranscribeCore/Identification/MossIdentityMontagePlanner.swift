import Foundation

/// Produces two-fold leave-one-out montage layouts without inspecting audio or
/// reference labels.
public struct MossIdentityMontagePlanner: Sendable {
    public let configuration: MossSpeakerPathConfiguration

    public init(configuration: MossSpeakerPathConfiguration = .init()) {
        self.configuration = configuration
    }

    public func planLocalPurity(
        windowTranscript: MossWindowTranscript
    ) throws -> [MossIdentityMontagePlan] {
        try configuration.validate()
        let occurrences = windowTranscript.occurrences.sorted(by: occurrenceOrder)
        guard Set(occurrences.map(\.id)).count == occurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed("local purity occurrence ID 重複")
        }
        guard occurrences.allSatisfy({
            $0.windowIndex == windowTranscript.window.index
                && $0.start.isFinite && $0.end.isFinite
                && $0.start >= windowTranscript.window.context.start
                && $0.start < $0.end
                && $0.end <= windowTranscript.window.context.end
        }) else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "local purity occurrence 超出來源 window")
        }
        guard !occurrences.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed("MOSS window 沒有可稽核 occurrence")
        }

        let groups = Dictionary(grouping: occurrences, by: \.localSpeakerLabel)
        let rankedByIdentity: [String: [MossWindowSegmentOccurrence]] = Dictionary(
            uniqueKeysWithValues: groups.map { label, members in
                (
                    Self.identityId(
                        windowIndex: windowTranscript.window.index,
                        localLabel: label),
                    members.sorted {
                        rank(
                            $0,
                            before: $1,
                            context: windowTranscript.window.context)
                    }
                )
            })
        let identityByOccurrenceId: [String: String] = Dictionary(
            uniqueKeysWithValues: rankedByIdentity.flatMap { entry in
                entry.value.map { ($0.id, entry.key) }
            })
        let occurrenceById = Dictionary(
            uniqueKeysWithValues: occurrences.map { ($0.id, $0) })
        let sourceContextByOccurrenceId =
            try MossConversationContextPlanner.contextsByOccurrenceId(
                windows: [windowTranscript.window],
                occurrences: occurrences)

        var foldByOccurrenceId: [String: Int] = [:]
        for members in rankedByIdentity.values {
            for (rankIndex, occurrence) in members.enumerated() {
                foldByOccurrenceId[occurrence.id] =
                    rankIndex % configuration.heldOutAuditFolds
            }
        }

        var plans: [MossIdentityMontagePlan] = []
        for fold in 0..<configuration.heldOutAuditFolds {
            let targetIds = occurrences
                .filter { foldByOccurrenceId[$0.id] == fold }
                .map(\.id)
            guard !targetIds.isEmpty else { continue }

            let anchorIds = rankedByIdentity.keys.sorted().flatMap { identity in
                rankedByIdentity[identity, default: []]
                    .filter { foldByOccurrenceId[$0.id] != fold }
                    .prefix(configuration.anchorCountPerIdentityPerFold)
                    .map { $0.id }
            }
            let anchorMontageSeconds = anchorIds.reduce(0.0) {
                guard let occurrence = occurrenceById[$1] else {
                    return $0
                }
                return $0 + occurrence.end - occurrence.start
                    + configuration.montageSilenceSeconds
            }
            guard anchorMontageSeconds
                < configuration.maxMontageSourceSeconds
                    + configuration.montageSilenceSeconds
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "identity anchor roster 超出單一 MOSS montage 容量")
            }

            let targetBatches = try batches(
                targetIds: targetIds,
                occurrenceById: occurrenceById,
                sourceContextByOccurrenceId: sourceContextByOccurrenceId,
                reservedMontageSeconds: anchorMontageSeconds)
            for (batchIndex, batch) in targetBatches.enumerated() {
                let planId =
                    "local-purity-w\(windowTranscript.window.index)-f\(fold)-b\(batchIndex)"
                var cursor = 0.0
                var items: [MossIdentityMontageItem] = []

                for anchorId in anchorIds {
                    guard let occurrence = occurrenceById[anchorId],
                        let identity = identityByOccurrenceId[anchorId]
                    else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "identity montage anchor provenance 不完整")
                    }
                    items.append(
                        item(
                            montageId: planId,
                            sequence: items.count,
                            role: .anchor,
                            expectedIdentityId: identity,
                            occurrence: occurrence,
                            sourceContext: MossSourceInterval(
                                start: occurrence.start,
                                end: occurrence.end),
                            cursor: &cursor))
                }
                for targetId in batch {
                    guard let occurrence = occurrenceById[targetId],
                        let identity = identityByOccurrenceId[targetId]
                    else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "identity montage target provenance 不完整")
                    }
                    items.append(
                        item(
                            montageId: planId,
                            sequence: items.count,
                            role: .heldOutOccurrence,
                            expectedIdentityId: identity,
                            occurrence: occurrence,
                            sourceContext: sourceContextByOccurrenceId[targetId]!,
                            cursor: &cursor))
                }
                try validateLeaveOneOut(items: items)
                plans.append(
                    MossIdentityMontagePlan(
                        id: planId,
                        purpose: .localPurity,
                        foldIndex: fold,
                        items: items))
            }
        }
        let plannedTargets = plans.flatMap(\.items)
            .filter { $0.role == .heldOutOccurrence }
            .map(\.occurrenceId)
        guard plannedTargets.count == occurrences.count,
            Set(plannedTargets) == Set(occurrences.map(\.id))
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 occurrence 必須恰好出現在一個 held-out montage fold")
        }
        return plans
    }

    public static func identityId(windowIndex: Int, localLabel: String) -> String {
        "window:\(windowIndex):label:\(localLabel)"
    }

    public static func parseIdentityId(
        _ identityId: String
    ) -> (windowIndex: Int, localLabel: String)? {
        let prefix = "window:"
        guard identityId.hasPrefix(prefix),
            let labelRange = identityId.range(of: ":label:")
        else { return nil }
        let windowStart = identityId.index(
            identityId.startIndex, offsetBy: prefix.count)
        let windowText = identityId[windowStart..<labelRange.lowerBound]
        guard let windowIndex = Int(windowText) else { return nil }
        return (windowIndex, String(identityId[labelRange.upperBound...]))
    }

    private func batches(
        targetIds: [String],
        occurrenceById: [String: MossWindowSegmentOccurrence],
        sourceContextByOccurrenceId: [String: MossSourceInterval],
        reservedMontageSeconds: Double
    ) throws -> [[String]] {
        var result: [[String]] = []
        var current: [String] = []
        var used = reservedMontageSeconds
        let maximumWithTrailingSeparator =
            configuration.maxMontageSourceSeconds
            + configuration.montageSilenceSeconds
        for targetId in targetIds {
            guard occurrenceById[targetId] != nil else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "找不到 montage target occurrence \(targetId)")
            }
            guard let sourceContext = sourceContextByOccurrenceId[targetId] else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "找不到 montage target source context \(targetId)")
            }
            let seconds =
                sourceContext.end - sourceContext.start
                + configuration.montageSilenceSeconds
            guard reservedMontageSeconds + seconds
                <= maximumWithTrailingSeparator
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "單一 occurrence 無法放入 identity montage")
            }
            if !current.isEmpty,
                used + seconds > maximumWithTrailingSeparator
            {
                result.append(current)
                current = []
                used = reservedMontageSeconds
            }
            current.append(targetId)
            used += seconds
        }
        if !current.isEmpty { result.append(current) }
        return result
    }

    private func item(
        montageId: String,
        sequence: Int,
        role: MossIdentityMontageItemRole,
        expectedIdentityId: String,
        occurrence: MossWindowSegmentOccurrence,
        sourceContext: MossSourceInterval,
        cursor: inout Double
    ) -> MossIdentityMontageItem {
        let contextDuration = sourceContext.end - sourceContext.start
        let contextMontage = MossSourceInterval(
            start: cursor,
            end: cursor + contextDuration)
        let observationMontage = MossSourceInterval(
            start: cursor + occurrence.start - sourceContext.start,
            end: cursor + occurrence.end - sourceContext.start)
        let montage = MossSourceInterval(
            start: contextMontage.start,
            end: contextMontage.end)
        cursor += contextDuration + configuration.montageSilenceSeconds
        let result = MossIdentityMontageItem(
            id: "\(montageId)-item\(sequence)",
            role: role,
            expectedIdentityId: expectedIdentityId,
            occurrenceId: occurrence.id,
            source: MossSourceInterval(
                start: occurrence.start,
                end: occurrence.end),
            sourceContext: sourceContext,
            montage: montage,
            montageCopies: [observationMontage],
            montageContextCopies: [contextMontage])
        return result
    }

    private func validateLeaveOneOut(
        items: [MossIdentityMontageItem]
    ) throws {
        let targets = items.filter { $0.role == .heldOutOccurrence }
        let anchors = items.filter { $0.role == .anchor }
        for target in targets {
            guard !anchors.contains(where: {
                $0.occurrenceId == target.occurrenceId
            }) else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "held-out occurrence 不可成為自己的 anchor")
            }
        }
    }

    private func rank(
        _ left: MossWindowSegmentOccurrence,
        before right: MossWindowSegmentOccurrence,
        context: MossSourceInterval
    ) -> Bool {
        let leftDuration = left.end - left.start
        let rightDuration = right.end - right.start
        if leftDuration != rightDuration { return leftDuration > rightDuration }
        let leftEdgeDistance = min(
            left.start - context.start,
            context.end - left.end)
        let rightEdgeDistance = min(
            right.start - context.start,
            context.end - right.end)
        if leftEdgeDistance != rightEdgeDistance {
            return leftEdgeDistance > rightEdgeDistance
        }
        return left.id < right.id
    }

    private func occurrenceOrder(
        _ left: MossWindowSegmentOccurrence,
        _ right: MossWindowSegmentOccurrence
    ) -> Bool {
        (left.start, left.end, left.localSpeakerLabel, left.id)
            < (right.start, right.end, right.localSpeakerLabel, right.id)
    }
}
