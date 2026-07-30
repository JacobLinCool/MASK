import Foundation

/// Plans independent forward and backward roster montages over preliminary path
/// components. The two traversals select disjoint temporal halves whenever possible.
public struct MossPathIdentityMontagePlanner: Sendable {
    public let configuration: MossSpeakerPathConfiguration

    public init(configuration: MossSpeakerPathConfiguration = .init()) {
        self.configuration = configuration
    }

    public func plan(
        problem: MossSpeakerPathProblem,
        preliminaryResolution: MossSpeakerPathResolution
    ) throws -> [MossIdentityMontagePlan] {
        try configuration.validate()
        let occurrenceById = Dictionary(
            uniqueKeysWithValues: problem.occurrences.map { ($0.id, $0) })
        guard occurrenceById.count == problem.occurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "path identity montage occurrence ID 重複")
        }

        return try [
            makePlan(
                purpose: .forwardPath,
                paths: preliminaryResolution.paths,
                occurrenceById: occurrenceById),
            makePlan(
                purpose: .backwardPath,
                paths: preliminaryResolution.paths,
                occurrenceById: occurrenceById),
        ]
    }

    public func planRepairs(
        problem: MossSpeakerPathProblem,
        preliminaryResolution: MossSpeakerPathResolution,
        unresolvedPairs: [MossSpeakerPathPair],
        excluding montageTranscripts: [MossIdentityMontageTranscript]
    ) throws -> [MossIdentityMontagePlan] {
        let occurrenceById = Dictionary(
            uniqueKeysWithValues: problem.occurrences.map { ($0.id, $0) })
        let pathById = Dictionary(
            uniqueKeysWithValues: preliminaryResolution.paths.map {
                ($0.speakerId, $0)
            })
        let excluded = Set(
            montageTranscripts.flatMap(\.items).map(\.occurrenceId))
        return try unresolvedPairs.sorted().compactMap {
            pair -> MossIdentityMontagePlan? in
            guard let leftPath = pathById[pair.leftSpeakerId],
                let rightPath = pathById[pair.rightSpeakerId]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "repair pair 引用了不存在的 preliminary path")
            }
            let planId =
                "path-repair-\(pair.leftSpeakerId)-\(pair.rightSpeakerId)"
            var cursor = 0.0
            var items: [MossIdentityMontageItem] = []
            for path in [leftPath, rightPath] {
                let candidates = path.anchorOccurrenceIds.compactMap {
                    occurrenceById[$0]
                }.filter {
                    !excluded.contains($0.id)
                }.sorted {
                    let leftDuration = $0.end - $0.start
                    let rightDuration = $1.end - $1.start
                    if leftDuration != rightDuration {
                        return leftDuration > rightDuration
                    }
                    return $0.id < $1.id
                }
                guard !candidates.isEmpty else {
                    // Reusing a forward/backward anchor would not be independent
                    // evidence. Leave this pair unresolved and therefore separate.
                    return nil
                }
                for occurrence in candidates.prefix(
                    configuration.anchorCountPerIdentityPerFold)
                {
                    let duration = occurrence.end - occurrence.start
                    let montage = MossSourceInterval(
                        start: cursor,
                        end: cursor + duration)
                    items.append(
                        MossIdentityMontageItem(
                            id: "\(planId)-item\(items.count)",
                            role: .anchor,
                            expectedIdentityId: path.speakerId,
                            occurrenceId: occurrence.id,
                            source: MossSourceInterval(
                                start: occurrence.start,
                                end: occurrence.end),
                            montage: montage))
                    cursor = montage.end + configuration.montageSilenceSeconds
                }
            }
            let montageSeconds = items.reduce(0.0) {
                $0 + $1.source.end - $1.source.start
                    + configuration.montageSilenceSeconds
            }
            guard montageSeconds
                <= configuration.maxMontageSourceSeconds
                    + configuration.montageSilenceSeconds
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "targeted repair 超出 MOSS montage 容量")
            }
            return MossIdentityMontagePlan(
                id: planId,
                purpose: .disagreementRepair,
                foldIndex: nil,
                items: items)
        }
    }

    private func makePlan(
        purpose: MossIdentityMontagePurpose,
        paths: [MossSpeakerPath],
        occurrenceById: [String: MossWindowSegmentOccurrence]
    ) throws -> MossIdentityMontagePlan {
        let planId =
            purpose == .forwardPath
            ? "path-identity-forward" : "path-identity-backward"
        var selected: [(speakerId: String, occurrence: MossWindowSegmentOccurrence)] = []
        for path in paths.sorted(by: { $0.speakerId < $1.speakerId }) {
            let occurrences = path.anchorOccurrenceIds.compactMap {
                occurrenceById[$0]
            }.sorted {
                ($0.start, $0.end, $0.id) < ($1.start, $1.end, $1.id)
            }
            guard !occurrences.isEmpty else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "preliminary speaker path 沒有 source anchor")
            }
            let halfCount = max(1, (occurrences.count + 1) / 2)
            let temporalHalf: ArraySlice<MossWindowSegmentOccurrence>
            if purpose == .forwardPath {
                temporalHalf = occurrences.prefix(halfCount)
            } else {
                temporalHalf = occurrences.suffix(halfCount)
            }
            let ranked = temporalHalf.sorted {
                let leftDuration = $0.end - $0.start
                let rightDuration = $1.end - $1.start
                if leftDuration != rightDuration {
                    return leftDuration > rightDuration
                }
                return $0.id < $1.id
            }
            selected.append(
                contentsOf: ranked
                    .prefix(configuration.anchorCountPerIdentityPerFold)
                    .map { (path.speakerId, $0) })
        }
        let montageSeconds = selected.reduce(0.0) {
            $0 + $1.occurrence.end - $1.occurrence.start
                + configuration.montageSilenceSeconds
        }
        guard montageSeconds
            <= configuration.maxMontageSourceSeconds
                + configuration.montageSilenceSeconds
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "path identity roster 超出 MOSS montage 容量")
        }

        var cursor = 0.0
        var items: [MossIdentityMontageItem] = []
        for entry in selected {
            let duration = entry.occurrence.end - entry.occurrence.start
            let montage = MossSourceInterval(
                start: cursor,
                end: cursor + duration)
            items.append(
                MossIdentityMontageItem(
                    id: "\(planId)-item\(items.count)",
                    role: .anchor,
                    expectedIdentityId: entry.speakerId,
                    occurrenceId: entry.occurrence.id,
                    source: MossSourceInterval(
                        start: entry.occurrence.start,
                        end: entry.occurrence.end),
                    montage: montage))
            cursor = montage.end + configuration.montageSilenceSeconds
        }
        return MossIdentityMontagePlan(
            id: planId,
            purpose: purpose,
            foldIndex: nil,
            items: items)
    }
}

/// Requires forward/backward categorical agreement before emitting either an identity
/// join or a hard cannot-link. Directional disagreement remains explicit for a targeted
/// repair montage.
public struct MossPathIdentityMontageInterpreter: Sendable {
    public init() {}

    public func interpret(
        problem: MossSpeakerPathProblem,
        preliminaryResolution: MossSpeakerPathResolution,
        montageTranscripts: [MossIdentityMontageTranscript]
    ) throws -> MossPathIdentityInterpretation {
        guard let forward = montageTranscripts.first(where: {
            $0.purpose == .forwardPath
        }), let backward = montageTranscripts.first(where: {
            $0.purpose == .backwardPath
        }), montageTranscripts.count == 2
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "path identity 必須同時具備 forward 與 backward montage")
        }
        let forwardLabels = try dominantLabelByPath(forward)
        let backwardLabels = try dominantLabelByPath(backward)
        let pathIds = preliminaryResolution.paths.map(\.speakerId).sorted()
        guard Set(forwardLabels.keys).isSubset(of: Set(pathIds)),
            Set(backwardLabels.keys).isSubset(of: Set(pathIds))
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "path identity montage 包含不存在的 preliminary path")
        }

        let trackletByOccurrenceId = Dictionary(
            uniqueKeysWithValues: problem.tracklets.flatMap { tracklet in
                tracklet.occurrenceIds.map { ($0, tracklet.id) }
            })
        var witnesses: [MossSpeakerPathWitness] = []
        var unresolved: [MossSpeakerPathPair] = []
        for leftIndex in pathIds.indices {
            for rightIndex in pathIds.indices where rightIndex > leftIndex {
                let leftPath = pathIds[leftIndex]
                let rightPath = pathIds[rightIndex]
                guard let forwardLeftLabel = forwardLabels[leftPath],
                    let forwardRightLabel = forwardLabels[rightPath],
                    let backwardLeftLabel = backwardLabels[leftPath],
                    let backwardRightLabel = backwardLabels[rightPath]
                else {
                    // Missing categorical output is absence of evidence, not a
                    // same/different judgment. The paths remain separate.
                    continue
                }
                let forwardSame =
                    forwardLeftLabel == forwardRightLabel
                let backwardSame =
                    backwardLeftLabel == backwardRightLabel
                let pair = MossSpeakerPathPair(
                    leftSpeakerId: leftPath,
                    rightSpeakerId: rightPath)
                guard forwardSame == backwardSame else {
                    unresolved.append(pair)
                    continue
                }

                let forwardItems = items(
                    in: forward,
                    pathIds: [leftPath, rightPath])
                let backwardItems = items(
                    in: backward,
                    pathIds: [leftPath, rightPath])
                guard let forwardLeft = representativeTracklet(
                    pathId: leftPath,
                    transcript: forward,
                    trackletByOccurrenceId: trackletByOccurrenceId),
                    let forwardRight = representativeTracklet(
                        pathId: rightPath,
                        transcript: forward,
                        trackletByOccurrenceId: trackletByOccurrenceId),
                    let backwardLeft = representativeTracklet(
                        pathId: leftPath,
                        transcript: backward,
                        trackletByOccurrenceId: trackletByOccurrenceId),
                    let backwardRight = representativeTracklet(
                        pathId: rightPath,
                        transcript: backward,
                        trackletByOccurrenceId: trackletByOccurrenceId)
                else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "path identity montage 缺少 tracklet provenance")
                }

                if forwardSame {
                    witnesses.append(
                        witness(
                            id: "forward-\(leftPath)-\(rightPath)",
                            kind: .forwardIdentityMontage,
                            left: forwardLeft,
                            right: forwardRight,
                            items: forwardItems,
                            supportsSameIdentity: true))
                    witnesses.append(
                        witness(
                            id: "backward-\(leftPath)-\(rightPath)",
                            kind: .backwardIdentityMontage,
                            left: backwardLeft,
                            right: backwardRight,
                            items: backwardItems,
                            supportsSameIdentity: true))
                } else {
                    witnesses.append(
                        witness(
                            id: "bidirectional-cannot-\(leftPath)-\(rightPath)",
                            kind: .bidirectionalCannotLink,
                            left: forwardLeft,
                            right: forwardRight,
                            items: forwardItems + backwardItems,
                            supportsSameIdentity: false))
                }
            }
        }
        return MossPathIdentityInterpretation(
            witnesses: witnesses.sorted { $0.id < $1.id },
            unresolvedPathPairs: unresolved.sorted(),
            montageTranscripts: montageTranscripts.sorted { $0.id < $1.id })
    }

    public func interpretRepairs(
        problem: MossSpeakerPathProblem,
        montageTranscripts: [MossIdentityMontageTranscript]
    ) throws -> [MossSpeakerPathWitness] {
        let trackletByOccurrenceId = Dictionary(
            uniqueKeysWithValues: problem.tracklets.flatMap { tracklet in
                tracklet.occurrenceIds.map { ($0, tracklet.id) }
            })
        return try montageTranscripts.sorted {
            $0.id < $1.id
        }.compactMap { transcript -> MossSpeakerPathWitness? in
            guard transcript.purpose == .disagreementRepair else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "repair interpreter 收到非 repair montage")
            }
            let labels = try dominantLabelByPath(transcript)
            let pathIds = labels.keys.sorted()
            guard pathIds.count == 2 else {
                // A one-sided repair observation cannot support either identity
                // relation. Preserve separation by emitting no witness.
                return nil
            }
            guard
                let left = representativeTracklet(
                    pathId: pathIds[0],
                    transcript: transcript,
                    trackletByOccurrenceId: trackletByOccurrenceId),
                let right = representativeTracklet(
                    pathId: pathIds[1],
                    transcript: transcript,
                    trackletByOccurrenceId: trackletByOccurrenceId)
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "targeted repair 缺少 observed tracklet provenance")
            }
            return witness(
                id: "repair-\(pathIds[0])-\(pathIds[1])",
                kind: .repairMontage,
                left: left,
                right: right,
                items: transcript.items,
                supportsSameIdentity:
                    labels[pathIds[0]] == labels[pathIds[1]])
        }
    }

    private func dominantLabelByPath(
        _ transcript: MossIdentityMontageTranscript
    ) throws -> [String: String] {
        var countsByPath: [String: [String: Int]] = [:]
        for item in transcript.items {
            guard let pathId = item.expectedIdentityId else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "path identity item 缺少 path")
            }
            guard let label = transcript.localLabelByItemId[item.id]
            else { continue }
            countsByPath[pathId, default: [:]][label, default: 0] += 1
        }
        var result: [String: String] = [:]
        for (pathId, counts) in countsByPath {
            let ranked = counts.sorted {
                if $0.value != $1.value { return $0.value > $1.value }
                return $0.key < $1.key
            }
            guard let winner = ranked.first,
                ranked.count == 1 || winner.value > ranked[1].value
            else { continue }
            result[pathId] = winner.key
        }
        return result
    }

    private func items(
        in transcript: MossIdentityMontageTranscript,
        pathIds: Set<String>
    ) -> [MossIdentityMontageItem] {
        transcript.items.filter {
            guard let identity = $0.expectedIdentityId else { return false }
            return pathIds.contains(identity)
        }
    }

    private func representativeTracklet(
        pathId: String,
        transcript: MossIdentityMontageTranscript,
        trackletByOccurrenceId: [String: MossSpeakerTrackletID]
    ) -> MossSpeakerTrackletID? {
        transcript.items.first {
            $0.expectedIdentityId == pathId
                && transcript.localLabelByItemId[$0.id] != nil
        }.flatMap {
            trackletByOccurrenceId[$0.occurrenceId]
        }
    }

    private func witness(
        id: String,
        kind: MossSpeakerPathWitnessKind,
        left: MossSpeakerTrackletID,
        right: MossSpeakerTrackletID,
        items: [MossIdentityMontageItem],
        supportsSameIdentity: Bool
    ) -> MossSpeakerPathWitness {
        MossSpeakerPathWitness(
            id: id,
            kind: kind,
            left: left,
            right: right,
            supportsSameIdentity: supportsSameIdentity,
            sourceSeconds: items.reduce(0) {
                $0 + $1.source.end - $1.source.start
            },
            sourceOccurrenceIds: items.map(\.occurrenceId).sorted())
    }
}
