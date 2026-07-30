import Foundation

/// Resolves the ordered categorical witness graph into recording-global speaker paths.
///
/// This is not distance clustering: only exact same-source assignments and categorical
/// MOSS montage relations can join two nodes. Hard cannot-links are installed before
/// any path edge is consumed. Conflicting lower-priority witnesses are retained in the
/// problem and counted in diagnostics.
public struct MossSpeakerPathConstraintSolver: MossSpeakerPathSolving, Sendable {
    public init() {}

    public func solve(
        _ problem: MossSpeakerPathProblem
    ) throws -> MossSpeakerPathResolution {
        let tracklets = problem.tracklets.sorted { $0.id < $1.id }
        guard Set(tracklets.map(\.id)).count == tracklets.count else {
            throw MilkTranscribeError.speakerAnalysisFailed("speaker-path tracklet ID 重複")
        }
        guard !tracklets.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed("speaker-path problem 沒有 tracklet")
        }
        let indexByTracklet = Dictionary(
            uniqueKeysWithValues: tracklets.enumerated().map { ($1.id, $0) })
        let occurrenceById = Dictionary(
            uniqueKeysWithValues: problem.occurrences.map { ($0.id, $0) })
        try validateExhaustiveAssignments(
            problem: problem,
            occurrenceById: occurrenceById,
            indexByTracklet: indexByTracklet)

        var disjointSet = MossPathDisjointSet(count: tracklets.count)
        let hardCannotLinks = try normalizedCannotLinks(
            problem: problem,
            indexByTracklet: indexByTracklet)

        let positiveWitnesses = problem.witnesses
            .filter(\.supportsSameIdentity)
            .sorted(by: witnessOrder)
        var conflictingWitnessCount = 0
        for witness in positiveWitnesses {
            guard let left = indexByTracklet[witness.left],
                let right = indexByTracklet[witness.right]
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "speaker-path witness 引用了不存在的 tracklet")
            }
            let leftRoot = disjointSet.find(left)
            let rightRoot = disjointSet.find(right)
            guard leftRoot != rightRoot else { continue }
            if mergeWouldViolateCannotLink(
                leftRoot: leftRoot,
                rightRoot: rightRoot,
                cannotLinks: hardCannotLinks,
                disjointSet: &disjointSet)
            {
                conflictingWitnessCount += 1
                continue
            }
            disjointSet.union(leftRoot, rightRoot)
        }

        for (left, right) in hardCannotLinks {
            guard disjointSet.find(left) != disjointSet.find(right) else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "speaker-path 無法滿足 categorical cannot-link")
            }
        }

        var memberIndicesByRoot: [Int: [Int]] = [:]
        for index in tracklets.indices {
            memberIndicesByRoot[disjointSet.find(index), default: []].append(index)
        }
        let orderedComponents = memberIndicesByRoot.values.sorted {
            componentOrder(
                $0,
                before: $1,
                tracklets: tracklets,
                occurrenceById: occurrenceById)
        }

        var paths: [MossSpeakerPath] = []
        var speakerIdByTracklet: [MossSpeakerTrackletID: String] = [:]
        var speakerIdByOccurrence: [String: String] = [:]
        for (pathIndex, component) in orderedComponents.enumerated() {
            let speakerId = String(format: "speaker-%03d", pathIndex + 1)
            let componentTracklets = component.map { tracklets[$0] }.sorted {
                trackletOrder(
                    $0,
                    before: $1,
                    occurrenceById: occurrenceById)
            }
            let occurrenceIds = componentTracklets
                .flatMap(\.occurrenceIds)
                .sorted {
                    occurrenceOrder(
                        $0,
                        before: $1,
                        occurrenceById: occurrenceById)
                }
            for tracklet in componentTracklets {
                speakerIdByTracklet[tracklet.id] = speakerId
                for occurrenceId in tracklet.occurrenceIds {
                    guard speakerIdByOccurrence[occurrenceId] == nil else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "occurrence 被指派到多條 speaker paths")
                    }
                    speakerIdByOccurrence[occurrenceId] = speakerId
                }
            }
            paths.append(
                MossSpeakerPath(
                    speakerId: speakerId,
                    orderedTrackletIds: componentTracklets.map(\.id),
                    anchorOccurrenceIds: occurrenceIds))
        }

        guard speakerIdByOccurrence.count == problem.occurrences.count,
            speakerIdByTracklet.count == problem.tracklets.count
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "speaker-path resolution 並非 exhaustive")
        }
        var diagnostics = MossSpeakerPathDiagnostics(
            windowCount: problem.windows.count,
            trackletCount: problem.tracklets.count,
            sameSourceWitnessCount: problem.witnesses.filter {
                $0.kind == .sameSourceAudio
            }.count,
            identityMontageWitnessCount: problem.witnesses.filter {
                $0.kind == .forwardIdentityMontage
                    || $0.kind == .backwardIdentityMontage
                    || $0.kind == .bidirectionalCannotLink
            }.count,
            repairWitnessCount: problem.witnesses.filter {
                $0.kind == .repairMontage
            }.count,
            localPurityOutlierCount: problem.localPurityAudits.filter {
                $0.disposition != .inlier
            }.count,
            globalPurityOutlierCount: 0,
            conflictingWitnessCount: conflictingWitnessCount,
            inferredSpeakerCount: paths.count)
        var resolution = MossSpeakerPathResolution(
            paths: paths,
            speakerIdByTracklet: speakerIdByTracklet,
            speakerIdByOccurrence: speakerIdByOccurrence,
            diagnostics: diagnostics)
        let stabilityAudits =
            try MossObserverSpeakerPathStabilityAuditor().audit(
                problem: problem,
                resolution: resolution)
        diagnostics.stableObserverPathCount = stabilityAudits.filter {
            $0.disposition == .stable
        }.count
        diagnostics.unstableObserverPathCount = stabilityAudits.filter {
            $0.disposition == .unstable
        }.count
        diagnostics.insufficientObserverPathCount = stabilityAudits.filter {
            $0.disposition == .insufficientIndependentContexts
        }.count
        resolution.diagnostics = diagnostics
        resolution.observerPathStabilityAudits = stabilityAudits
        return resolution
    }

    private func validateExhaustiveAssignments(
        problem: MossSpeakerPathProblem,
        occurrenceById: [String: MossWindowSegmentOccurrence],
        indexByTracklet: [MossSpeakerTrackletID: Int]
    ) throws {
        guard occurrenceById.count == problem.occurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed("speaker-path occurrence ID 重複")
        }
        let trackletOccurrenceIds = problem.tracklets.flatMap(\.occurrenceIds)
        guard trackletOccurrenceIds.count == problem.occurrences.count,
            Set(trackletOccurrenceIds) == Set(problem.occurrences.map(\.id))
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 occurrence 必須恰好屬於一個 tracklet")
        }
        let audits = problem.localPurityAudits.map(\.occurrenceId)
        guard audits.count == problem.occurrences.count,
            Set(audits) == Set(problem.occurrences.map(\.id))
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 occurrence 必須恰好有一筆 local purity audit")
        }
        for witness in problem.witnesses {
            guard indexByTracklet[witness.left] != nil,
                indexByTracklet[witness.right] != nil,
                witness.left != witness.right,
                witness.sourceSeconds.isFinite,
                witness.sourceSeconds > 0
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "speaker-path witness 無效")
            }
        }
    }

    private func normalizedCannotLinks(
        problem: MossSpeakerPathProblem,
        indexByTracklet: [MossSpeakerTrackletID: Int]
    ) throws -> [(Int, Int)] {
        var result: Set<MossIndexPair> = []
        let constraints = problem.cannotLinks
            + problem.witnesses.filter { !$0.supportsSameIdentity }.map {
                MossSpeakerCannotLink(left: $0.left, right: $0.right)
            }
        for constraint in constraints {
            guard let left = indexByTracklet[constraint.left],
                let right = indexByTracklet[constraint.right],
                left != right
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "cannot-link 引用了無效 tracklet")
            }
            result.insert(
                MossIndexPair(
                    low: min(left, right),
                    high: max(left, right)))
        }
        return result.sorted { ($0.low, $0.high) < ($1.low, $1.high) }
            .map { ($0.low, $0.high) }
    }

    private func mergeWouldViolateCannotLink(
        leftRoot: Int,
        rightRoot: Int,
        cannotLinks: [(Int, Int)],
        disjointSet: inout MossPathDisjointSet
    ) -> Bool {
        for (cannotLeft, cannotRight) in cannotLinks {
            let cannotLeftRoot = disjointSet.find(cannotLeft)
            let cannotRightRoot = disjointSet.find(cannotRight)
            if (cannotLeftRoot == leftRoot && cannotRightRoot == rightRoot)
                || (cannotLeftRoot == rightRoot && cannotRightRoot == leftRoot)
            {
                return true
            }
        }
        return false
    }

    private func witnessOrder(
        _ left: MossSpeakerPathWitness,
        _ right: MossSpeakerPathWitness
    ) -> Bool {
        let leftPriority = witnessPriority(left.kind)
        let rightPriority = witnessPriority(right.kind)
        if leftPriority != rightPriority { return leftPriority < rightPriority }
        if left.sourceSeconds != right.sourceSeconds {
            return left.sourceSeconds > right.sourceSeconds
        }
        return left.id < right.id
    }

    private func witnessPriority(_ kind: MossSpeakerPathWitnessKind) -> Int {
        switch kind {
        case .sameSourceAudio: return 0
        case .forwardIdentityMontage, .backwardIdentityMontage,
            .bidirectionalCannotLink:
            return 1
        case .repairMontage: return 2
        }
    }

    private func componentOrder(
        _ left: [Int],
        before right: [Int],
        tracklets: [MossSpeakerTracklet],
        occurrenceById: [String: MossWindowSegmentOccurrence]
    ) -> Bool {
        guard let leftFirst = left.map({ tracklets[$0] }).min(by: {
            trackletOrder($0, before: $1, occurrenceById: occurrenceById)
        }), let rightFirst = right.map({ tracklets[$0] }).min(by: {
            trackletOrder($0, before: $1, occurrenceById: occurrenceById)
        }) else {
            return left.lexicographicallyPrecedes(right)
        }
        return trackletOrder(
            leftFirst, before: rightFirst, occurrenceById: occurrenceById)
    }

    private func trackletOrder(
        _ left: MossSpeakerTracklet,
        before right: MossSpeakerTracklet,
        occurrenceById: [String: MossWindowSegmentOccurrence]
    ) -> Bool {
        let leftStart = left.occurrenceIds.compactMap {
            occurrenceById[$0]?.start
        }.min() ?? .infinity
        let rightStart = right.occurrenceIds.compactMap {
            occurrenceById[$0]?.start
        }.min() ?? .infinity
        if leftStart != rightStart { return leftStart < rightStart }
        return left.id < right.id
    }

    private func occurrenceOrder(
        _ leftId: String,
        before rightId: String,
        occurrenceById: [String: MossWindowSegmentOccurrence]
    ) -> Bool {
        guard let left = occurrenceById[leftId],
            let right = occurrenceById[rightId]
        else { return leftId < rightId }
        return (left.start, left.end, left.windowIndex, left.id)
            < (right.start, right.end, right.windowIndex, right.id)
    }
}

private struct MossIndexPair: Hashable {
    var low: Int
    var high: Int
}

private struct MossPathDisjointSet {
    private var parent: [Int]
    private var rank: [Int]

    init(count: Int) {
        parent = Array(0..<count)
        rank = [Int](repeating: 0, count: count)
    }

    mutating func find(_ index: Int) -> Int {
        if parent[index] != index {
            parent[index] = find(parent[index])
        }
        return parent[index]
    }

    mutating func union(_ left: Int, _ right: Int) {
        var leftRoot = find(left)
        var rightRoot = find(right)
        guard leftRoot != rightRoot else { return }
        if rank[leftRoot] < rank[rightRoot] {
            swap(&leftRoot, &rightRoot)
        }
        parent[rightRoot] = leftRoot
        if rank[leftRoot] == rank[rightRoot] {
            rank[leftRoot] += 1
        }
    }
}
