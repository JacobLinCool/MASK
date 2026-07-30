import Foundation

/// Tests whether a solved speaker path depends on any one MOSS source context.
///
/// The audit removes one represented window at a time and asks whether all surviving
/// path nodes remain connected by witnesses whose endpoints also survive. A path needs
/// three independent source contexts before this test can call it stable. No duration,
/// similarity, vote fraction, or speaker-count threshold is involved.
public struct MossObserverSpeakerPathStabilityAuditor: Sendable {
    public init() {}

    public func audit(
        problem: MossSpeakerPathProblem,
        resolution: MossSpeakerPathResolution
    ) throws -> [MossObserverPathStabilityAudit] {
        let knownTracklets = Set(problem.tracklets.map(\.id))
        let positiveWitnesses = problem.witnesses.filter(
            \.supportsSameIdentity)

        return try resolution.paths.sorted {
            $0.speakerId < $1.speakerId
        }.map { path in
            let pathTracklets = path.orderedTrackletIds.sorted()
            guard !pathTracklets.isEmpty,
                pathTracklets.allSatisfy(knownTracklets.contains)
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "observer path stability audit 收到無效 path node")
            }
            let representedWindows =
                Set(pathTracklets.map(\.windowIndex)).sorted()
            guard representedWindows.count >= 3 else {
                return MossObserverPathStabilityAudit(
                    speakerId: path.speakerId,
                    representedWindowIndices: representedWindows,
                    leaveOneOutObservations: [],
                    disposition: .insufficientIndependentContexts)
            }

            let observations = representedWindows.map { omittedWindow in
                let survivors = pathTracklets.filter {
                    $0.windowIndex != omittedWindow
                }
                return MossObserverPathLeaveOneOutObservation(
                    omittedWindowIndex: omittedWindow,
                    survivingTrackletIds: survivors,
                    remainsConnected: isConnected(
                        tracklets: survivors,
                        witnesses: positiveWitnesses))
            }
            return MossObserverPathStabilityAudit(
                speakerId: path.speakerId,
                representedWindowIndices: representedWindows,
                leaveOneOutObservations: observations,
                disposition: observations.allSatisfy(\.remainsConnected)
                    ? .stable : .unstable)
        }
    }

    private func isConnected(
        tracklets: [MossSpeakerTrackletID],
        witnesses: [MossSpeakerPathWitness]
    ) -> Bool {
        guard let first = tracklets.first else { return false }
        if tracklets.count == 1 { return true }
        let members = Set(tracklets)
        var neighbors: [MossSpeakerTrackletID: Set<MossSpeakerTrackletID>] =
            Dictionary(uniqueKeysWithValues: tracklets.map { ($0, []) })
        for witness in witnesses
        where members.contains(witness.left)
            && members.contains(witness.right)
        {
            neighbors[witness.left, default: []].insert(witness.right)
            neighbors[witness.right, default: []].insert(witness.left)
        }
        var visited: Set<MossSpeakerTrackletID> = []
        var stack = [first]
        while let current = stack.popLast() {
            guard visited.insert(current).inserted else { continue }
            stack.append(
                contentsOf:
                    neighbors[current, default: []].sorted().reversed())
        }
        return visited == members
    }
}
