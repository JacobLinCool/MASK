import Foundation

/// Adds raw observer-window path nodes without pretending that they received a local
/// occurrence montage audit.
///
/// Observer occurrences can connect to the audited canonical roster only through exact
/// same-source matrices. They never emit canonical text and never create local boundary
/// hypotheses.
public struct MossObserverTranscriptIntegrator: Sendable {
    public init() {}

    public func integrate(
        canonicalPurity: MossLocalLabelPurityResult,
        canonicalTranscript: MossWindowTranscript,
        observerTranscripts: [MossWindowTranscript]
    ) throws -> MossLocalLabelPurityResult {
        guard canonicalTranscript.window.role == .canonical,
            observerTranscripts.allSatisfy({
                $0.window.role == .observer
            })
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "observer transcript integrator 收到錯誤 window role")
        }
        let canonicalIds = Set(canonicalTranscript.occurrences.map(\.id))
        guard Set(canonicalPurity.auditedOccurrences.map(\.id))
            == canonicalIds
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "canonical deferred purity 與 source transcript 不一致")
        }
        let observerOccurrences = observerTranscripts.flatMap(\.occurrences)
        let allIds = canonicalTranscript.occurrences.map(\.id)
            + observerOccurrences.map(\.id)
        guard Set(allIds).count == allIds.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "canonical/observer occurrence ID 重複")
        }

        let observerGroups = Dictionary(grouping: observerOccurrences) {
            MossSpeakerTrackletID(
                windowIndex: $0.windowIndex,
                localSpeakerLabel: $0.localSpeakerLabel,
                purityFragmentIndex: 0)
        }
        let observerTracklets = observerGroups.map { id, occurrences in
            MossSpeakerTracklet(
                id: id,
                occurrenceIds: occurrences.map(\.id).sorted())
        }
        let observerAudits = observerOccurrences.map { occurrence in
            let trackletId = MossSpeakerTrackletID(
                windowIndex: occurrence.windowIndex,
                localSpeakerLabel: occurrence.localSpeakerLabel,
                purityFragmentIndex: 0)
            return MossLocalLabelPurityAudit(
                id: "observer-path-audit-\(occurrence.id)",
                occurrenceId: occurrence.id,
                sourceOccurrenceId: occurrence.id,
                originalLocalSpeakerLabel:
                    occurrence.localSpeakerLabel,
                resolvedTrackletId: trackletId,
                disposition: .observerPathOnly,
                anchorOccurrenceIds: [],
                witnessIds: [])
        }
        return MossLocalLabelPurityResult(
            auditedOccurrences:
                (canonicalPurity.auditedOccurrences
                    + observerOccurrences).sorted {
                    ($0.start, $0.end, $0.windowIndex, $0.id)
                        < ($1.start, $1.end, $1.windowIndex, $1.id)
                },
            tracklets:
                (canonicalPurity.tracklets + observerTracklets)
                .sorted { $0.id < $1.id },
            audits:
                (canonicalPurity.audits + observerAudits)
                .sorted { $0.id < $1.id },
            boundaryHypotheses:
                canonicalPurity.boundaryHypotheses,
            anchorRelationAudits:
                canonicalPurity.anchorRelationAudits,
            witnesses: canonicalPurity.witnesses,
            montageTranscripts:
                canonicalPurity.montageTranscripts)
    }
}
