import Foundation

/// Absolute source-audio interval. Implementations validate finite, ordered bounds.
public struct MossSourceInterval: Codable, Hashable, Sendable {
    public var start: Double
    public var end: Double

    public init(start: Double, end: Double) {
        self.start = start
        self.end = end
    }
}

public enum MossContextWindowRole: String, Codable, Hashable, Sendable {
    /// Contributes one non-overlapping ownership interval to the canonical transcript.
    case canonical
    /// Supplies an independent MOSS observation but never emits canonical text.
    case observer
}

/// One long-context MOSS invocation.
///
/// `context` ranges may overlap. Canonical `ownership` ranges partition the recording
/// exactly once and are the only ranges allowed to contribute transcript text. Observer
/// windows have no ownership range.
public struct MossContextWindow: Codable, Hashable, Sendable {
    public var index: Int
    public var role: MossContextWindowRole
    public var context: MossSourceInterval
    public var ownership: MossSourceInterval?

    public init(
        index: Int,
        role: MossContextWindowRole = .canonical,
        context: MossSourceInterval,
        ownership: MossSourceInterval?
    ) {
        self.index = index
        self.role = role
        self.context = context
        self.ownership = ownership
    }
}

/// Frozen structural settings for the MOSS speaker-path architecture.
///
/// These fields bound model context and montage layout. None is an acoustic confidence
/// threshold and none may be changed per recording.
public struct MossSpeakerPathConfiguration: Codable, Hashable, Sendable {
    public static let architectureId = "moss_full_context_speaker_path_v8"

    public var schemaVersion: Int
    public var architectureId: String
    public var canonicalContextSeconds: Double
    public var canonicalHopSeconds: Double
    public var observerContextsForOneHour: [MossSourceInterval]
    public var anchoredConversationContextsForOneHour:
        [MossSourceInterval]
    public var heldOutAuditFolds: Int
    public var anchorCountPerIdentityPerFold: Int
    public var globalAuditPasses: Int
    public var montageSilenceSeconds: Double
    public var maxMontageSourceSeconds: Double
    public var anchoredContextMaxSourceSeconds: Double
    public var temperature: Float

    public init(
        schemaVersion: Int = 5,
        architectureId: String = MossSpeakerPathConfiguration.architectureId,
        canonicalContextSeconds: Double = 3600,
        canonicalHopSeconds: Double = 1800,
        observerContextsForOneHour: [MossSourceInterval] = [
            MossSourceInterval(start: 0, end: 2700),
            MossSourceInterval(start: 900, end: 3600),
        ],
        anchoredConversationContextsForOneHour:
            [MossSourceInterval] = [
                MossSourceInterval(start: 0, end: 3600)
            ],
        heldOutAuditFolds: Int = 2,
        anchorCountPerIdentityPerFold: Int = 3,
        globalAuditPasses: Int = 2,
        montageSilenceSeconds: Double = 0.5,
        maxMontageSourceSeconds: Double = 900,
        anchoredContextMaxSourceSeconds: Double = 5400,
        temperature: Float = 0
    ) {
        self.schemaVersion = schemaVersion
        self.architectureId = architectureId
        self.canonicalContextSeconds = canonicalContextSeconds
        self.canonicalHopSeconds = canonicalHopSeconds
        self.observerContextsForOneHour = observerContextsForOneHour
        self.anchoredConversationContextsForOneHour =
            anchoredConversationContextsForOneHour
        self.heldOutAuditFolds = heldOutAuditFolds
        self.anchorCountPerIdentityPerFold = anchorCountPerIdentityPerFold
        self.globalAuditPasses = globalAuditPasses
        self.montageSilenceSeconds = montageSilenceSeconds
        self.maxMontageSourceSeconds = maxMontageSourceSeconds
        self.anchoredContextMaxSourceSeconds =
            anchoredContextMaxSourceSeconds
        self.temperature = temperature
    }

    public func validate() throws {
        guard schemaVersion == 5,
            architectureId == Self.architectureId,
            canonicalContextSeconds.isFinite,
            canonicalContextSeconds > 0,
            canonicalHopSeconds.isFinite,
            canonicalHopSeconds > 0,
            canonicalHopSeconds < canonicalContextSeconds,
            heldOutAuditFolds == 2,
            anchorCountPerIdentityPerFold > 0,
            globalAuditPasses == 2,
            montageSilenceSeconds.isFinite,
            montageSilenceSeconds >= 0,
            maxMontageSourceSeconds.isFinite,
            maxMontageSourceSeconds > 0,
            maxMontageSourceSeconds <= canonicalContextSeconds,
            anchoredContextMaxSourceSeconds.isFinite,
            anchoredContextMaxSourceSeconds == 5400,
            temperature == 0,
            observerContextsForOneHour.allSatisfy({
                $0.start.isFinite && $0.end.isFinite && $0.start >= 0 && $0.start < $0.end
            }),
            anchoredConversationContextsForOneHour == [
                MossSourceInterval(
                    start: 0,
                    end: canonicalContextSeconds)
            ]
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "不支援或無效的 MOSS speaker-path 結構設定")
        }
    }
}

/// One raw MOSS segment occurrence with absolute source-audio timestamps.
///
/// An occurrence is not a canonical transcript segment: overlapping context windows may
/// describe the same source interval more than once.
public struct MossWindowSegmentOccurrence: Codable, Hashable, Sendable {
    public var id: String
    public var windowIndex: Int
    public var start: Double
    public var end: Double
    public var localSpeakerLabel: String
    public var text: String

    public init(
        id: String,
        windowIndex: Int,
        start: Double,
        end: Double,
        localSpeakerLabel: String,
        text: String
    ) {
        self.id = id
        self.windowIndex = windowIndex
        self.start = start
        self.end = end
        self.localSpeakerLabel = localSpeakerLabel
        self.text = text
    }
}

/// Complete raw output of one MOSS context window.
public struct MossWindowTranscript: Codable, Hashable, Sendable {
    public var window: MossContextWindow
    public var occurrences: [MossWindowSegmentOccurrence]
    public var language: String?

    public init(
        window: MossContextWindow,
        occurrences: [MossWindowSegmentOccurrence],
        language: String?
    ) {
        self.window = window
        self.occurrences = occurrences
        self.language = language
    }
}

/// Stable identity of one purity-consistent fragment of a window-local MOSS label.
public struct MossSpeakerTrackletID: Codable, Hashable, Comparable, Sendable {
    public var windowIndex: Int
    public var localSpeakerLabel: String
    public var purityFragmentIndex: Int

    public init(
        windowIndex: Int,
        localSpeakerLabel: String,
        purityFragmentIndex: Int
    ) {
        self.windowIndex = windowIndex
        self.localSpeakerLabel = localSpeakerLabel
        self.purityFragmentIndex = purityFragmentIndex
    }

    public static func < (lhs: Self, rhs: Self) -> Bool {
        (
            lhs.windowIndex,
            lhs.localSpeakerLabel,
            lhs.purityFragmentIndex
        ) < (
            rhs.windowIndex,
            rhs.localSpeakerLabel,
            rhs.purityFragmentIndex
        )
    }
}

/// Occurrences from one local MOSS label that passed the same purity component audit.
public struct MossSpeakerTracklet: Codable, Hashable, Sendable {
    public var id: MossSpeakerTrackletID
    public var occurrenceIds: [String]

    public init(id: MossSpeakerTrackletID, occurrenceIds: [String]) {
        self.id = id
        self.occurrenceIds = occurrenceIds
    }
}

/// Result of a categorical, leave-one-out MOSS purity decision.
public enum MossOccurrencePurityDisposition: String, Codable, Hashable, Sendable {
    case inlier
    /// A local montage proposed another identity or an internal speaker boundary.
    /// The raw occurrence stays intact until global paths can test the proposal.
    case candidateBoundaryDeferred
    /// A recording-global, leave-one-out path audit reassigned the whole occurrence.
    case globalPathReassigned
    /// The held-out target produced no timestamped montage output. It stays on its
    /// provisional raw-label path but cannot be treated as positive identity evidence.
    case unobservedPathDeferred
    /// The target label was shared by anchor identities whose same-speaker relation
    /// was not stable across independent montage batches.
    case ambiguousPathDeferred
    /// An observer-window occurrence participates only in exact same-source path
    /// reconstruction and has not been occurrence-audited.
    case observerPathOnly
}

/// One source-aligned categorical span proposed by an occurrence-level MOSS montage.
///
/// Candidate identities are recording-local montage anchor identities, not committed
/// speaker IDs. An empty list means the montage emitted a novel label; several
/// candidates mean the relevant anchor relation was unstable.
public struct MossOccurrenceIdentitySpanHypothesis:
    Codable, Hashable, Sendable
{
    public var source: MossSourceInterval
    public var montageLabel: String
    public var candidateIdentityIds: [String]
    public var text: String

    public init(
        source: MossSourceInterval,
        montageLabel: String,
        candidateIdentityIds: [String],
        text: String
    ) {
        self.source = source
        self.montageLabel = montageLabel
        self.candidateIdentityIds = candidateIdentityIds
        self.text = text
    }
}

/// Immutable local evidence that may become a speaker boundary only after global
/// multi-context paths are stable.
public struct MossOccurrenceBoundaryHypothesis:
    Codable, Hashable, Sendable
{
    public var id: String
    public var sourceOccurrenceId: String
    public var montageId: String
    public var claimedIdentityId: String
    public var spans: [MossOccurrenceIdentitySpanHypothesis]

    public init(
        id: String,
        sourceOccurrenceId: String,
        montageId: String,
        claimedIdentityId: String,
        spans: [MossOccurrenceIdentitySpanHypothesis]
    ) {
        self.id = id
        self.sourceOccurrenceId = sourceOccurrenceId
        self.montageId = montageId
        self.claimedIdentityId = claimedIdentityId
        self.spans = spans
    }
}

public enum MossOccurrencePurityWitnessKind: String, Codable, Hashable, Sendable {
    case sameSourceObservation
    case localAuditMontage
    case globalPathAuditMontage
}

/// One independent categorical same/different observation used by a purity audit.
public struct MossOccurrencePurityWitness: Codable, Hashable, Sendable {
    public var id: String
    public var kind: MossOccurrencePurityWitnessKind
    public var testedOccurrenceId: String
    public var comparisonOccurrenceId: String
    public var supportsSameIdentity: Bool
    public var sourceSeconds: Double

    public init(
        id: String,
        kind: MossOccurrencePurityWitnessKind,
        testedOccurrenceId: String,
        comparisonOccurrenceId: String,
        supportsSameIdentity: Bool,
        sourceSeconds: Double
    ) {
        self.id = id
        self.kind = kind
        self.testedOccurrenceId = testedOccurrenceId
        self.comparisonOccurrenceId = comparisonOccurrenceId
        self.supportsSameIdentity = supportsSameIdentity
        self.sourceSeconds = sourceSeconds
    }
}

/// Pre-path purity audit for one occurrence under a window-local MOSS label.
///
/// The occurrence under test must not appear in `anchorOccurrenceIds`.
public struct MossLocalLabelPurityAudit: Codable, Hashable, Sendable {
    public var id: String
    /// Audited fragment ID used by downstream path inference.
    public var occurrenceId: String
    /// Raw full-context MOSS occurrence from which this fragment was cut.
    public var sourceOccurrenceId: String
    public var originalLocalSpeakerLabel: String
    public var resolvedTrackletId: MossSpeakerTrackletID
    public var disposition: MossOccurrencePurityDisposition
    public var anchorOccurrenceIds: [String]
    public var witnessIds: [String]

    public init(
        id: String,
        occurrenceId: String,
        sourceOccurrenceId: String? = nil,
        originalLocalSpeakerLabel: String,
        resolvedTrackletId: MossSpeakerTrackletID,
        disposition: MossOccurrencePurityDisposition,
        anchorOccurrenceIds: [String],
        witnessIds: [String]
    ) {
        self.id = id
        self.occurrenceId = occurrenceId
        self.sourceOccurrenceId = sourceOccurrenceId ?? occurrenceId
        self.originalLocalSpeakerLabel = originalLocalSpeakerLabel
        self.resolvedTrackletId = resolvedTrackletId
        self.disposition = disposition
        self.anchorOccurrenceIds = anchorOccurrenceIds
        self.witnessIds = witnessIds
    }
}

public enum MossAnchorIdentityRelationDisposition:
    String, Codable, Hashable, Sendable
{
    case unanimousSame
    case unanimousDifferent
    case unstable
}

public struct MossAnchorIdentityRelationObservation:
    Codable, Hashable, Sendable
{
    public var montageId: String
    public var supportsSameIdentity: Bool

    public init(montageId: String, supportsSameIdentity: Bool) {
        self.montageId = montageId
        self.supportsSameIdentity = supportsSameIdentity
    }
}

/// Cross-batch outlier audit for one MOSS same-speaker anchor judgment.
public struct MossAnchorIdentityRelationAudit:
    Codable, Hashable, Sendable
{
    public var id: String
    public var leftIdentityId: String
    public var rightIdentityId: String
    public var observations: [MossAnchorIdentityRelationObservation]
    public var disposition: MossAnchorIdentityRelationDisposition

    public init(
        id: String,
        leftIdentityId: String,
        rightIdentityId: String,
        observations: [MossAnchorIdentityRelationObservation],
        disposition: MossAnchorIdentityRelationDisposition
    ) {
        self.id = id
        self.leftIdentityId = leftIdentityId
        self.rightIdentityId = rightIdentityId
        self.observations = observations
        self.disposition = disposition
    }
}

/// Cross-fitted boundary hypotheses over unmodified raw occurrences.
public struct MossLocalLabelPurityResult: Codable, Hashable, Sendable {
    /// Unmodified source occurrences. Local montage output cannot change this row
    /// grain before the global speaker paths are solved.
    public var auditedOccurrences: [MossWindowSegmentOccurrence]
    public var tracklets: [MossSpeakerTracklet]
    public var audits: [MossLocalLabelPurityAudit]
    public var boundaryHypotheses: [MossOccurrenceBoundaryHypothesis]
    public var anchorRelationAudits: [MossAnchorIdentityRelationAudit]
    public var witnesses: [MossOccurrencePurityWitness]
    public var montageTranscripts: [MossIdentityMontageTranscript]

    public init(
        auditedOccurrences: [MossWindowSegmentOccurrence],
        tracklets: [MossSpeakerTracklet],
        audits: [MossLocalLabelPurityAudit],
        boundaryHypotheses: [MossOccurrenceBoundaryHypothesis] = [],
        anchorRelationAudits: [MossAnchorIdentityRelationAudit],
        witnesses: [MossOccurrencePurityWitness],
        montageTranscripts: [MossIdentityMontageTranscript]
    ) {
        self.auditedOccurrences = auditedOccurrences
        self.tracklets = tracklets
        self.audits = audits
        self.boundaryHypotheses = boundaryHypotheses
        self.anchorRelationAudits = anchorRelationAudits
        self.witnesses = witnesses
        self.montageTranscripts = montageTranscripts
    }
}

/// Post-path leave-one-out audit against recording-global MOSS anchor banks.
public struct MossGlobalPathPurityAudit: Codable, Hashable, Sendable {
    public var id: String
    public var occurrenceId: String
    public var claimedSpeakerId: String
    public var resolvedSpeakerId: String
    public var disposition: MossOccurrencePurityDisposition
    public var anchorOccurrenceIds: [String]
    public var witnessIds: [String]

    public init(
        id: String,
        occurrenceId: String,
        claimedSpeakerId: String,
        resolvedSpeakerId: String,
        disposition: MossOccurrencePurityDisposition,
        anchorOccurrenceIds: [String],
        witnessIds: [String]
    ) {
        self.id = id
        self.occurrenceId = occurrenceId
        self.claimedSpeakerId = claimedSpeakerId
        self.resolvedSpeakerId = resolvedSpeakerId
        self.disposition = disposition
        self.anchorOccurrenceIds = anchorOccurrenceIds
        self.witnessIds = witnessIds
    }
}

public struct MossGlobalPathPurityResult: Codable, Hashable, Sendable {
    public var audits: [MossGlobalPathPurityAudit]
    public var witnesses: [MossOccurrencePurityWitness]
    public var resolvedSpeakerIdByOccurrence: [String: String]
    public var anchorRelationAudits: [MossAnchorIdentityRelationAudit]
    public var montageTranscripts: [MossIdentityMontageTranscript]

    public init(
        audits: [MossGlobalPathPurityAudit],
        witnesses: [MossOccurrencePurityWitness],
        resolvedSpeakerIdByOccurrence: [String: String],
        anchorRelationAudits: [MossAnchorIdentityRelationAudit] = [],
        montageTranscripts: [MossIdentityMontageTranscript]
    ) {
        self.audits = audits
        self.witnesses = witnesses
        self.resolvedSpeakerIdByOccurrence = resolvedSpeakerIdByOccurrence
        self.anchorRelationAudits = anchorRelationAudits
        self.montageTranscripts = montageTranscripts
    }
}

/// Provenance of categorical same/different-identity evidence.
public enum MossSpeakerPathWitnessKind: String, Codable, Hashable, Sendable {
    case sameSourceAudio
    case forwardIdentityMontage
    case backwardIdentityMontage
    case bidirectionalCannotLink
    case repairMontage
}

/// Auditable evidence relating two local tracklets.
///
/// `sourceSeconds` is the amount of source speech supporting the witness. The solver
/// consumes the full evidence graph; this type intentionally contains no thresholded
/// match decision or embedding centroid.
public struct MossSpeakerPathWitness: Codable, Hashable, Sendable {
    public var id: String
    public var kind: MossSpeakerPathWitnessKind
    public var left: MossSpeakerTrackletID
    public var right: MossSpeakerTrackletID
    public var supportsSameIdentity: Bool
    public var sourceSeconds: Double
    public var sourceOccurrenceIds: [String]

    public init(
        id: String,
        kind: MossSpeakerPathWitnessKind,
        left: MossSpeakerTrackletID,
        right: MossSpeakerTrackletID,
        supportsSameIdentity: Bool,
        sourceSeconds: Double,
        sourceOccurrenceIds: [String]
    ) {
        self.id = id
        self.kind = kind
        self.left = left
        self.right = right
        self.supportsSameIdentity = supportsSameIdentity
        self.sourceSeconds = sourceSeconds
        self.sourceOccurrenceIds = sourceOccurrenceIds
    }
}

/// One cell in the complete duration matrix for two overlapping MOSS windows.
public struct MossSameSourceEvidenceCell: Codable, Hashable, Sendable {
    public var left: MossSpeakerTrackletID
    public var right: MossSpeakerTrackletID
    public var sharedSourceSeconds: Double
    public var selectedByInjectiveAssignment: Bool

    public init(
        left: MossSpeakerTrackletID,
        right: MossSpeakerTrackletID,
        sharedSourceSeconds: Double,
        selectedByInjectiveAssignment: Bool
    ) {
        self.left = left
        self.right = right
        self.sharedSourceSeconds = sharedSourceSeconds
        self.selectedByInjectiveAssignment = selectedByInjectiveAssignment
    }
}

/// Full, unthresholded same-source matrix retained for one pair of overlapping windows.
public struct MossSameSourceWindowEvidence: Codable, Hashable, Sendable {
    public var leftWindowIndex: Int
    public var rightWindowIndex: Int
    public var sharedContext: MossSourceInterval
    public var cells: [MossSameSourceEvidenceCell]

    public init(
        leftWindowIndex: Int,
        rightWindowIndex: Int,
        sharedContext: MossSourceInterval,
        cells: [MossSameSourceEvidenceCell]
    ) {
        self.leftWindowIndex = leftWindowIndex
        self.rightWindowIndex = rightWindowIndex
        self.sharedContext = sharedContext
        self.cells = cells
    }
}

/// Hard constraint that two tracklets may never belong to the same global path.
public struct MossSpeakerCannotLink: Codable, Hashable, Sendable {
    public var left: MossSpeakerTrackletID
    public var right: MossSpeakerTrackletID

    public init(left: MossSpeakerTrackletID, right: MossSpeakerTrackletID) {
        self.left = left
        self.right = right
    }
}

public struct MossSpeakerPathPair: Codable, Hashable, Comparable, Sendable {
    public var leftSpeakerId: String
    public var rightSpeakerId: String

    public init(leftSpeakerId: String, rightSpeakerId: String) {
        if leftSpeakerId <= rightSpeakerId {
            self.leftSpeakerId = leftSpeakerId
            self.rightSpeakerId = rightSpeakerId
        } else {
            self.leftSpeakerId = rightSpeakerId
            self.rightSpeakerId = leftSpeakerId
        }
    }

    public static func < (lhs: Self, rhs: Self) -> Bool {
        (lhs.leftSpeakerId, lhs.rightSpeakerId)
            < (rhs.leftSpeakerId, rhs.rightSpeakerId)
    }
}

public struct MossPathIdentityInterpretation: Codable, Hashable, Sendable {
    public var witnesses: [MossSpeakerPathWitness]
    public var unresolvedPathPairs: [MossSpeakerPathPair]
    public var montageTranscripts: [MossIdentityMontageTranscript]

    public init(
        witnesses: [MossSpeakerPathWitness],
        unresolvedPathPairs: [MossSpeakerPathPair],
        montageTranscripts: [MossIdentityMontageTranscript]
    ) {
        self.witnesses = witnesses
        self.unresolvedPathPairs = unresolvedPathPairs
        self.montageTranscripts = montageTranscripts
    }
}

/// Complete ordered constraint problem consumed by the global speaker-path solver.
public struct MossSpeakerPathProblem: Codable, Hashable, Sendable {
    public var windows: [MossContextWindow]
    public var occurrences: [MossWindowSegmentOccurrence]
    public var tracklets: [MossSpeakerTracklet]
    public var localPurityAudits: [MossLocalLabelPurityAudit]
    public var localPurityWitnesses: [MossOccurrencePurityWitness]
    public var boundaryHypotheses: [MossOccurrenceBoundaryHypothesis]
    public var montageTranscripts: [MossIdentityMontageTranscript]
    public var sameSourceEvidence: [MossSameSourceWindowEvidence]
    public var witnesses: [MossSpeakerPathWitness]
    public var cannotLinks: [MossSpeakerCannotLink]

    public init(
        windows: [MossContextWindow],
        occurrences: [MossWindowSegmentOccurrence],
        tracklets: [MossSpeakerTracklet],
        localPurityAudits: [MossLocalLabelPurityAudit],
        localPurityWitnesses: [MossOccurrencePurityWitness],
        boundaryHypotheses: [MossOccurrenceBoundaryHypothesis] = [],
        montageTranscripts: [MossIdentityMontageTranscript],
        sameSourceEvidence: [MossSameSourceWindowEvidence],
        witnesses: [MossSpeakerPathWitness],
        cannotLinks: [MossSpeakerCannotLink]
    ) {
        self.windows = windows
        self.occurrences = occurrences
        self.tracklets = tracklets
        self.localPurityAudits = localPurityAudits
        self.localPurityWitnesses = localPurityWitnesses
        self.boundaryHypotheses = boundaryHypotheses
        self.montageTranscripts = montageTranscripts
        self.sameSourceEvidence = sameSourceEvidence
        self.witnesses = witnesses
        self.cannotLinks = cannotLinks
    }
}

public enum MossIdentityMontagePurpose: String, Codable, Hashable, Sendable {
    case localPurity
    case forwardPath
    case backwardPath
    case globalPurity
    case disagreementRepair
}

public enum MossIdentityMontageItemRole: String, Codable, Hashable, Sendable {
    case anchor
    case heldOutOccurrence
}

/// Exact source-to-montage provenance for one audio excerpt.
public struct MossIdentityMontageItem: Codable, Hashable, Sendable {
    public var id: String
    public var role: MossIdentityMontageItemRole
    public var expectedIdentityId: String?
    public var occurrenceId: String
    /// Exact occurrence interval whose categorical MOSS label is audited.
    public var source: MossSourceInterval
    /// Natural source-audio carrier containing the occurrence and its immediate
    /// conversational neighbors. It is materialized intact so short acknowledgements
    /// are not stripped of the discourse that makes them observable.
    public var sourceContext: MossSourceInterval
    /// Full materialized carrier range, including any non-audited neighboring audio.
    public var montage: MossSourceInterval
    /// Materialized ranges corresponding exactly to `source`; only these ranges vote.
    public var montageCopies: [MossSourceInterval]
    /// Complete materialized carrier ranges retained for provenance.
    public var montageContextCopies: [MossSourceInterval]

    public init(
        id: String,
        role: MossIdentityMontageItemRole,
        expectedIdentityId: String?,
        occurrenceId: String,
        source: MossSourceInterval,
        sourceContext: MossSourceInterval? = nil,
        montage: MossSourceInterval,
        montageCopies: [MossSourceInterval]? = nil,
        montageContextCopies: [MossSourceInterval]? = nil
    ) {
        self.id = id
        self.role = role
        self.expectedIdentityId = expectedIdentityId
        self.occurrenceId = occurrenceId
        self.source = source
        self.sourceContext = sourceContext ?? source
        self.montage = montage
        self.montageCopies = montageCopies ?? [montage]
        self.montageContextCopies =
            montageContextCopies ?? montageCopies ?? [montage]
    }
}

/// Audio-free deterministic montage layout. The engine materializes these source
/// intervals and records the resulting categorical MOSS transcript separately.
public struct MossIdentityMontagePlan: Codable, Hashable, Sendable {
    public var id: String
    public var purpose: MossIdentityMontagePurpose
    public var foldIndex: Int?
    public var auditPassIndex: Int?
    public var items: [MossIdentityMontageItem]

    public init(
        id: String,
        purpose: MossIdentityMontagePurpose,
        foldIndex: Int?,
        auditPassIndex: Int? = nil,
        items: [MossIdentityMontageItem]
    ) {
        self.id = id
        self.purpose = purpose
        self.foldIndex = foldIndex
        self.auditPassIndex = auditPassIndex
        self.items = items
    }
}

/// Complete categorical MOSS observation for one bounded identity montage.
public struct MossIdentityMontageTranscript: Codable, Hashable, Sendable {
    public var id: String
    public var purpose: MossIdentityMontagePurpose
    public var foldIndex: Int?
    public var auditPassIndex: Int?
    public var items: [MossIdentityMontageItem]
    public var occurrences: [MossWindowSegmentOccurrence]
    public var labelSecondsByItemId: [String: [String: Double]]
    public var localLabelByItemId: [String: String]

    public init(
        id: String,
        purpose: MossIdentityMontagePurpose,
        foldIndex: Int?,
        auditPassIndex: Int? = nil,
        items: [MossIdentityMontageItem],
        occurrences: [MossWindowSegmentOccurrence],
        labelSecondsByItemId: [String: [String: Double]] = [:],
        localLabelByItemId: [String: String]
    ) {
        self.id = id
        self.purpose = purpose
        self.foldIndex = foldIndex
        self.auditPassIndex = auditPassIndex
        self.items = items
        self.occurrences = occurrences
        self.labelSecondsByItemId = labelSecondsByItemId
        self.localLabelByItemId = localLabelByItemId
    }
}

/// One recording-global speaker path with several source-audio anchors.
public struct MossSpeakerPath: Codable, Hashable, Sendable {
    public var speakerId: String
    public var orderedTrackletIds: [MossSpeakerTrackletID]
    public var anchorOccurrenceIds: [String]

    public init(
        speakerId: String,
        orderedTrackletIds: [MossSpeakerTrackletID],
        anchorOccurrenceIds: [String]
    ) {
        self.speakerId = speakerId
        self.orderedTrackletIds = orderedTrackletIds
        self.anchorOccurrenceIds = anchorOccurrenceIds
    }
}

public enum MossObserverPathStabilityDisposition:
    String, Codable, Hashable, Sendable
{
    /// Every represented context can be removed while the remaining path nodes stay
    /// connected by independent categorical or exact same-source evidence.
    case stable
    /// At least one leave-one-context-out reconstruction disconnects the path.
    case unstable
    /// The path appears in fewer than three independent source contexts.
    case insufficientIndependentContexts
}

public struct MossObserverPathLeaveOneOutObservation:
    Codable, Hashable, Sendable
{
    public var omittedWindowIndex: Int
    public var survivingTrackletIds: [MossSpeakerTrackletID]
    public var remainsConnected: Bool

    public init(
        omittedWindowIndex: Int,
        survivingTrackletIds: [MossSpeakerTrackletID],
        remainsConnected: Bool
    ) {
        self.omittedWindowIndex = omittedWindowIndex
        self.survivingTrackletIds = survivingTrackletIds
        self.remainsConnected = remainsConnected
    }
}

/// Reference-free path outlier audit. This is a structural reconstruction test, not
/// an acoustic score or a tunable confidence threshold.
public struct MossObserverPathStabilityAudit:
    Codable, Hashable, Sendable
{
    public var speakerId: String
    public var representedWindowIndices: [Int]
    public var leaveOneOutObservations:
        [MossObserverPathLeaveOneOutObservation]
    public var disposition: MossObserverPathStabilityDisposition

    public init(
        speakerId: String,
        representedWindowIndices: [Int],
        leaveOneOutObservations:
            [MossObserverPathLeaveOneOutObservation],
        disposition: MossObserverPathStabilityDisposition
    ) {
        self.speakerId = speakerId
        self.representedWindowIndices = representedWindowIndices
        self.leaveOneOutObservations = leaveOneOutObservations
        self.disposition = disposition
    }
}

/// Reference-free diagnostics for one path solve.
public struct MossSpeakerPathDiagnostics: Codable, Hashable, Sendable {
    public var windowCount: Int
    public var trackletCount: Int
    public var sameSourceWitnessCount: Int
    public var identityMontageWitnessCount: Int
    public var repairWitnessCount: Int
    public var localPurityOutlierCount: Int
    public var globalPurityOutlierCount: Int
    public var conflictingWitnessCount: Int
    public var inferredSpeakerCount: Int
    public var stableObserverPathCount: Int
    public var unstableObserverPathCount: Int
    public var insufficientObserverPathCount: Int

    public init(
        windowCount: Int,
        trackletCount: Int,
        sameSourceWitnessCount: Int,
        identityMontageWitnessCount: Int,
        repairWitnessCount: Int,
        localPurityOutlierCount: Int,
        globalPurityOutlierCount: Int,
        conflictingWitnessCount: Int,
        inferredSpeakerCount: Int,
        stableObserverPathCount: Int = 0,
        unstableObserverPathCount: Int = 0,
        insufficientObserverPathCount: Int = 0
    ) {
        self.windowCount = windowCount
        self.trackletCount = trackletCount
        self.sameSourceWitnessCount = sameSourceWitnessCount
        self.identityMontageWitnessCount = identityMontageWitnessCount
        self.repairWitnessCount = repairWitnessCount
        self.localPurityOutlierCount = localPurityOutlierCount
        self.globalPurityOutlierCount = globalPurityOutlierCount
        self.conflictingWitnessCount = conflictingWitnessCount
        self.inferredSpeakerCount = inferredSpeakerCount
        self.stableObserverPathCount = stableObserverPathCount
        self.unstableObserverPathCount = unstableObserverPathCount
        self.insufficientObserverPathCount = insufficientObserverPathCount
    }
}

/// Exhaustive recording-global assignment of every local tracklet and occurrence.
public struct MossSpeakerPathResolution: Codable, Hashable, Sendable {
    public var paths: [MossSpeakerPath]
    public var speakerIdByTracklet: [MossSpeakerTrackletID: String]
    public var speakerIdByOccurrence: [String: String]
    public var diagnostics: MossSpeakerPathDiagnostics
    public var observerPathStabilityAudits:
        [MossObserverPathStabilityAudit]

    public init(
        paths: [MossSpeakerPath],
        speakerIdByTracklet: [MossSpeakerTrackletID: String],
        speakerIdByOccurrence: [String: String],
        diagnostics: MossSpeakerPathDiagnostics,
        observerPathStabilityAudits:
            [MossObserverPathStabilityAudit] = []
    ) {
        self.paths = paths
        self.speakerIdByTracklet = speakerIdByTracklet
        self.speakerIdByOccurrence = speakerIdByOccurrence
        self.diagnostics = diagnostics
        self.observerPathStabilityAudits = observerPathStabilityAudits
    }
}

/// Canonical recording transcript segment after path projection and repair.
public struct MossRecordingSegment: Codable, Hashable, Sendable {
    public var id: String
    public var start: Double
    public var end: Double
    public var text: String
    public var speakerId: String
    public var sourceOccurrenceIds: [String]

    public init(
        id: String,
        start: Double,
        end: Double,
        text: String,
        speakerId: String,
        sourceOccurrenceIds: [String]
    ) {
        self.id = id
        self.start = start
        self.end = end
        self.text = text
        self.speakerId = speakerId
        self.sourceOccurrenceIds = sourceOccurrenceIds
    }
}

public enum MossBoundaryResolutionDisposition:
    String, Codable, Hashable, Sendable
{
    case retainedOriginalOccurrence
    case committed
    case rejectedAmbiguousIdentity
    case rejectedUnstablePath
    case rejectedInsufficientIndependentContexts
    case rejectedContextDisagreement
}

public struct MossBoundaryResolutionAudit:
    Codable, Hashable, Sendable
{
    public var sourceOccurrenceId: String
    public var hypothesisId: String
    public var disposition: MossBoundaryResolutionDisposition
    public var resolvedSegments: [MossRecordingSegment]
    public var supportingWindowIndices: [Int]

    public init(
        sourceOccurrenceId: String,
        hypothesisId: String,
        disposition: MossBoundaryResolutionDisposition,
        resolvedSegments: [MossRecordingSegment],
        supportingWindowIndices: [Int]
    ) {
        self.sourceOccurrenceId = sourceOccurrenceId
        self.hypothesisId = hypothesisId
        self.disposition = disposition
        self.resolvedSegments = resolvedSegments
        self.supportingWindowIndices = supportingWindowIndices
    }
}

/// Final output of the canonical MOSS long-form diarization path.
public struct MossLongFormDiarizationResult: Codable, Hashable, Sendable {
    public var segments: [MossRecordingSegment]
    public var fullText: String
    public var language: String?
    public var windowTranscripts: [MossWindowTranscript]
    public var speakerPaths: MossSpeakerPathResolution
    public var globalPurityAudits: [MossGlobalPathPurityAudit]
    public var globalPurityWitnesses: [MossOccurrencePurityWitness]
    public var boundaryResolutionAudits: [MossBoundaryResolutionAudit]
    public var montageTranscripts: [MossIdentityMontageTranscript]

    public init(
        segments: [MossRecordingSegment],
        fullText: String,
        language: String?,
        windowTranscripts: [MossWindowTranscript],
        speakerPaths: MossSpeakerPathResolution,
        globalPurityAudits: [MossGlobalPathPurityAudit],
        globalPurityWitnesses: [MossOccurrencePurityWitness],
        boundaryResolutionAudits: [MossBoundaryResolutionAudit] = [],
        montageTranscripts: [MossIdentityMontageTranscript]
    ) {
        self.segments = segments
        self.fullText = fullText
        self.language = language
        self.windowTranscripts = windowTranscripts
        self.speakerPaths = speakerPaths
        self.globalPurityAudits = globalPurityAudits
        self.globalPurityWitnesses = globalPurityWitnesses
        self.boundaryResolutionAudits = boundaryResolutionAudits
        self.montageTranscripts = montageTranscripts
    }
}

public enum MossLongFormDiarizationStage: String, Codable, Hashable, Sendable {
    case planning
    case windowInference
    case localPurityAudit
    case overlapEvidence
    case identityMontage
    case pathResolution
    case globalPurityAudit
    case disagreementRepair
    case finalization
}

public enum MossLongFormDiarizationEvent: Sendable {
    case progress(
        stage: MossLongFormDiarizationStage,
        completed: Int,
        total: Int
    )
    case windowFinished(MossWindowTranscript)
    case finished(MossLongFormDiarizationResult)
}

/// Creates the frozen overlapping context/ownership plan.
public protocol MossContextWindowPlanning: Sendable {
    func plan(durationSeconds: Double) throws -> [MossContextWindow]
}

/// Runs MOSS once for one planned context window.
public protocol MossContextWindowInferring: Sendable {
    func infer(
        audioURL: URL,
        window: MossContextWindow,
        options: TranscriptionOptions
    ) async throws -> MossWindowTranscript
}

/// Cross-fits every occurrence and splits contaminated local labels into pure fragments.
public protocol MossOccurrencePurityAuditing: Sendable {
    func auditLocalLabels(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript]
    ) async throws -> MossLocalLabelPurityResult
}

/// Builds same-audio and bidirectional identity-montage witnesses from audited fragments.
public protocol MossSpeakerPathProblemBuilding: Sendable {
    func build(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript],
        localPurity: MossLocalLabelPurityResult
    ) async throws -> MossSpeakerPathProblem
}

/// Solves one global, ordered, cannot-link-constrained speaker-path problem.
public protocol MossSpeakerPathSolving: Sendable {
    func solve(_ problem: MossSpeakerPathProblem) throws -> MossSpeakerPathResolution
}

/// Projects owned transcript cores and performs categorical-disagreement MOSS repair.
public protocol MossPathConditionedRefining: Sendable {
    func refine(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript],
        problem: MossSpeakerPathProblem,
        resolution: MossSpeakerPathResolution
    ) async throws -> MossLongFormDiarizationResult
}

/// Sole production boundary allowed to emit recording-global MOSS speaker identities.
public protocol MossLongFormDiarizationEngine: Sendable {
    func diarize(
        audioURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<MossLongFormDiarizationEvent, Error>
}
