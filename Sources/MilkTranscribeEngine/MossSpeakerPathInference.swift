import Foundation
import MilkTranscribeCore

/// A MOSS identity montage completed inference, but one or more source items received
/// no timestamped categorical observation. The complete timestamped observation is
/// carried with the failure so an append-only experiment record can diagnose the
/// model behavior without rerunning or consulting the reference annotation.
public struct MossIdentityMontageObservationFailure:
    Error, LocalizedError, Sendable
{
    public var reason: String
    public var transcript: MossIdentityMontageTranscript

    public init(
        reason: String,
        transcript: MossIdentityMontageTranscript
    ) {
        self.reason = reason
        self.transcript = transcript
    }

    public var errorDescription: String? { reason }
}

public struct MossAnchoredContextObservationFailure:
    Error, LocalizedError, Sendable
{
    public var reason: String
    public var transcript: MossAnchoredContextTranscript

    public init(
        reason: String,
        transcript: MossAnchoredContextTranscript
    ) {
        self.reason = reason
        self.transcript = transcript
    }

    public var errorDescription: String? { reason }
}

/// Preserves every completed local-purity montage plus the exact failed observation.
public struct MossLocalPurityExecutionFailure:
    Error, LocalizedError, Sendable
{
    public var completedMontages: [MossIdentityMontageTranscript]
    public var failedMontage: MossIdentityMontageTranscript
    public var reason: String

    public init(
        completedMontages: [MossIdentityMontageTranscript],
        failedMontage: MossIdentityMontageTranscript,
        reason: String
    ) {
        self.completedMontages = completedMontages
        self.failedMontage = failedMontage
        self.reason = reason
    }

    public var errorDescription: String? { reason }
}

/// Executes one explicit source window as one MOSS context.
public struct MossContextWindowInferrer: MossContextWindowInferring, Sendable {
    private let transcriber: MossTranscriber

    public init(transcriber: MossTranscriber) {
        self.transcriber = transcriber
    }

    public func infer(
        audioURL: URL,
        window: MossContextWindow,
        options: TranscriptionOptions
    ) async throws -> MossWindowTranscript {
        guard window.context.start.isFinite,
            window.context.end.isFinite,
            window.context.start >= 0,
            window.context.start < window.context.end
        else {
            throw MilkTranscribeError.speakerAnalysisFailed("MOSS source window 無效")
        }
        let samples = try AudioSliceReader.read(
            url: audioURL,
            start: window.context.start,
            end: window.context.end)
        let result = try await transcriber.transcribeSingleContextSamples(
            samples,
            offsetSeconds: window.context.start,
            options: options)
        let occurrences = try result.segments.enumerated().map { index, segment in
            guard let label = segment.speakerLabel, !label.isEmpty else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "MOSS window segment 缺少 categorical speaker label")
            }
            let start = max(segment.start, window.context.start)
            let end = min(segment.end, window.context.end)
            guard start < end else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "MOSS window segment 超出 context")
            }
            return MossWindowSegmentOccurrence(
                id: String(format: "window-%03d-occurrence-%06d", window.index, index),
                windowIndex: window.index,
                start: start,
                end: end,
                localSpeakerLabel: label,
                text: segment.text)
        }
        guard !occurrences.isEmpty else {
            throw MilkTranscribeError.engineReturnedNoResult
        }
        return MossWindowTranscript(
            window: window,
            occurrences: occurrences,
            language: result.language)
    }
}

/// Materializes a deterministic provenance plan, runs MOSS once, and maps every item to
/// one categorical montage label by maximum source-time intersection.
public struct MossIdentityMontageRunner: Sendable {
    private let transcriber: MossTranscriber
    private let configuration: MossSpeakerPathConfiguration

    public init(
        transcriber: MossTranscriber,
        configuration: MossSpeakerPathConfiguration
    ) {
        self.transcriber = transcriber
        self.configuration = configuration
    }

    public func run(
        audioURL: URL,
        plan: MossIdentityMontagePlan
    ) async throws -> MossIdentityMontageTranscript {
        try configuration.validate()
        guard !plan.items.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed("identity montage 不可為空")
        }

        let separatorSamples = Int(
            (configuration.montageSilenceSeconds * 16_000).rounded())
        var samples: [Float] = []
        var materializedItems: [MossIdentityMontageItem] = []
        for (index, plannedItem) in plan.items.enumerated() {
            let sourceSamples = try AudioSliceReader.read(
                url: audioURL,
                start: plannedItem.sourceContext.start,
                end: plannedItem.sourceContext.end)
            guard !sourceSamples.isEmpty else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "identity montage source item 為空：\(plannedItem.id)")
            }
            let contextStart = Double(samples.count) / 16_000
            samples.append(contentsOf: sourceSamples)
            let contextEnd = Double(samples.count) / 16_000
            let observationStart =
                contextStart + plannedItem.source.start
                - plannedItem.sourceContext.start
            let observationEnd =
                contextStart + plannedItem.source.end
                - plannedItem.sourceContext.start
            if index != plan.items.indices.last {
                samples.append(
                    contentsOf: repeatElement(
                        Float.zero,
                        count: separatorSamples))
            }
            var materialized = plannedItem
            materialized.montage = MossSourceInterval(
                start: contextStart,
                end: contextEnd)
            materialized.montageCopies = [
                MossSourceInterval(
                    start: observationStart,
                    end: min(observationEnd, contextEnd))
            ]
            materialized.montageContextCopies = [materialized.montage]
            materializedItems.append(materialized)
        }

        let result = try await transcriber.transcribeSingleContextSamples(
            samples,
            options: TranscriptionOptions(temperature: configuration.temperature))
        let occurrences = try result.segments.enumerated().map { index, segment in
            guard let label = segment.speakerLabel, !label.isEmpty else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "MOSS montage segment 缺少 categorical speaker label")
            }
            return MossWindowSegmentOccurrence(
                id: "\(plan.id)-moss-occurrence-\(index)",
                windowIndex: -1,
                start: max(0, segment.start),
                end: min(
                    Double(samples.count) / 16_000,
                    segment.end),
                localSpeakerLabel: label,
                text: segment.text)
        }.filter { $0.start < $0.end }
        var labelSecondsByItemId: [String: [String: Double]] = [:]
        var localLabelByItemId: [String: String] = [:]
        var unobservedAnchorItemIds: [String] = []
        for item in materializedItems {
            var secondsByLabel: [String: Double] = [:]
            for occurrence in occurrences {
                for copy in item.montageCopies {
                    let seconds = max(
                        0,
                        min(copy.end, occurrence.end)
                            - max(copy.start, occurrence.start))
                    if seconds > 0 {
                        secondsByLabel[
                            occurrence.localSpeakerLabel, default: 0] += seconds
                    }
                }
            }
            labelSecondsByItemId[item.id] = secondsByLabel
            let ranked = secondsByLabel.sorted {
                if $0.value != $1.value { return $0.value > $1.value }
                return $0.key < $1.key
            }
            if let winner = ranked.first,
                ranked.count == 1 || winner.value > ranked[1].value
            {
                localLabelByItemId[item.id] = winner.key
            } else if ranked.isEmpty {
                if item.role == .anchor,
                    plan.purpose == .localPurity
                        || plan.purpose == .globalPurity
                {
                    unobservedAnchorItemIds.append(item.id)
                }
            }
        }
        let transcript = MossIdentityMontageTranscript(
            id: plan.id,
            purpose: plan.purpose,
            foldIndex: plan.foldIndex,
            auditPassIndex: plan.auditPassIndex,
            items: materializedItems,
            occurrences: occurrences,
            labelSecondsByItemId: labelSecondsByItemId,
            localLabelByItemId: localLabelByItemId)
        guard unobservedAnchorItemIds.isEmpty else {
            throw MossIdentityMontageObservationFailure(
                reason:
                    "identity montage anchor 缺少 categorical MOSS observation："
                    + unobservedAnchorItemIds.map { "\($0)=unobserved" }
                    .joined(separator: ";"),
                transcript: transcript)
        }
        return transcript
    }
}

/// Prepends a cross-fitted path roster to one uninterrupted source conversation and
/// maps exact target intervals back to categorical MOSS labels.
public struct MossAnchoredContextRunner: Sendable {
    private let transcriber: MossTranscriber
    private let configuration: MossSpeakerPathConfiguration

    public init(
        transcriber: MossTranscriber,
        configuration: MossSpeakerPathConfiguration
    ) {
        self.transcriber = transcriber
        self.configuration = configuration
    }

    public func run(
        audioURL: URL,
        plan: MossAnchoredContextPlan
    ) async throws -> MossAnchoredContextTranscript {
        try configuration.validate()
        guard !plan.anchorItems.isEmpty,
            !plan.targetOccurrences.isEmpty
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context plan 不可為空")
        }
        let separatorSamples = Int(
            (
                configuration.montageSilenceSeconds
                    * 16_000
            ).rounded())
        var samples: [Float] = []
        var materializedAnchors:
            [MossIdentityMontageItem] = []
        for plannedAnchor in plan.anchorItems {
            let sourceSamples = try AudioSliceReader.read(
                url: audioURL,
                start: plannedAnchor.source.start,
                end: plannedAnchor.source.end)
            guard !sourceSamples.isEmpty else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchored context anchor 為空：\(plannedAnchor.id)")
            }
            let start = Double(samples.count) / 16_000
            samples.append(contentsOf: sourceSamples)
            let end = Double(samples.count) / 16_000
            var materialized = plannedAnchor
            materialized.sourceContext = plannedAnchor.source
            materialized.montage = MossSourceInterval(
                start: start, end: end)
            materialized.montageCopies = [
                materialized.montage
            ]
            materialized.montageContextCopies = [
                materialized.montage
            ]
            materializedAnchors.append(materialized)
            samples.append(
                contentsOf: repeatElement(
                    Float.zero,
                    count: separatorSamples))
        }

        let conversationSamples = try AudioSliceReader.read(
            url: audioURL,
            start: plan.sourceWindow.context.start,
            end: plan.sourceWindow.context.end)
        guard !conversationSamples.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "anchored context conversation 為空")
        }
        let conversationStart =
            Double(samples.count) / 16_000
        samples.append(contentsOf: conversationSamples)
        let conversationEnd =
            Double(samples.count) / 16_000
        let conversationMontage = MossSourceInterval(
            start: conversationStart,
            end: conversationEnd)
        guard conversationEnd
            <= configuration
                .anchoredContextMaxSourceSeconds
                + 1 / 16_000
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "materialized anchored context 超出 MOSS 容量")
        }
        for target in plan.targetOccurrences {
            let midpoint = (target.start + target.end) / 2
            guard
                midpoint >= plan.sourceWindow.context.start,
                midpoint <= plan.sourceWindow.context.end,
                !materializedAnchors.contains(where: {
                    $0.occurrenceId == target.id
                })
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchored context target provenance 無效")
            }
        }

        let result =
            try await transcriber
            .transcribeSingleContextSamples(
                samples,
                options: TranscriptionOptions(
                    temperature:
                        configuration.temperature))
        let montageOccurrences = try result.segments.enumerated()
            .map { index, segment in
                guard
                    let label = segment.speakerLabel,
                    !label.isEmpty
                else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "anchored context MOSS segment 缺少 speaker label")
                }
                return MossWindowSegmentOccurrence(
                    id:
                        "\(plan.id)-moss-occurrence-\(index)",
                    windowIndex: -1,
                    start: max(0, segment.start),
                    end: min(conversationEnd, segment.end),
                    localSpeakerLabel: label,
                    text: segment.text)
            }.filter { $0.start < $0.end }

        var labelSecondsByAnchor:
            [String: [String: Double]] = [:]
        var labelByAnchor: [String: String] = [:]
        var unobservedAnchorIds: [String] = []
        for anchor in materializedAnchors {
            let seconds = labelSeconds(
                in: anchor.montage,
                occurrences: montageOccurrences)
            labelSecondsByAnchor[anchor.id] = seconds
            if let label = dominantLabel(seconds) {
                labelByAnchor[anchor.id] = label
            } else if seconds.isEmpty {
                unobservedAnchorIds.append(anchor.id)
            }
        }

        var labelSecondsByTarget:
            [String: [String: Double]] = [:]
        var labelByTarget: [String: String] = [:]
        for target in plan.targetOccurrences {
            let interval = MossSourceInterval(
                start:
                    conversationStart + target.start
                    - plan.sourceWindow.context.start,
                end:
                    conversationStart + target.end
                    - plan.sourceWindow.context.start)
            let seconds = labelSeconds(
                in: interval,
                occurrences: montageOccurrences)
            labelSecondsByTarget[target.id] = seconds
            if let label = dominantLabel(seconds) {
                labelByTarget[target.id] = label
            }
        }

        let conversationOccurrences =
            montageOccurrences.compactMap {
                occurrence
                -> MossWindowSegmentOccurrence? in
                let start = max(
                    occurrence.start,
                    conversationStart)
                let end = min(
                    occurrence.end,
                    conversationEnd)
                guard start < end else { return nil }
                return MossWindowSegmentOccurrence(
                    id:
                        "\(plan.id)-conversation-\(occurrence.id)",
                    windowIndex: plan.sourceWindow.index,
                    start:
                        plan.sourceWindow.context.start
                        + start - conversationStart,
                    end:
                        plan.sourceWindow.context.start
                        + end - conversationStart,
                    localSpeakerLabel:
                        occurrence.localSpeakerLabel,
                    text: occurrence.text)
            }
        let transcript = MossAnchoredContextTranscript(
            id: plan.id,
            sourceWindow: plan.sourceWindow,
            foldIndex: plan.foldIndex,
            auditPassIndex: plan.auditPassIndex,
            anchorItems: materializedAnchors,
            targetOccurrences: plan.targetOccurrences,
            conversationMontage: conversationMontage,
            montageOccurrences: montageOccurrences,
            conversationOccurrences:
                conversationOccurrences,
            labelSecondsByAnchorItemId:
                labelSecondsByAnchor,
            localLabelByAnchorItemId: labelByAnchor,
            labelSecondsByTargetOccurrenceId:
                labelSecondsByTarget,
            localLabelByTargetOccurrenceId: labelByTarget)
        guard unobservedAnchorIds.isEmpty else {
            throw MossAnchoredContextObservationFailure(
                reason:
                    "anchored context anchors 未觀測："
                    + unobservedAnchorIds.joined(
                        separator: ","),
                transcript: transcript)
        }
        return transcript
    }

    private func labelSeconds(
        in interval: MossSourceInterval,
        occurrences: [MossWindowSegmentOccurrence]
    ) -> [String: Double] {
        var result: [String: Double] = [:]
        for occurrence in occurrences {
            let seconds = max(
                0,
                min(interval.end, occurrence.end)
                    - max(interval.start, occurrence.start))
            if seconds > 0 {
                result[
                    occurrence.localSpeakerLabel,
                    default: 0
                ] += seconds
            }
        }
        return result
    }

    private func dominantLabel(
        _ secondsByLabel: [String: Double]
    ) -> String? {
        let ranked = secondsByLabel.sorted {
            if $0.value != $1.value {
                return $0.value > $1.value
            }
            return $0.key < $1.key
        }
        guard let winner = ranked.first,
            ranked.count == 1
                || winner.value > ranked[1].value
        else {
            return nil
        }
        return winner.key
    }
}

/// Runs the mandatory occurrence-level, two-fold MOSS outlier audit for every window.
public struct MossLocalOccurrencePurityAuditor:
    MossOccurrencePurityAuditing, Sendable
{
    private let planner: MossIdentityMontagePlanner
    private let runner: MossIdentityMontageRunner
    private let interpreter = MossCategoricalPurityInterpreter()

    public init(
        transcriber: MossTranscriber,
        configuration: MossSpeakerPathConfiguration
    ) {
        planner = MossIdentityMontagePlanner(configuration: configuration)
        runner = MossIdentityMontageRunner(
            transcriber: transcriber,
            configuration: configuration)
    }

    public func auditLocalLabels(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript]
    ) async throws -> MossLocalLabelPurityResult {
        try await auditLocalLabels(
            audioURL: audioURL,
            windowTranscripts: windowTranscripts,
            existingMontageTranscripts: [])
    }

    public func auditLocalLabels(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript],
        existingMontageTranscripts: [MossIdentityMontageTranscript]
    ) async throws -> MossLocalLabelPurityResult {
        try await auditLocalLabels(
            audioURL: audioURL,
            windowTranscripts: windowTranscripts,
            existingMontageTranscripts: existingMontageTranscripts,
            onMontageCompleted: { _ in })
    }

    public func auditLocalLabels(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript],
        existingMontageTranscripts: [MossIdentityMontageTranscript],
        onMontageCompleted:
            @escaping @Sendable (MossIdentityMontageTranscript) async throws
                -> Void
    ) async throws -> MossLocalLabelPurityResult {
        guard Set(existingMontageTranscripts.map(\.id)).count
                == existingMontageTranscripts.count
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "resume montage transcript ID 重複")
        }
        let existingById = Dictionary(
            uniqueKeysWithValues: existingMontageTranscripts.map {
                ($0.id, $0)
            })
        var reusedIds: Set<String> = []
        var montageTranscripts: [MossIdentityMontageTranscript] = []
        for transcript in windowTranscripts.sorted(by: {
            $0.window.index < $1.window.index
        }) {
            let plans = try planner.planLocalPurity(windowTranscript: transcript)
            for plan in plans {
                do {
                    if let existing = existingById[plan.id] {
                        try validateResume(existing, matches: plan)
                        montageTranscripts.append(existing)
                        reusedIds.insert(existing.id)
                    } else {
                        let completed = try await runner.run(
                            audioURL: audioURL,
                            plan: plan)
                        try await onMontageCompleted(completed)
                        montageTranscripts.append(completed)
                    }
                } catch let failure as MossIdentityMontageObservationFailure {
                    try await onMontageCompleted(failure.transcript)
                    throw MossLocalPurityExecutionFailure(
                        completedMontages: montageTranscripts,
                        failedMontage: failure.transcript,
                        reason: failure.reason)
                }
            }
        }
        guard reusedIds == Set(existingById.keys) else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "resume evidence 包含目前 plan 不存在的 montage")
        }
        return try interpreter.interpretLocal(
            windowTranscripts: windowTranscripts,
            montageTranscripts: montageTranscripts)
    }

    private func validateResume(
        _ transcript: MossIdentityMontageTranscript,
        matches plan: MossIdentityMontagePlan
    ) throws {
        guard transcript.id == plan.id,
            transcript.purpose == plan.purpose,
            transcript.foldIndex == plan.foldIndex,
            transcript.auditPassIndex == plan.auditPassIndex,
            transcript.items.count == plan.items.count,
            zip(transcript.items, plan.items).allSatisfy({
                $0.id == $1.id
                    && $0.role == $1.role
                    && $0.expectedIdentityId == $1.expectedIdentityId
                    && $0.occurrenceId == $1.occurrenceId
                    && $0.source == $1.source
                    && $0.sourceContext == $1.sourceContext
            }),
            Set(transcript.labelSecondsByItemId.keys)
                == Set(plan.items.map(\.id)),
            plan.items.filter({ $0.role == .anchor }).allSatisfy({
                !(transcript.labelSecondsByItemId[$0.id] ?? [:]).isEmpty
            })
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "resume montage provenance 不符合目前 deterministic plan：\(plan.id)")
        }
    }
}

/// Adds bidirectional categorical identity-montage evidence to the exact same-source
/// path graph.
public struct MossGlobalSpeakerPathProblemBuilder:
    MossSpeakerPathProblemBuilding, Sendable
{
    private let configuration: MossSpeakerPathConfiguration
    private let montageRunner: MossIdentityMontageRunner
    private let pathPlanner: MossPathIdentityMontagePlanner
    private let pathInterpreter = MossPathIdentityMontageInterpreter()
    private let pathSolver = MossSpeakerPathConstraintSolver()

    public init(
        transcriber: MossTranscriber,
        configuration: MossSpeakerPathConfiguration
    ) {
        self.configuration = configuration
        montageRunner = MossIdentityMontageRunner(
            transcriber: transcriber,
            configuration: configuration)
        pathPlanner = MossPathIdentityMontagePlanner(
            configuration: configuration)
    }

    public func build(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript],
        localPurity: MossLocalLabelPurityResult
    ) async throws -> MossSpeakerPathProblem {
        try configuration.validate()
        var problem = try MossSameSourceEvidenceBuilder().build(
            windowTranscripts: windowTranscripts,
            localPurity: localPurity)
        let preliminary = try pathSolver.solve(problem)
        guard preliminary.paths.count > 1 else { return problem }

        let plans = try pathPlanner.plan(
            problem: problem,
            preliminaryResolution: preliminary)
        var transcripts: [MossIdentityMontageTranscript] = []
        for plan in plans {
            transcripts.append(
                try await montageRunner.run(audioURL: audioURL, plan: plan))
        }
        let interpretation = try pathInterpreter.interpret(
            problem: problem,
            preliminaryResolution: preliminary,
            montageTranscripts: transcripts)
        var allMontageTranscripts = interpretation.montageTranscripts
        var allWitnesses = interpretation.witnesses
        if !interpretation.unresolvedPathPairs.isEmpty {
            let repairPlans = try pathPlanner.planRepairs(
                problem: problem,
                preliminaryResolution: preliminary,
                unresolvedPairs: interpretation.unresolvedPathPairs,
                excluding: transcripts)
            var repairTranscripts: [MossIdentityMontageTranscript] = []
            for plan in repairPlans {
                repairTranscripts.append(
                    try await montageRunner.run(audioURL: audioURL, plan: plan))
            }
            allWitnesses.append(
                contentsOf: try pathInterpreter.interpretRepairs(
                    problem: problem,
                    montageTranscripts: repairTranscripts))
            allMontageTranscripts.append(contentsOf: repairTranscripts)
        }
        problem.witnesses.append(contentsOf: allWitnesses)
        problem.witnesses.sort { $0.id < $1.id }
        problem.montageTranscripts.append(
            contentsOf: allMontageTranscripts)
        problem.montageTranscripts.sort { $0.id < $1.id }
        return problem
    }
}

/// Re-audits every canonical occurrence against recording-global path anchors and
/// projects the sole canonical transcript.
public struct MossGlobalPathRefiner: MossPathConditionedRefining, Sendable {
    private let planner: MossGlobalPurityMontagePlanner
    private let runner: MossIdentityMontageRunner
    private let interpreter = MossGlobalPurityMontageInterpreter()

    public init(
        transcriber: MossTranscriber,
        configuration: MossSpeakerPathConfiguration
    ) {
        planner = MossGlobalPurityMontagePlanner(configuration: configuration)
        runner = MossIdentityMontageRunner(
            transcriber: transcriber,
            configuration: configuration)
    }

    public func refine(
        audioURL: URL,
        windowTranscripts: [MossWindowTranscript],
        problem: MossSpeakerPathProblem,
        resolution: MossSpeakerPathResolution
    ) async throws -> MossLongFormDiarizationResult {
        let plans = try planner.plan(problem: problem, resolution: resolution)
        var transcripts: [MossIdentityMontageTranscript] = []
        for plan in plans {
            transcripts.append(
                try await runner.run(audioURL: audioURL, plan: plan))
        }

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
        let globalPurity = try interpreter.interpret(
            canonicalOccurrenceIds: Set(canonicalOccurrences.map(\.id)),
            montageTranscripts: transcripts)

        var finalSpeakerByOccurrence = resolution.speakerIdByOccurrence
        finalSpeakerByOccurrence.merge(
            globalPurity.resolvedSpeakerIdByOccurrence
        ) { _, audited in audited }
        var finalResolution = resolution
        finalResolution.speakerIdByOccurrence = finalSpeakerByOccurrence
        finalResolution.paths = resolution.paths.map { path in
            MossSpeakerPath(
                speakerId: path.speakerId,
                orderedTrackletIds: path.orderedTrackletIds,
                anchorOccurrenceIds: path.anchorOccurrenceIds.filter {
                    finalSpeakerByOccurrence[$0] == path.speakerId
                })
        }.filter { !$0.anchorOccurrenceIds.isEmpty }
        let existingPathIds = Set(finalResolution.paths.map(\.speakerId))
        let novelPathIds = Set(finalSpeakerByOccurrence.values)
            .subtracting(existingPathIds)
            .sorted()
        for speakerId in novelPathIds {
            let occurrenceIds = finalSpeakerByOccurrence.compactMap {
                $0.value == speakerId ? $0.key : nil
            }.sorted()
            finalResolution.paths.append(
                MossSpeakerPath(
                    speakerId: speakerId,
                    orderedTrackletIds: [],
                    anchorOccurrenceIds: occurrenceIds))
        }
        finalResolution.paths.sort { $0.speakerId < $1.speakerId }
        finalResolution.diagnostics.globalPurityOutlierCount =
            globalPurity.audits.filter { $0.disposition != .inlier }.count
        finalResolution.diagnostics.inferredSpeakerCount =
            Set(finalSpeakerByOccurrence.values).count

        let boundaryAudits = try MossDeferredBoundaryResolver().resolve(
            canonicalOccurrences: canonicalOccurrences,
            problem: problem,
            resolution: finalResolution)
        let ownershipByOccurrenceId: [String: MossSourceInterval] = Dictionary(
            uniqueKeysWithValues: canonicalOccurrences.compactMap { occurrence in
                guard let ownership =
                    windowByIndex[occurrence.windowIndex]?.ownership
                else { return nil }
                return (occurrence.id, ownership)
            })
        let segments: [MossRecordingSegment] =
            boundaryAudits.flatMap(\.resolvedSegments)
            .compactMap { segment -> MossRecordingSegment? in
                guard let sourceOccurrenceId =
                    segment.sourceOccurrenceIds.first,
                    let ownership =
                        ownershipByOccurrenceId[sourceOccurrenceId]
                else { return nil }
                var clipped = segment
                clipped.start = max(segment.start, ownership.start)
                clipped.end = min(segment.end, ownership.end)
                return clipped.start < clipped.end ? clipped : nil
            }
            .sorted {
                ($0.start, $0.end, $0.id)
                    < ($1.start, $1.end, $1.id)
            }
        guard !segments.isEmpty else {
            throw MilkTranscribeError.engineReturnedNoResult
        }
        let language = windowTranscripts
            .filter { $0.window.role == .canonical }
            .compactMap(\.language)
            .first
        return MossLongFormDiarizationResult(
            segments: segments,
            fullText: segments.map(\.text).joined(separator: "\n"),
            language: language,
            windowTranscripts: windowTranscripts.sorted {
                $0.window.index < $1.window.index
            },
            speakerPaths: finalResolution,
            globalPurityAudits: globalPurity.audits,
            globalPurityWitnesses: globalPurity.witnesses,
            boundaryResolutionAudits: boundaryAudits,
            montageTranscripts:
                (problem.montageTranscripts + globalPurity.montageTranscripts)
                .sorted { $0.id < $1.id })
    }
}

/// Sole production implementation for recording-global MOSS speaker identities.
public struct MossFullContextSpeakerPathDiarizer:
    MossLongFormDiarizationEngine, Sendable
{
    private let configuration: MossSpeakerPathConfiguration
    private let windowPlanner: MossOverlapWindowPlanner
    private let windowInferrer: MossContextWindowInferrer
    private let purityAuditor: MossLocalOccurrencePurityAuditor
    private let problemBuilder: MossGlobalSpeakerPathProblemBuilder
    private let pathSolver = MossSpeakerPathConstraintSolver()
    private let refiner: MossGlobalPathRefiner

    public init(
        transcriber: MossTranscriber = MossTranscriber(),
        configuration: MossSpeakerPathConfiguration = .init()
    ) {
        self.configuration = configuration
        windowPlanner = MossOverlapWindowPlanner(configuration: configuration)
        windowInferrer = MossContextWindowInferrer(transcriber: transcriber)
        purityAuditor = MossLocalOccurrencePurityAuditor(
            transcriber: transcriber,
            configuration: configuration)
        problemBuilder = MossGlobalSpeakerPathProblemBuilder(
            transcriber: transcriber,
            configuration: configuration)
        refiner = MossGlobalPathRefiner(
            transcriber: transcriber,
            configuration: configuration)
    }

    public func diarize(
        audioURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<MossLongFormDiarizationEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try configuration.validate()
                    guard options.temperature == 0 else {
                        throw MilkTranscribeError.speakerAnalysisFailed(
                            "MOSS speaker-path 僅允許 temperature 0")
                    }
                    continuation.yield(
                        .progress(stage: .planning, completed: 0, total: 1))
                    let windows = try windowPlanner.plan(
                        durationSeconds: durationSeconds)
                    continuation.yield(
                        .progress(stage: .planning, completed: 1, total: 1))

                    var windowTranscripts: [MossWindowTranscript] = []
                    for (index, window) in windows.enumerated() {
                        let transcript = try await windowInferrer.infer(
                            audioURL: audioURL,
                            window: window,
                            options: options)
                        windowTranscripts.append(transcript)
                        continuation.yield(.windowFinished(transcript))
                        continuation.yield(
                            .progress(
                                stage: .windowInference,
                                completed: index + 1,
                                total: windows.count))
                    }

                    continuation.yield(
                        .progress(stage: .localPurityAudit, completed: 0, total: 1))
                    let purity = try await purityAuditor.auditLocalLabels(
                        audioURL: audioURL,
                        windowTranscripts: windowTranscripts)
                    continuation.yield(
                        .progress(stage: .localPurityAudit, completed: 1, total: 1))

                    continuation.yield(
                        .progress(stage: .identityMontage, completed: 0, total: 1))
                    let problem = try await problemBuilder.build(
                        audioURL: audioURL,
                        windowTranscripts: windowTranscripts,
                        localPurity: purity)
                    continuation.yield(
                        .progress(stage: .identityMontage, completed: 1, total: 1))

                    continuation.yield(
                        .progress(stage: .pathResolution, completed: 0, total: 1))
                    let resolution = try pathSolver.solve(problem)
                    continuation.yield(
                        .progress(stage: .pathResolution, completed: 1, total: 1))

                    continuation.yield(
                        .progress(stage: .globalPurityAudit, completed: 0, total: 1))
                    let result = try await refiner.refine(
                        audioURL: audioURL,
                        windowTranscripts: windowTranscripts,
                        problem: problem,
                        resolution: resolution)
                    continuation.yield(
                        .progress(stage: .globalPurityAudit, completed: 1, total: 1))
                    continuation.yield(.finished(result))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
