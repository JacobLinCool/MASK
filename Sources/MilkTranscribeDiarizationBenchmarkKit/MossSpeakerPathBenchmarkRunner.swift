import AVFoundation
import Foundation
import MilkTranscribeCore
import MilkTranscribeEngine

private actor MossMontageCheckpointWriter {
    private let directory: URL
    private let metadata: (
        experimentId: String,
        runId: String,
        attemptId: String,
        pipelineStage: String,
        configSHA256: String,
        architectureConfigSHA256: String,
        audioSHA256: String,
        sourceTranscriptSHA256: String
    )
    private var paths: [String] = []
    private var hashes: [String: String] = [:]

    init(
        directory: URL,
        experimentId: String,
        runId: String,
        attemptId: String,
        pipelineStage: String,
        configSHA256: String,
        architectureConfigSHA256: String,
        audioSHA256: String,
        sourceTranscriptSHA256: String
    ) {
        self.directory = directory
        metadata = (
            experimentId,
            runId,
            attemptId,
            pipelineStage,
            configSHA256,
            architectureConfigSHA256,
            audioSHA256,
            sourceTranscriptSHA256)
    }

    func write(_ transcript: MossIdentityMontageTranscript) throws {
        let url = directory.appendingPathComponent("\(transcript.id).json")
        let record = MossMontageCheckpointRecord(
            schemaVersion: 1,
            experimentId: metadata.experimentId,
            runId: metadata.runId,
            attemptId: metadata.attemptId,
            pipelineStage: metadata.pipelineStage,
            createdAt: EvidenceIO.now(),
            configSHA256: metadata.configSHA256,
            architectureConfigSHA256:
                metadata.architectureConfigSHA256,
            audioSHA256: metadata.audioSHA256,
            sourceTranscriptSHA256: metadata.sourceTranscriptSHA256,
            transcript: transcript)
        try EvidenceIO.writeJSON(record, to: url, appendOnly: true)
        paths.append(url.path)
        hashes[url.path] = try EvidenceIO.sha256(file: url)
        print("montage checkpoint \(paths.count): \(transcript.id)")
    }

    func snapshot() -> (paths: [String], hashes: [String: String]) {
        (paths.sorted(), hashes)
    }
}

private actor MossAnchoredContextCheckpointWriter {
    private let directory: URL
    private let metadata: (
        experimentId: String,
        runId: String,
        attemptId: String,
        pipelineStage: String,
        configSHA256: String,
        architectureConfigSHA256: String,
        audioSHA256: String,
        sourceTranscriptSHA256: String
    )
    private var paths: [String] = []
    private var hashes: [String: String] = [:]

    init(
        directory: URL,
        experimentId: String,
        runId: String,
        attemptId: String,
        pipelineStage: String,
        configSHA256: String,
        architectureConfigSHA256: String,
        audioSHA256: String,
        sourceTranscriptSHA256: String
    ) {
        self.directory = directory
        metadata = (
            experimentId,
            runId,
            attemptId,
            pipelineStage,
            configSHA256,
            architectureConfigSHA256,
            audioSHA256,
            sourceTranscriptSHA256)
    }

    func write(
        _ transcript: MossAnchoredContextTranscript
    ) throws {
        let url = directory.appendingPathComponent(
            "\(transcript.id).json")
        let record = MossAnchoredContextCheckpointRecord(
            schemaVersion: 1,
            experimentId: metadata.experimentId,
            runId: metadata.runId,
            attemptId: metadata.attemptId,
            pipelineStage: metadata.pipelineStage,
            createdAt: EvidenceIO.now(),
            configSHA256: metadata.configSHA256,
            architectureConfigSHA256:
                metadata.architectureConfigSHA256,
            audioSHA256: metadata.audioSHA256,
            sourceTranscriptSHA256:
                metadata.sourceTranscriptSHA256,
            transcript: transcript)
        try EvidenceIO.writeJSON(
            record, to: url, appendOnly: true)
        paths.append(url.path)
        hashes[url.path] = try EvidenceIO.sha256(file: url)
        print(
            "anchored context checkpoint \(paths.count): "
                + transcript.id)
    }

    func snapshot() -> (
        paths: [String],
        hashes: [String: String]
    ) {
        (paths.sorted(), hashes)
    }
}

/// Development-only probe that reuses an immutable full-context MOSS transcript and
/// executes the new occurrence-level categorical purity stage.
///
/// This command is intentionally labelled as an incomplete pipeline stage. It exists
/// to test the architecture's central outlier mechanism before spending another full
/// MOSS pass on overlapping source windows.
public enum MossLocalPurityProbeRunner {
    public static let pipelineStage = "local-purity-development-probe-v1"

    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        sourceTranscriptURL: URL,
        resumeRawURL: URL?,
        outputURL: URL,
        runId: String,
        attemptId: String,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self, from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            MossSpeakerPathConfiguration.self,
            from: architectureConfigURL)
        try architecture.validate()
        let sourceTranscript = try EvidenceIO.loadJSON(
            MossTranscriptRawRecord.self,
            from: sourceTranscriptURL)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(file: architectureConfigURL)
        let sourceTranscriptHash = try EvidenceIO.sha256(file: sourceTranscriptURL)
        let resumeRecord = try resumeRawURL.map {
            try EvidenceIO.loadJSON(MossSpeakerPathRawRecord.self, from: $0)
        }
        let resumeHash = try resumeRawURL.map(EvidenceIO.sha256(file:))
        let specURL = configURL.deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")

        var audioHash: String?
        var audioDuration: Double?
        var windowTranscripts: [MossWindowTranscript] = []
        var partialMontageTranscripts: [MossIdentityMontageTranscript] = []
        var localPurity: MossLocalLabelPurityResult?
        var problem: MossSpeakerPathProblem?
        var resolution: MossSpeakerPathResolution?
        var hypothesis: [DiarizedSpeakerTurn] = []
        var wallSeconds: Double?
        var caughtError: Error?
        var reusedMontageIds: [String] = []
        var checkpointPaths: [String] = []
        var checkpointHashes: [String: String] = [:]
        var checkpointWriter: MossMontageCheckpointWriter?
        let transcriber = MossTranscriber(idleUnloadMinutes: 0)
        do {
            guard sourceTranscript.status == .succeeded,
                !sourceTranscript.segments.isEmpty
            else {
                throw BenchmarkError.invalidArgument(
                    "source MOSS transcript is not a successful raw record")
            }
            guard Set(sourceTranscript.segments.map(\.chunkIndex)) == [0] else {
                throw BenchmarkError.invalidArgument(
                    "local purity probe requires one genuine full-context MOSS roster")
            }
            audioHash = try EvidenceIO.sha256(file: audioURL)
            guard sourceTranscript.audioSHA256 == audioHash else {
                throw BenchmarkError.invalidArgument(
                    "source MOSS transcript/audio SHA-256 mismatch")
            }
            if let resumeRecord {
                guard resumeRecord.experimentId == config.experimentId,
                    resumeRecord.pipelineStage == pipelineStage,
                    resumeRecord.configSHA256 == configHash,
                    resumeRecord.architectureConfigSHA256 == architectureHash,
                    resumeRecord.audioSHA256 == audioHash,
                    resumeRecord.sourceTranscriptSHA256 == sourceTranscriptHash
                else {
                    throw BenchmarkError.invalidArgument(
                        "resume raw hashes or pipeline provenance do not match")
                }
            }
            let audio = try AVAudioFile(forReading: audioURL)
            audioDuration = Double(audio.length) / audio.processingFormat.sampleRate
            guard let audioDuration,
                abs(audioDuration - config.durationSeconds)
                    <= config.frameStepSeconds
            else {
                throw BenchmarkError.invalidArgument(
                    "local purity probe requires the exact frozen duration")
            }

            let sourceWindow = MossContextWindow(
                index: 0,
                role: .canonical,
                context: MossSourceInterval(
                    start: 0,
                    end: config.durationSeconds),
                ownership: MossSourceInterval(
                    start: 0,
                    end: config.durationSeconds))
            let occurrences = try sourceTranscript.segments.enumerated().map {
                index, segment in
                guard let speaker = segment.speakerLabel, !speaker.isEmpty,
                    segment.start.isFinite, segment.end.isFinite,
                    segment.start >= 0, segment.start < segment.end
                else {
                    throw BenchmarkError.invalidArgument(
                        "source MOSS transcript contains an invalid segment")
                }
                return MossWindowSegmentOccurrence(
                    id: String(format: "source-full-context-%06d", index),
                    windowIndex: 0,
                    start: min(segment.start, config.durationSeconds),
                    end: min(segment.end, config.durationSeconds),
                    localSpeakerLabel: speaker,
                    text: segment.text)
            }.filter { $0.start < $0.end }
            guard !occurrences.isEmpty else {
                throw BenchmarkError.invalidArgument(
                    "source MOSS transcript has no segment in the scoring interval")
            }
            windowTranscripts = [
                MossWindowTranscript(
                    window: sourceWindow,
                    occurrences: occurrences,
                    language: nil)
            ]

            let inferenceStarted = Date()
            var existingMontages: [MossIdentityMontageTranscript] = []
            if let completed = resumeRecord?.localPurity?.montageTranscripts {
                existingMontages = completed
            } else if let partial = resumeRecord?.partialMontageTranscripts,
                !partial.isEmpty
            {
                existingMontages = partial
            } else if let checkpointPaths =
                resumeRecord?.montageCheckpointPaths
            {
                let expectedHashes =
                    resumeRecord?.montageCheckpointSHA256 ?? [:]
                existingMontages = try checkpointPaths.sorted().map { path in
                    let url = URL(fileURLWithPath: path)
                    let actualHash = try EvidenceIO.sha256(file: url)
                    guard expectedHashes[path] == actualHash else {
                        throw BenchmarkError.invalidArgument(
                            "resume montage checkpoint SHA-256 mismatch")
                    }
                    let checkpoint = try EvidenceIO.loadJSON(
                        MossMontageCheckpointRecord.self,
                        from: url)
                    guard checkpoint.experimentId == config.experimentId,
                        checkpoint.pipelineStage == pipelineStage,
                        checkpoint.configSHA256 == configHash,
                        checkpoint.architectureConfigSHA256
                            == architectureHash,
                        checkpoint.audioSHA256 == audioHash,
                        checkpoint.sourceTranscriptSHA256
                            == sourceTranscriptHash
                    else {
                        throw BenchmarkError.invalidArgument(
                            "resume montage checkpoint provenance mismatch")
                    }
                    return checkpoint.transcript
                }
            }
            reusedMontageIds = existingMontages.map(\.id).sorted()
            let checkpointDirectory = outputURL.deletingLastPathComponent()
                .appendingPathComponent("montages")
                .appendingPathComponent(
                    outputURL.deletingPathExtension().lastPathComponent)
            let writer = MossMontageCheckpointWriter(
                directory: checkpointDirectory,
                experimentId: config.experimentId,
                runId: runId,
                attemptId: attemptId,
                pipelineStage: pipelineStage,
                configSHA256: configHash,
                architectureConfigSHA256: architectureHash,
                audioSHA256: audioHash!,
                sourceTranscriptSHA256: sourceTranscriptHash)
            checkpointWriter = writer
            localPurity = try await MossLocalOccurrencePurityAuditor(
                transcriber: transcriber,
                configuration: architecture
            ).auditLocalLabels(
                audioURL: audioURL,
                windowTranscripts: windowTranscripts,
                existingMontageTranscripts: existingMontages,
                onMontageCompleted: { transcript in
                    try await writer.write(transcript)
                })
            guard let localPurity else {
                throw BenchmarkError.invalidArgument(
                    "local purity stage returned no result")
            }
            problem = try MossSameSourceEvidenceBuilder().build(
                windowTranscripts: windowTranscripts,
                localPurity: localPurity)
            guard let problem else {
                throw BenchmarkError.invalidArgument(
                    "speaker-path problem was not constructed")
            }
            resolution = try MossSpeakerPathConstraintSolver().solve(problem)
            guard let resolution else {
                throw BenchmarkError.invalidArgument(
                    "speaker-path problem was not resolved")
            }
            hypothesis = problem.occurrences.map { occurrence in
                DiarizedSpeakerTurn(
                    speakerId: resolution.speakerIdByOccurrence[occurrence.id]!,
                    start: occurrence.start,
                    end: occurrence.end)
            }
            wallSeconds = Date().timeIntervalSince(inferenceStarted)
            await transcriber.unload()
        } catch {
            if let failure = error as? MossLocalPurityExecutionFailure {
                partialMontageTranscripts =
                    failure.completedMontages + [failure.failedMontage]
            }
            caughtError = error
            await transcriber.unload()
        }
        if let checkpointWriter {
            let snapshot = await checkpointWriter.snapshot()
            checkpointPaths = snapshot.paths
            checkpointHashes = snapshot.hashes
        }

        let record = MossSpeakerPathRawRecord(
            schemaVersion: 2,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            pipelineStage: pipelineStage,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            architectureConfigPath: architectureConfigURL.path,
            architectureConfigSHA256: architectureHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds: audioDuration,
            modelRepo: MossTranscriber.defaultRepo,
            sourceTranscriptPath: sourceTranscriptURL.path,
            sourceTranscriptSHA256: sourceTranscriptHash,
            resumeSourcePath: resumeRawURL?.path,
            resumeSourceSHA256: resumeHash,
            reusedMontageTranscriptIds: reusedMontageIds,
            montageCheckpointPaths: checkpointPaths,
            montageCheckpointSHA256: checkpointHashes,
            windowTranscripts: windowTranscripts,
            partialMontageTranscripts: partialMontageTranscripts,
            localPurity: localPurity,
            pathProblem: problem,
            pathResolution: resolution,
            globalPurity: nil,
            boundaryResolutionAudits: nil,
            hypothesisTurns: hypothesis,
            progress: [],
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map(BenchmarkRuntime.errorDescription))
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

/// Reinterprets immutable v4 local-montage observations with the v5 delayed-boundary
/// semantics. It performs no MOSS inference and records every reused checkpoint hash.
public enum MossDeferredBoundaryReinterpretationRunner {
    public static let pipelineStage =
        "deferred-boundary-reinterpretation-development-probe-v1"

    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        sourceTranscriptURL: URL,
        montageCheckpointDirectoryURL: URL,
        outputURL: URL,
        runId: String,
        attemptId: String,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self, from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            MossSpeakerPathConfiguration.self,
            from: architectureConfigURL)
        try architecture.validate()
        let sourceTranscript = try EvidenceIO.loadJSON(
            MossTranscriptRawRecord.self,
            from: sourceTranscriptURL)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(
            file: architectureConfigURL)
        let sourceTranscriptHash = try EvidenceIO.sha256(
            file: sourceTranscriptURL)
        let specURL = configURL.deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")

        var audioHash: String?
        var audioDuration: Double?
        var windowTranscripts: [MossWindowTranscript] = []
        var localPurity: MossLocalLabelPurityResult?
        var problem: MossSpeakerPathProblem?
        var resolution: MossSpeakerPathResolution?
        var hypothesis: [DiarizedSpeakerTurn] = []
        var wallSeconds: Double?
        var caughtError: Error?
        var checkpointPaths: [String] = []
        var checkpointHashes: [String: String] = [:]
        var reusedMontageIds: [String] = []

        do {
            guard sourceTranscript.status == .succeeded,
                !sourceTranscript.segments.isEmpty,
                Set(sourceTranscript.segments.map(\.chunkIndex)) == [0]
            else {
                throw BenchmarkError.invalidArgument(
                    "reinterpretation requires one successful full-context MOSS roster")
            }
            audioHash = try EvidenceIO.sha256(file: audioURL)
            guard sourceTranscript.audioSHA256 == audioHash else {
                throw BenchmarkError.invalidArgument(
                    "source MOSS transcript/audio SHA-256 mismatch")
            }
            let audio = try AVAudioFile(forReading: audioURL)
            audioDuration =
                Double(audio.length) / audio.processingFormat.sampleRate
            guard let audioDuration,
                abs(audioDuration - config.durationSeconds)
                    <= config.frameStepSeconds
            else {
                throw BenchmarkError.invalidArgument(
                    "reinterpretation requires the exact frozen duration")
            }

            let sourceWindow = MossContextWindow(
                index: 0,
                role: .canonical,
                context: MossSourceInterval(
                    start: 0,
                    end: config.durationSeconds),
                ownership: MossSourceInterval(
                    start: 0,
                    end: config.durationSeconds))
            let occurrences = try sourceTranscript.segments.enumerated().map {
                index, segment in
                guard let speaker = segment.speakerLabel, !speaker.isEmpty,
                    segment.start.isFinite, segment.end.isFinite,
                    segment.start >= 0, segment.start < segment.end
                else {
                    throw BenchmarkError.invalidArgument(
                        "source MOSS transcript contains an invalid segment")
                }
                return MossWindowSegmentOccurrence(
                    id: String(
                        format: "source-full-context-%06d", index),
                    windowIndex: 0,
                    start: min(segment.start, config.durationSeconds),
                    end: min(segment.end, config.durationSeconds),
                    localSpeakerLabel: speaker,
                    text: segment.text)
            }.filter { $0.start < $0.end }
            let transcript = MossWindowTranscript(
                window: sourceWindow,
                occurrences: occurrences,
                language: nil)
            windowTranscripts = [transcript]

            checkpointPaths = try FileManager.default.contentsOfDirectory(
                at: montageCheckpointDirectoryURL,
                includingPropertiesForKeys: nil
            ).filter {
                $0.pathExtension.lowercased() == "json"
            }.map(\.standardizedFileURL.path).sorted()
            guard !checkpointPaths.isEmpty else {
                throw BenchmarkError.invalidArgument(
                    "montage checkpoint directory is empty")
            }
            let montageTranscripts = try checkpointPaths.map { path in
                let url = URL(fileURLWithPath: path)
                checkpointHashes[path] = try EvidenceIO.sha256(file: url)
                let checkpoint = try EvidenceIO.loadJSON(
                    MossMontageCheckpointRecord.self,
                    from: url)
                guard checkpoint.audioSHA256 == audioHash,
                    checkpoint.sourceTranscriptSHA256
                        == sourceTranscriptHash,
                    checkpoint.transcript.purpose == .localPurity
                else {
                    throw BenchmarkError.invalidArgument(
                        "reused montage checkpoint provenance mismatch")
                }
                return checkpoint.transcript
            }
            reusedMontageIds = montageTranscripts.map(\.id).sorted()

            let inferenceStarted = Date()
            let currentPlans = try MossIdentityMontagePlanner(
                configuration: architecture
            ).planLocalPurity(windowTranscript: transcript)
            let transcriptById = Dictionary(
                uniqueKeysWithValues: montageTranscripts.map {
                    ($0.id, $0)
                })
            guard Set(currentPlans.map(\.id)) == Set(transcriptById.keys)
            else {
                throw BenchmarkError.invalidArgument(
                    "reused montage IDs do not match the v5 deterministic plan")
            }
            for plan in currentPlans {
                guard let existing = transcriptById[plan.id],
                    existing.purpose == plan.purpose,
                    existing.foldIndex == plan.foldIndex,
                    existing.items.count == plan.items.count,
                    zip(existing.items, plan.items).allSatisfy({
                        $0.id == $1.id
                            && $0.role == $1.role
                            && $0.expectedIdentityId
                                == $1.expectedIdentityId
                            && $0.occurrenceId == $1.occurrenceId
                            && $0.source == $1.source
                            && $0.sourceContext == $1.sourceContext
                    })
                else {
                    throw BenchmarkError.invalidArgument(
                        "reused montage provenance does not match v5 plan \(plan.id)")
                }
            }
            localPurity = try MossCategoricalPurityInterpreter().interpretLocal(
                windowTranscripts: windowTranscripts,
                montageTranscripts: montageTranscripts)
            guard let localPurity else {
                throw BenchmarkError.invalidArgument(
                    "deferred local interpretation returned no result")
            }
            problem = try MossSameSourceEvidenceBuilder().build(
                windowTranscripts: windowTranscripts,
                localPurity: localPurity)
            guard let problem else {
                throw BenchmarkError.invalidArgument(
                    "deferred speaker-path problem was not constructed")
            }
            resolution = try MossSpeakerPathConstraintSolver().solve(
                problem)
            guard let resolution else {
                throw BenchmarkError.invalidArgument(
                    "deferred speaker-path problem was not resolved")
            }
            hypothesis = problem.occurrences.map { occurrence in
                DiarizedSpeakerTurn(
                    speakerId:
                        resolution.speakerIdByOccurrence[occurrence.id]!,
                    start: occurrence.start,
                    end: occurrence.end)
            }
            wallSeconds = Date().timeIntervalSince(inferenceStarted)
        } catch {
            caughtError = error
        }

        let record = MossSpeakerPathRawRecord(
            schemaVersion: 2,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            pipelineStage: pipelineStage,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            architectureConfigPath: architectureConfigURL.path,
            architectureConfigSHA256: architectureHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(
                workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds: audioDuration,
            modelRepo: MossTranscriber.defaultRepo,
            sourceTranscriptPath: sourceTranscriptURL.path,
            sourceTranscriptSHA256: sourceTranscriptHash,
            resumeSourcePath: nil,
            resumeSourceSHA256: nil,
            reusedMontageTranscriptIds: reusedMontageIds,
            montageCheckpointPaths: checkpointPaths,
            montageCheckpointSHA256: checkpointHashes,
            windowTranscripts: windowTranscripts,
            partialMontageTranscripts: [],
            localPurity: localPurity,
            pathProblem: problem,
            pathResolution: resolution,
            globalPurity: nil,
            boundaryResolutionAudits: nil,
            hypothesisTurns: hypothesis,
            progress: [],
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map(BenchmarkRuntime.errorDescription))
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

/// Executes one frozen observer context as one full-context MOSS invocation.
public enum MossObserverWindowInferenceRunner {
    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        windowIndex: Int,
        outputURL: URL,
        runId: String,
        attemptId: String,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self, from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            MossSpeakerPathConfiguration.self,
            from: architectureConfigURL)
        try architecture.validate()
        guard windowIndex > 0,
            windowIndex <= architecture.observerContextsForOneHour.count
        else {
            throw BenchmarkError.invalidArgument(
                "observer window index must address the frozen observer roster")
        }
        let window = MossContextWindow(
            index: windowIndex,
            role: .observer,
            context:
                architecture.observerContextsForOneHour[windowIndex - 1],
            ownership: nil)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(
            file: architectureConfigURL)
        let specURL = configURL.deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")
        var audioHash: String?
        var audioDuration: Double?
        var transcript: MossWindowTranscript?
        var wallSeconds: Double?
        var caughtError: Error?
        var inferenceStarted = false
        let transcriber = MossTranscriber(idleUnloadMinutes: 0)

        do {
            audioHash = try EvidenceIO.sha256(file: audioURL)
            let audio = try AVAudioFile(forReading: audioURL)
            audioDuration =
                Double(audio.length) / audio.processingFormat.sampleRate
            guard let audioDuration,
                abs(audioDuration - config.durationSeconds)
                    <= config.frameStepSeconds,
                window.context.end <= audioDuration
                    + config.frameStepSeconds
            else {
                throw BenchmarkError.invalidArgument(
                    "observer inference requires the exact frozen source audio")
            }
            let started = Date()
            inferenceStarted = true
            transcript = try await MossContextWindowInferrer(
                transcriber: transcriber
            ).infer(
                audioURL: audioURL,
                window: window,
                options: TranscriptionOptions(
                    chunkDuration:
                        window.context.end - window.context.start + 1,
                    temperature: architecture.temperature))
            wallSeconds = Date().timeIntervalSince(started)
            await transcriber.unload()
        } catch {
            caughtError = error
            if inferenceStarted {
                await transcriber.unload()
            }
        }

        let record = MossObserverWindowRawRecord(
            schemaVersion: 1,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            architectureConfigPath: architectureConfigURL.path,
            architectureConfigSHA256: architectureHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(
                workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds: audioDuration,
            modelRepo: MossTranscriber.defaultRepo,
            window: window,
            transcript: transcript,
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map(BenchmarkRuntime.errorDescription))
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

/// Combines one audited canonical context and two independent observer contexts,
/// solves the exact same-source path lattice, and applies only globally supported
/// deferred boundaries.
public enum MossObserverPathAggregationRunner {
    public static let pipelineStage =
        "multi-context-deferred-boundary-development-probe-v1"

    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        canonicalRawURL: URL,
        firstObserverTranscriptURL: URL,
        secondObserverRawURL: URL,
        outputURL: URL,
        runId: String,
        attemptId: String,
        workspaceURL: URL
    ) throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self, from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            MossSpeakerPathConfiguration.self,
            from: architectureConfigURL)
        try architecture.validate()
        let canonicalRaw = try EvidenceIO.loadJSON(
            MossSpeakerPathRawRecord.self,
            from: canonicalRawURL)
        let firstObserverSource = try EvidenceIO.loadJSON(
            MossTranscriptRawRecord.self,
            from: firstObserverTranscriptURL)
        let secondObserverRaw = try EvidenceIO.loadJSON(
            MossObserverWindowRawRecord.self,
            from: secondObserverRawURL)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(
            file: architectureConfigURL)
        let canonicalRawHash = try EvidenceIO.sha256(
            file: canonicalRawURL)
        let specURL = configURL.deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")

        var caughtError: Error?
        var integratedPurity: MossLocalLabelPurityResult?
        var problem: MossSpeakerPathProblem?
        var resolution: MossSpeakerPathResolution?
        var boundaryAudits: [MossBoundaryResolutionAudit] = []
        var hypothesis: [DiarizedSpeakerTurn] = []
        var windowTranscripts: [MossWindowTranscript] = []
        var wallSeconds: Double?
        let audioHash = try? EvidenceIO.sha256(file: audioURL)

        do {
            guard canonicalRaw.status == .succeeded,
                canonicalRaw.experimentId == config.experimentId,
                canonicalRaw.configSHA256 == configHash,
                canonicalRaw.architectureConfigSHA256
                    == architectureHash,
                canonicalRaw.audioSHA256 == audioHash,
                canonicalRaw.windowTranscripts.count == 1,
                let canonicalPurity = canonicalRaw.localPurity
            else {
                throw BenchmarkError.invalidArgument(
                    "canonical deferred-boundary raw provenance mismatch")
            }
            guard firstObserverSource.status == .succeeded,
                firstObserverSource.audioSHA256 == audioHash,
                secondObserverRaw.status == .succeeded,
                secondObserverRaw.audioSHA256 == audioHash,
                secondObserverRaw.configSHA256 == configHash,
                secondObserverRaw.architectureConfigSHA256
                    == architectureHash,
                let secondObserverTranscript =
                    secondObserverRaw.transcript
            else {
                throw BenchmarkError.invalidArgument(
                    "observer raw provenance mismatch")
            }
            let observerContexts =
                architecture.observerContextsForOneHour
            guard observerContexts.count == 2,
                secondObserverRaw.window.index == 2,
                secondObserverRaw.window.context == observerContexts[1]
            else {
                throw BenchmarkError.invalidArgument(
                    "second observer does not match the frozen context")
            }

            let firstSegments = firstObserverSource.segments.filter {
                $0.chunkIndex == 0
            }
            guard !firstSegments.isEmpty else {
                throw BenchmarkError.invalidArgument(
                    "first observer source has no chunk-0 full-context roster")
            }
            let firstWindow = MossContextWindow(
                index: 1,
                role: .observer,
                context: observerContexts[0],
                ownership: nil)
            let firstOccurrences = try firstSegments.enumerated().map {
                index, segment in
                guard let speaker = segment.speakerLabel, !speaker.isEmpty,
                    segment.start.isFinite, segment.end.isFinite
                else {
                    throw BenchmarkError.invalidArgument(
                        "first observer contains an invalid segment")
                }
                return MossWindowSegmentOccurrence(
                    id: String(
                        format: "observer-001-occurrence-%06d", index),
                    windowIndex: 1,
                    start: max(firstWindow.context.start, segment.start),
                    end: min(firstWindow.context.end, segment.end),
                    localSpeakerLabel: speaker,
                    text: segment.text)
            }.filter { $0.start < $0.end }
            let firstObserverTranscript = MossWindowTranscript(
                window: firstWindow,
                occurrences: firstOccurrences,
                language: nil)
            let canonicalTranscript = canonicalRaw.windowTranscripts[0]
            windowTranscripts = [
                canonicalTranscript,
                firstObserverTranscript,
                secondObserverTranscript,
            ]

            let started = Date()
            integratedPurity = try MossObserverTranscriptIntegrator()
                .integrate(
                    canonicalPurity: canonicalPurity,
                    canonicalTranscript: canonicalTranscript,
                    observerTranscripts: [
                        firstObserverTranscript,
                        secondObserverTranscript,
                    ])
            guard let integratedPurity else {
                throw BenchmarkError.invalidArgument(
                    "observer purity integration returned no result")
            }
            problem = try MossSameSourceEvidenceBuilder().build(
                windowTranscripts: windowTranscripts,
                localPurity: integratedPurity)
            guard let problem else {
                throw BenchmarkError.invalidArgument(
                    "observer path problem was not constructed")
            }
            resolution = try MossSpeakerPathConstraintSolver().solve(
                problem)
            guard let resolution else {
                throw BenchmarkError.invalidArgument(
                    "observer path problem was not resolved")
            }
            boundaryAudits = try MossDeferredBoundaryResolver().resolve(
                canonicalOccurrences: canonicalTranscript.occurrences,
                problem: problem,
                resolution: resolution)
            hypothesis = boundaryAudits.flatMap(\.resolvedSegments).map {
                DiarizedSpeakerTurn(
                    speakerId: $0.speakerId,
                    start: $0.start,
                    end: $0.end)
            }
            wallSeconds = Date().timeIntervalSince(started)
        } catch {
            caughtError = error
        }

        let record = MossSpeakerPathRawRecord(
            schemaVersion: 2,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            pipelineStage: pipelineStage,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            architectureConfigPath: architectureConfigURL.path,
            architectureConfigSHA256: architectureHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(
                workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds: canonicalRaw.audioDurationSeconds,
            modelRepo: MossTranscriber.defaultRepo,
            sourceTranscriptPath:
                canonicalRaw.sourceTranscriptPath,
            sourceTranscriptSHA256:
                canonicalRaw.sourceTranscriptSHA256,
            resumeSourcePath: canonicalRawURL.path,
            resumeSourceSHA256: canonicalRawHash,
            reusedMontageTranscriptIds:
                canonicalRaw.reusedMontageTranscriptIds,
            montageCheckpointPaths:
                canonicalRaw.montageCheckpointPaths,
            montageCheckpointSHA256:
                canonicalRaw.montageCheckpointSHA256,
            windowTranscripts: windowTranscripts,
            partialMontageTranscripts: [],
            localPurity: integratedPurity,
            pathProblem: problem,
            pathResolution: resolution,
            globalPurity: nil,
            boundaryResolutionAudits: boundaryAudits,
            hypothesisTurns: hypothesis,
            progress: [],
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map(BenchmarkRuntime.errorDescription))
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

/// Continues a stable multi-context path lattice through two independent,
/// path-conditioned MOSS occurrence audits.
public enum MossGlobalPathAuditContinuationRunner {
    public static let pipelineStage =
        "two-pass-global-path-audit-development-probe-v1"

    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        multiContextRawURL: URL,
        resumeRawURL: URL?,
        outputURL: URL,
        runId: String,
        attemptId: String,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self, from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            MossSpeakerPathConfiguration.self,
            from: architectureConfigURL)
        try architecture.validate()
        let input = try EvidenceIO.loadJSON(
            MossSpeakerPathRawRecord.self,
            from: multiContextRawURL)
        let resume = try resumeRawURL.map {
            try EvidenceIO.loadJSON(
                MossSpeakerPathRawRecord.self, from: $0)
        }
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(
            file: architectureConfigURL)
        let inputHash = try EvidenceIO.sha256(file: multiContextRawURL)
        let specURL = configURL.deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")

        var globalPurity: MossGlobalPathPurityResult?
        var finalResolution = input.pathResolution
        var boundaryAudits: [MossBoundaryResolutionAudit] = []
        var hypothesis: [DiarizedSpeakerTurn] = []
        var partialMontages: [MossIdentityMontageTranscript] = []
        var checkpointPaths = resume?.montageCheckpointPaths ?? []
        var checkpointHashes = resume?.montageCheckpointSHA256 ?? [:]
        var reusedMontageIds: [String] = []
        var wallSeconds: Double?
        var caughtError: Error?
        var checkpointWriter: MossMontageCheckpointWriter?
        var inferenceStarted = false
        var inferenceStartedAt: Date?
        let transcriber = MossTranscriber(idleUnloadMinutes: 0)

        do {
            guard input.status == .succeeded,
                input.experimentId == config.experimentId,
                input.configSHA256 == configHash,
                input.audioPath == audioURL.path,
                let audioHash = input.audioSHA256,
                audioHash == (try EvidenceIO.sha256(file: audioURL)),
                let sourceTranscriptHash =
                    input.sourceTranscriptSHA256,
                let problem = input.pathProblem,
                let resolution = input.pathResolution,
                resolution.diagnostics.stableObserverPathCount >= 1,
                !input.windowTranscripts.isEmpty
            else {
                throw BenchmarkError.invalidArgument(
                    "global audit input is not a successful stable multi-context path raw")
            }
            if let resume {
                guard resume.status == .failed,
                    resume.pipelineStage == pipelineStage,
                    resume.configSHA256 == configHash,
                    resume.architectureConfigSHA256
                        == architectureHash,
                    resume.audioSHA256 == input.audioSHA256,
                    resume.resumeSourceSHA256 == inputHash
                else {
                    throw BenchmarkError.invalidArgument(
                        "global audit resume provenance mismatch")
                }
            }

            let plans = try MossGlobalPurityMontagePlanner(
                configuration: architecture
            ).plan(problem: problem, resolution: resolution)
            var existingTranscripts: [MossIdentityMontageTranscript] =
                resume?.partialMontageTranscripts ?? []
            if existingTranscripts.isEmpty,
                let paths = resume?.montageCheckpointPaths
            {
                let hashes = resume?.montageCheckpointSHA256 ?? [:]
                existingTranscripts = try paths.sorted().map { path in
                    let url = URL(fileURLWithPath: path)
                    guard hashes[path]
                        == (try EvidenceIO.sha256(file: url))
                    else {
                        throw BenchmarkError.invalidArgument(
                            "global audit checkpoint SHA-256 mismatch")
                    }
                    let checkpoint = try EvidenceIO.loadJSON(
                        MossMontageCheckpointRecord.self,
                        from: url)
                    guard checkpoint.pipelineStage == pipelineStage,
                        checkpoint.configSHA256 == configHash,
                        checkpoint.architectureConfigSHA256
                            == architectureHash,
                        checkpoint.audioSHA256 == audioHash,
                        checkpoint.sourceTranscriptSHA256
                            == sourceTranscriptHash
                    else {
                        throw BenchmarkError.invalidArgument(
                            "global audit checkpoint provenance mismatch")
                    }
                    return checkpoint.transcript
                }
            }
            let existingById = Dictionary(
                uniqueKeysWithValues: existingTranscripts.map {
                    ($0.id, $0)
                })
            reusedMontageIds = existingById.keys.sorted()
            let planById = Dictionary(
                uniqueKeysWithValues: plans.map { ($0.id, $0) })
            guard Set(existingById.keys).isSubset(of: Set(planById.keys))
            else {
                throw BenchmarkError.invalidArgument(
                    "global audit resume contains an obsolete montage")
            }
            for (id, existing) in existingById {
                let plan = planById[id]!
                guard existing.purpose == plan.purpose,
                    existing.foldIndex == plan.foldIndex,
                    existing.auditPassIndex == plan.auditPassIndex,
                    existing.items.count == plan.items.count,
                    zip(existing.items, plan.items).allSatisfy({
                        $0.id == $1.id
                            && $0.role == $1.role
                            && $0.expectedIdentityId
                                == $1.expectedIdentityId
                            && $0.occurrenceId == $1.occurrenceId
                            && $0.source == $1.source
                            && $0.sourceContext == $1.sourceContext
                    })
                else {
                    throw BenchmarkError.invalidArgument(
                        "global audit resume plan mismatch: \(id)")
                }
            }

            let checkpointDirectory =
                outputURL.deletingLastPathComponent()
                .appendingPathComponent("montages")
                .appendingPathComponent(
                    outputURL.deletingPathExtension()
                        .lastPathComponent)
            let writer = MossMontageCheckpointWriter(
                directory: checkpointDirectory,
                experimentId: config.experimentId,
                runId: runId,
                attemptId: attemptId,
                pipelineStage: pipelineStage,
                configSHA256: configHash,
                architectureConfigSHA256: architectureHash,
                audioSHA256: audioHash,
                sourceTranscriptSHA256: sourceTranscriptHash)
            checkpointWriter = writer
            let runner = MossIdentityMontageRunner(
                transcriber: transcriber,
                configuration: architecture)
            let inferenceStart = Date()
            inferenceStartedAt = inferenceStart
            var transcripts: [MossIdentityMontageTranscript] = []
            for plan in plans {
                if let existing = existingById[plan.id] {
                    transcripts.append(existing)
                    partialMontages = transcripts
                    continue
                }
                inferenceStarted = true
                do {
                    let transcript = try await runner.run(
                        audioURL: audioURL,
                        plan: plan)
                    try await writer.write(transcript)
                    transcripts.append(transcript)
                    partialMontages = transcripts
                } catch let failure
                    as MossIdentityMontageObservationFailure
                {
                    try await writer.write(failure.transcript)
                    transcripts.append(failure.transcript)
                    partialMontages = transcripts
                    throw failure
                }
            }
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
            globalPurity = try MossGlobalPurityMontageInterpreter()
                .interpret(
                    canonicalOccurrenceIds:
                        Set(canonicalOccurrences.map(\.id)),
                    montageTranscripts: transcripts)
            guard let globalPurity else {
                throw BenchmarkError.invalidArgument(
                    "global purity interpreter returned no result")
            }
            var updatedResolution = resolution
            updatedResolution.speakerIdByOccurrence.merge(
                globalPurity.resolvedSpeakerIdByOccurrence
            ) { _, audited in audited }
            updatedResolution.diagnostics.globalPurityOutlierCount =
                globalPurity.audits.filter {
                    $0.disposition != .inlier
                }.count
            finalResolution = updatedResolution
            boundaryAudits = try MossDeferredBoundaryResolver().resolve(
                canonicalOccurrences: canonicalOccurrences,
                problem: problem,
                resolution: updatedResolution)
            hypothesis = boundaryAudits.flatMap(\.resolvedSegments).map {
                DiarizedSpeakerTurn(
                    speakerId: $0.speakerId,
                    start: $0.start,
                    end: $0.end)
            }
            wallSeconds = Date().timeIntervalSince(inferenceStart)
            if inferenceStarted { await transcriber.unload() }
        } catch {
            caughtError = error
            if let inferenceStartedAt {
                wallSeconds = Date().timeIntervalSince(inferenceStartedAt)
            }
            if inferenceStarted { await transcriber.unload() }
        }
        if let writer = checkpointWriter {
            let snapshot = await writer.snapshot()
            checkpointPaths = Array(
                Set(checkpointPaths).union(snapshot.paths)
            ).sorted()
            checkpointHashes.merge(snapshot.hashes) {
                existing, new in
                precondition(existing == new)
                return existing
            }
        }

        let record = MossSpeakerPathRawRecord(
            schemaVersion: 3,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            pipelineStage: pipelineStage,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            architectureConfigPath: architectureConfigURL.path,
            architectureConfigSHA256: architectureHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(
                workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: input.audioSHA256,
            audioDurationSeconds: input.audioDurationSeconds,
            modelRepo: MossTranscriber.defaultRepo,
            sourceTranscriptPath: input.sourceTranscriptPath,
            sourceTranscriptSHA256: input.sourceTranscriptSHA256,
            resumeSourcePath: multiContextRawURL.path,
            resumeSourceSHA256: inputHash,
            reusedMontageTranscriptIds: reusedMontageIds,
            montageCheckpointPaths: checkpointPaths,
            montageCheckpointSHA256: checkpointHashes,
            windowTranscripts: input.windowTranscripts,
            partialMontageTranscripts: partialMontages,
            localPurity: input.localPurity,
            pathProblem: input.pathProblem,
            pathResolution: finalResolution,
            globalPurity: globalPurity,
            boundaryResolutionAudits: boundaryAudits,
            hypothesisTurns: hypothesis,
            progress: [],
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map(BenchmarkRuntime.errorDescription))
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

/// Reconstructs global speaker paths inside uninterrupted long MOSS contexts with
/// two disjoint cross-fit anchor banks.
public enum MossAnchoredContextContinuationRunner {
    public static let pipelineStage =
        "full-hour-anchored-context-path-development-probe-v2"

    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        multiContextRawURL: URL,
        resumeRawURL: URL?,
        outputURL: URL,
        runId: String,
        attemptId: String,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(
            atPath: outputURL.path)
        else {
            throw BenchmarkError.outputAlreadyExists(
                outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self,
            from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            MossSpeakerPathConfiguration.self,
            from: architectureConfigURL)
        try architecture.validate()
        let input = try EvidenceIO.loadJSON(
            MossSpeakerPathRawRecord.self,
            from: multiContextRawURL)
        let resume = try resumeRawURL.map {
            try EvidenceIO.loadJSON(
                MossSpeakerPathRawRecord.self,
                from: $0)
        }
        let configHash = try EvidenceIO.sha256(
            file: configURL)
        let architectureHash = try EvidenceIO.sha256(
            file: architectureConfigURL)
        let inputHash = try EvidenceIO.sha256(
            file: multiContextRawURL)
        let audioHash = try EvidenceIO.sha256(file: audioURL)
        let specURL = configURL.deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")

        var anchoredResult: MossAnchoredContextPathResult?
        var finalResolution = input.pathResolution
        var boundaryAudits: [MossBoundaryResolutionAudit] = []
        var hypothesis: [DiarizedSpeakerTurn] = []
        var partialTranscripts =
            resume?.partialAnchoredContextTranscripts ?? []
        var checkpointPaths =
            resume?.montageCheckpointPaths ?? []
        var checkpointHashes =
            resume?.montageCheckpointSHA256 ?? [:]
        var reusedTranscriptIds: [String] = []
        var wallSeconds: Double?
        var caughtError: Error?
        var writer: MossAnchoredContextCheckpointWriter?
        var inferenceStarted = false
        var inferenceStartedAt: Date?
        let transcriber = MossTranscriber(
            idleUnloadMinutes: 0)

        do {
            guard input.status == .succeeded,
                input.experimentId == config.experimentId,
                input.configSHA256 == configHash,
                input.audioPath == audioURL.path,
                input.audioSHA256 == audioHash,
                let sourceTranscriptHash =
                    input.sourceTranscriptSHA256,
                let problem = input.pathProblem,
                let preliminary = input.pathResolution,
                preliminary.diagnostics
                    .stableObserverPathCount >= 1,
                input.windowTranscripts.count == 3
            else {
                throw BenchmarkError.invalidArgument(
                    "anchored context input is not a successful multi-context raw")
            }
            if let resume {
                guard resume.status == .failed,
                    resume.pipelineStage == pipelineStage,
                    resume.configSHA256 == configHash,
                    resume.architectureConfigSHA256
                        == architectureHash,
                    resume.audioSHA256 == audioHash,
                    resume.resumeSourceSHA256 == inputHash
                else {
                    throw BenchmarkError.invalidArgument(
                        "anchored context resume provenance mismatch")
                }
            }

            let plans = try MossAnchoredContextPlanner(
                configuration: architecture
            ).plan(problem: problem, resolution: preliminary)
            var existing = partialTranscripts
            if existing.isEmpty,
                let paths = resume?.montageCheckpointPaths
            {
                let hashes =
                    resume?.montageCheckpointSHA256 ?? [:]
                existing = try paths.sorted().map { path in
                    let url = URL(fileURLWithPath: path)
                    guard
                        hashes[path]
                            == (try EvidenceIO.sha256(file: url))
                    else {
                        throw BenchmarkError.invalidArgument(
                            "anchored context checkpoint SHA-256 mismatch")
                    }
                    let checkpoint = try EvidenceIO.loadJSON(
                        MossAnchoredContextCheckpointRecord.self,
                        from: url)
                    guard
                        checkpoint.pipelineStage == pipelineStage,
                        checkpoint.configSHA256 == configHash,
                        checkpoint.architectureConfigSHA256
                            == architectureHash,
                        checkpoint.audioSHA256 == audioHash,
                        checkpoint.sourceTranscriptSHA256
                            == sourceTranscriptHash
                    else {
                        throw BenchmarkError.invalidArgument(
                            "anchored context checkpoint provenance mismatch")
                    }
                    return checkpoint.transcript
                }
            }
            let existingById = Dictionary(
                uniqueKeysWithValues: existing.map {
                    ($0.id, $0)
                })
            reusedTranscriptIds = existingById.keys.sorted()
            let planById = Dictionary(
                uniqueKeysWithValues: plans.map {
                    ($0.id, $0)
                })
            guard Set(existingById.keys).isSubset(
                of: Set(planById.keys))
            else {
                throw BenchmarkError.invalidArgument(
                    "anchored context resume contains obsolete plan")
            }
            for (id, transcript) in existingById {
                let plan = planById[id]!
                guard
                    transcript.sourceWindow
                        == plan.sourceWindow,
                    transcript.foldIndex == plan.foldIndex,
                    transcript.auditPassIndex
                        == plan.auditPassIndex,
                    transcript.anchorItems.count
                        == plan.anchorItems.count,
                    transcript.targetOccurrences
                        == plan.targetOccurrences,
                    zip(
                        transcript.anchorItems,
                        plan.anchorItems
                    ).allSatisfy({
                        $0.id == $1.id
                            && $0.occurrenceId
                                == $1.occurrenceId
                            && $0.expectedIdentityId
                                == $1.expectedIdentityId
                            && $0.source == $1.source
                    })
                else {
                    throw BenchmarkError.invalidArgument(
                        "anchored context resume plan mismatch: \(id)")
                }
            }

            let checkpointDirectory =
                outputURL.deletingLastPathComponent()
                .appendingPathComponent("montages")
                .appendingPathComponent(
                    outputURL.deletingPathExtension()
                        .lastPathComponent)
            let checkpointWriter =
                MossAnchoredContextCheckpointWriter(
                    directory: checkpointDirectory,
                    experimentId: config.experimentId,
                    runId: runId,
                    attemptId: attemptId,
                    pipelineStage: pipelineStage,
                    configSHA256: configHash,
                    architectureConfigSHA256:
                        architectureHash,
                    audioSHA256: audioHash,
                    sourceTranscriptSHA256:
                        sourceTranscriptHash)
            writer = checkpointWriter
            let runner = MossAnchoredContextRunner(
                transcriber: transcriber,
                configuration: architecture)
            let inferenceStart = Date()
            inferenceStartedAt = inferenceStart
            var transcripts: [MossAnchoredContextTranscript] = []
            for plan in plans {
                if let transcript = existingById[plan.id] {
                    transcripts.append(transcript)
                    partialTranscripts = transcripts
                    continue
                }
                inferenceStarted = true
                do {
                    let transcript = try await runner.run(
                        audioURL: audioURL,
                        plan: plan)
                    try await checkpointWriter.write(transcript)
                    transcripts.append(transcript)
                    partialTranscripts = transcripts
                } catch let failure
                    as MossAnchoredContextObservationFailure
                {
                    try await checkpointWriter.write(
                        failure.transcript)
                    transcripts.append(failure.transcript)
                    partialTranscripts = transcripts
                    throw failure
                }
            }
            let windowByIndex = Dictionary(
                uniqueKeysWithValues: problem.windows.map {
                    ($0.index, $0)
                })
            let canonicalOccurrences =
                problem.occurrences.filter { occurrence in
                    guard
                        let window =
                            windowByIndex[
                                occurrence.windowIndex],
                        window.role == .canonical,
                        let ownership = window.ownership
                    else { return false }
                    let midpoint =
                        (occurrence.start + occurrence.end) / 2
                    return midpoint >= ownership.start
                        && midpoint <= ownership.end
                }
            anchoredResult =
                try MossAnchoredContextInterpreter().interpret(
                    canonicalOccurrenceIds:
                        Set(canonicalOccurrences.map(\.id)),
                    preliminarySpeakerIdByOccurrence:
                        preliminary
                        .speakerIdByOccurrence,
                    transcripts: transcripts)
            guard let anchoredResult else {
                throw BenchmarkError.invalidArgument(
                    "anchored context interpreter returned no result")
            }
            var updatedResolution = preliminary
            updatedResolution.speakerIdByOccurrence.merge(
                anchoredResult
                    .resolvedSpeakerIdByOccurrence
            ) { _, audited in audited }
            updatedResolution.diagnostics
                .globalPurityOutlierCount =
                anchoredResult.audits.filter {
                    $0.disposition != .inlier
                }.count
            finalResolution = updatedResolution
            boundaryAudits =
                try MossDeferredBoundaryResolver().resolve(
                    canonicalOccurrences:
                        canonicalOccurrences,
                    problem: problem,
                    resolution: updatedResolution)
            hypothesis = boundaryAudits
                .flatMap(\.resolvedSegments).map {
                    DiarizedSpeakerTurn(
                        speakerId: $0.speakerId,
                        start: $0.start,
                        end: $0.end)
                }
            wallSeconds =
                Date().timeIntervalSince(inferenceStart)
            if inferenceStarted { await transcriber.unload() }
        } catch {
            caughtError = error
            if let inferenceStartedAt {
                wallSeconds =
                    Date().timeIntervalSince(inferenceStartedAt)
            }
            if inferenceStarted { await transcriber.unload() }
        }
        if let writer {
            let snapshot = await writer.snapshot()
            checkpointPaths = Array(
                Set(checkpointPaths).union(snapshot.paths)
            ).sorted()
            checkpointHashes.merge(snapshot.hashes) {
                existing, new in
                precondition(existing == new)
                return existing
            }
        }

        let record = MossSpeakerPathRawRecord(
            schemaVersion: 5,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            pipelineStage: pipelineStage,
            status:
                caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            architectureConfigPath:
                architectureConfigURL.path,
            architectureConfigSHA256: architectureHash,
            specSHA256:
                try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(
                workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds:
                input.audioDurationSeconds,
            modelRepo: MossTranscriber.defaultRepo,
            sourceTranscriptPath:
                input.sourceTranscriptPath,
            sourceTranscriptSHA256:
                input.sourceTranscriptSHA256,
            resumeSourcePath: multiContextRawURL.path,
            resumeSourceSHA256: inputHash,
            reusedMontageTranscriptIds:
                reusedTranscriptIds,
            montageCheckpointPaths: checkpointPaths,
            montageCheckpointSHA256: checkpointHashes,
            windowTranscripts: input.windowTranscripts,
            partialMontageTranscripts: [],
            localPurity: input.localPurity,
            pathProblem: input.pathProblem,
            pathResolution: finalResolution,
            globalPurity: input.globalPurity,
            anchoredContextPath: anchoredResult,
            partialAnchoredContextTranscripts:
                partialTranscripts,
            boundaryResolutionAudits: boundaryAudits,
            hypothesisTurns: hypothesis,
            progress: [],
            inferenceWallSeconds: wallSeconds,
            error:
                caughtError.map(
                    BenchmarkRuntime.errorDescription))
        try EvidenceIO.writeJSON(
            record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

public enum MossSpeakerPathDevelopmentScorer {
    public static func score(
        configURL: URL,
        inferenceRawURL: URL,
        referenceRTTMURL: URL,
        outputURL: URL
    ) throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self, from: configURL)
        let raw = try EvidenceIO.loadJSON(
            MossSpeakerPathRawRecord.self, from: inferenceRawURL)
        guard raw.status == .succeeded,
            raw.experimentId == config.experimentId,
            !raw.hypothesisTurns.isEmpty
        else {
            throw BenchmarkError.failedRawRecord(
                raw.error ?? "MOSS speaker-path inference did not succeed")
        }
        let reference = try RTTM.parse(
            url: referenceRTTMURL,
            limitSeconds: config.durationSeconds)
        let referenceSpeakerCount = Set(reference.map(\.speakerId)).count
        guard referenceSpeakerCount >= config.minimumReferenceSpeakers else {
            throw BenchmarkError.insufficientSpeakers(
                actual: referenceSpeakerCount,
                required: config.minimumReferenceSpeakers)
        }
        let evaluation = try DiarizationEvaluator.evaluate(
            reference: reference,
            hypothesis: raw.hypothesisTurns,
            durationSeconds: config.durationSeconds,
            frameStepSeconds: config.frameStepSeconds,
            collarSeconds: config.collarSeconds,
            ignoreReferenceOverlap: config.ignoreReferenceOverlap)
        let record = MossSpeakerPathDevelopmentScoreRecord(
            schemaVersion: 1,
            experimentId: raw.experimentId,
            runId: raw.runId,
            attemptId: raw.attemptId,
            pipelineStage: raw.pipelineStage,
            inferenceRawPath: inferenceRawURL.path,
            inferenceRawSHA256: try EvidenceIO.sha256(file: inferenceRawURL),
            referenceRTTMPath: referenceRTTMURL.path,
            referenceRTTMSHA256: try EvidenceIO.sha256(file: referenceRTTMURL),
            referenceAvailableAtInference: false,
            evaluation: evaluation,
            scoredAt: EvidenceIO.now())
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
    }
}

/// Continues a successful, reference-free local-purity record through the mandatory
/// bidirectional MOSS path aggregation stage.
public enum MossSpeakerPathContinuationRunner {
    public static let pipelineStage =
        "bidirectional-speaker-path-development-probe-v1"

    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        localPurityRawURL: URL,
        outputURL: URL,
        runId: String,
        attemptId: String,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(
            DiarizationBenchmarkConfig.self,
            from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            MossSpeakerPathConfiguration.self,
            from: architectureConfigURL)
        try architecture.validate()
        let input = try EvidenceIO.loadJSON(
            MossSpeakerPathRawRecord.self,
            from: localPurityRawURL)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(
            file: architectureConfigURL)
        let inputHash = try EvidenceIO.sha256(file: localPurityRawURL)
        let specURL = configURL.deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")

        var problem: MossSpeakerPathProblem?
        var resolution: MossSpeakerPathResolution?
        var hypothesis: [DiarizedSpeakerTurn] = []
        var wallSeconds: Double?
        var caughtError: Error?
        let transcriber = MossTranscriber(idleUnloadMinutes: 0)

        do {
            guard input.status == .succeeded,
                input.experimentId == config.experimentId,
                input.configSHA256 == configHash,
                input.architectureConfigSHA256 == architectureHash,
                input.audioPath == audioURL.path,
                let localPurity = input.localPurity,
                !input.windowTranscripts.isEmpty
            else {
                throw BenchmarkError.invalidArgument(
                    "local-purity raw is not a successful matching input")
            }
            let audioHash = try EvidenceIO.sha256(file: audioURL)
            guard input.audioSHA256 == audioHash else {
                throw BenchmarkError.invalidArgument(
                    "local-purity raw/audio SHA-256 mismatch")
            }
            problem = try MossSameSourceEvidenceBuilder().build(
                windowTranscripts: input.windowTranscripts,
                localPurity: localPurity)
            let inferenceStarted = Date()
            problem = try await MossGlobalSpeakerPathProblemBuilder(
                transcriber: transcriber,
                configuration: architecture
            ).build(
                audioURL: audioURL,
                windowTranscripts: input.windowTranscripts,
                localPurity: localPurity)
            guard let solvedProblem = problem else {
                throw BenchmarkError.invalidArgument(
                    "speaker-path problem was not constructed")
            }
            resolution = try MossSpeakerPathConstraintSolver().solve(
                solvedProblem)
            guard let resolution else {
                throw BenchmarkError.invalidArgument(
                    "speaker-path problem was not resolved")
            }
            hypothesis = solvedProblem.occurrences.map { occurrence in
                DiarizedSpeakerTurn(
                    speakerId:
                        resolution.speakerIdByOccurrence[occurrence.id]!,
                    start: occurrence.start,
                    end: occurrence.end)
            }
            wallSeconds = Date().timeIntervalSince(inferenceStarted)
            await transcriber.unload()
        } catch {
            caughtError = error
            await transcriber.unload()
        }

        let record = MossSpeakerPathRawRecord(
            schemaVersion: 2,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            pipelineStage: pipelineStage,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            architectureConfigPath: architectureConfigURL.path,
            architectureConfigSHA256: architectureHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(
                workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: input.audioSHA256,
            audioDurationSeconds: input.audioDurationSeconds,
            modelRepo: MossTranscriber.defaultRepo,
            sourceTranscriptPath: input.sourceTranscriptPath,
            sourceTranscriptSHA256: input.sourceTranscriptSHA256,
            resumeSourcePath: localPurityRawURL.path,
            resumeSourceSHA256: inputHash,
            reusedMontageTranscriptIds:
                input.localPurity?.montageTranscripts.map(\.id).sorted(),
            montageCheckpointPaths: nil,
            montageCheckpointSHA256: nil,
            windowTranscripts: input.windowTranscripts,
            partialMontageTranscripts: [],
            localPurity: input.localPurity,
            pathProblem: problem,
            pathResolution: resolution,
            globalPurity: nil,
            boundaryResolutionAudits: nil,
            hypothesisTurns: hypothesis,
            progress: [],
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map(BenchmarkRuntime.errorDescription))
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}
