import AVFoundation
import Foundation
import MilkTranscribeCore
import MilkTranscribeEngine

public enum MossTranscriptRunner {
    public static func run(
        configURL: URL,
        audioURL: URL,
        outputURL: URL,
        runId: String,
        attemptId: String,
        chunkDurationSeconds: Double,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(DiarizationBenchmarkConfig.self, from: configURL)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let specURL = configURL.deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")
        let progress = HybridProgressLog()
        var audioHash: String?
        var audioDuration: Double?
        var segments: [MossSegment] = []
        var fullText = ""
        var stats: EngineStats?
        var wallSeconds: Double?
        var caughtError: Error?
        let transcriber = MossTranscriber(idleUnloadMinutes: 0)
        let runtimeDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "milk-transcribe-benchmark-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: runtimeDirectory) }

        do {
            audioHash = try EvidenceIO.sha256(file: audioURL)
            let audioFile = try AVAudioFile(forReading: audioURL)
            audioDuration = Double(audioFile.length) / audioFile.fileFormat.sampleRate
            guard let audioDuration, audioDuration + config.frameStepSeconds >= config.durationSeconds else {
                throw BenchmarkError.insufficientDuration(
                    actual: audioDuration ?? 0, required: config.durationSeconds)
            }
            guard chunkDurationSeconds > 0, chunkDurationSeconds.isFinite else {
                throw BenchmarkError.invalidArgument("MOSS chunk duration must be positive")
            }
            let options = TranscriptionOptions(chunkDuration: chunkDurationSeconds)
            let recordingId = UUID().uuidString
            let prepared = try AudioPreparer(dataDirectory: runtimeDirectory)
                .prepare(source: audioURL, recordingId: recordingId)
            let backend = LocalMossTranscriptionBackend(
                transcriber: transcriber,
                dataDirectory: runtimeDirectory)
            let plan = try await EnergyAwareChunkPlanner().plan(
                audioURL: prepared.wavURL,
                durationSeconds: prepared.durationSeconds,
                options: options)
            let started = Date()
            let result = try await ChunkTranscriptionPipeline(backend: backend).transcribe(
                audio: AudioRef(recordingId: recordingId),
                plan: plan,
                durationSeconds: prepared.durationSeconds,
                options: options
            ) { event in
                switch event {
                case .progress(let fraction, _):
                    progress.append(
                        BenchmarkProgress(
                            completed: Int(min(max(fraction, 0), 1) * 1000),
                            total: 1000,
                            recordedAt: EvidenceIO.now()))
                case .partial:
                    break
                case .finished:
                    break
                }
            }
            segments = result.segments
            fullText = result.fullText
            stats = result.stats
            wallSeconds = Date().timeIntervalSince(started)
            guard !segments.isEmpty else { throw MilkTranscribeError.engineReturnedNoResult }
            await transcriber.unload()
        } catch {
            caughtError = error
            await transcriber.unload()
        }

        let record = MossTranscriptRawRecord(
            schemaVersion: 1,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds: audioDuration,
            modelRepo: MossTranscriber.defaultRepo,
            transcriptionOptions: [
                "chunkDurationSeconds": String(chunkDurationSeconds),
                "temperature": "0",
                "oracleSpeakerCount": "none",
                "referenceRTTM": "not available to runner",
            ],
            segments: segments,
            fullText: fullText,
            stats: stats,
            progress: progress.snapshot(),
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map { BenchmarkRuntime.errorDescription($0) })
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

public enum HybridBenchmarkRunner {
    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
        audioURL: URL,
        transcriptSourceAudioURL: URL?,
        transcriptURL: URL,
        rttmURL: URL,
        outputURL: URL,
        runId: String,
        attemptId: String,
        limitSeconds: Double,
        workspaceURL: URL
    ) async throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let startedAt = EvidenceIO.now()
        let config = try EvidenceIO.loadJSON(DiarizationBenchmarkConfig.self, from: configURL)
        let architecture = try EvidenceIO.loadJSON(
            HybridSpeakerRunConfiguration.self, from: architectureConfigURL)
        try architecture.validate()
        let transcript = try EvidenceIO.loadJSON(MossTranscriptRawRecord.self, from: transcriptURL)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(file: architectureConfigURL)
        let transcriptHash = try EvidenceIO.sha256(file: transcriptURL)
        let specURL = configURL.deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")
        let progress = HybridProgressLog()
        let consoleProgress = HybridConsoleProgress()

        var audioHash: String?
        var audioDuration: Double?
        var transcriptSourceAudioHash: String?
        var rttmHash: String?
        var reference: [RTTMSegment] = []
        var hypothesis: [DiarizedSpeakerTurn] = []
        var centroidDimensions: [String: Int] = [:]
        var diagnostics: SpeakerAttributionDiagnostics?
        var attributionEvidence: [SpeakerAttributionEvidence]?
        var attributionTimelineTurns: [DiarizedSpeakerTurn]?
        var wallSeconds: Double?
        var caughtError: Error?
        let engine = HybridSpeakerAttributionEngine()

        do {
            guard transcript.status == .succeeded, transcript.experimentId == config.experimentId,
                !transcript.segments.isEmpty
            else {
                throw BenchmarkError.invalidArgument("transcript evidence is not a successful matching run")
            }
            audioHash = try EvidenceIO.sha256(file: audioURL)
            let sourceAudioURL = transcriptSourceAudioURL ?? audioURL
            transcriptSourceAudioHash = try EvidenceIO.sha256(file: sourceAudioURL)
            guard transcript.audioSHA256 == transcriptSourceAudioHash else {
                throw BenchmarkError.invalidArgument("transcript/audio SHA-256 mismatch")
            }
            let audioFile = try AVAudioFile(forReading: audioURL)
            audioDuration = Double(audioFile.length) / audioFile.fileFormat.sampleRate
            let sourceAudioFile = try AVAudioFile(forReading: sourceAudioURL)
            let sourceAudioDuration = Double(sourceAudioFile.length)
                / sourceAudioFile.fileFormat.sampleRate
            guard let audioDuration,
                abs(sourceAudioDuration - audioDuration) <= config.frameStepSeconds
            else {
                throw BenchmarkError.invalidArgument(
                    "transcript-source and attribution audio durations differ")
            }
            guard audioDuration + config.frameStepSeconds >= limitSeconds else {
                throw BenchmarkError.insufficientDuration(
                    actual: audioDuration, required: limitSeconds)
            }

            let evidence: [SpeakerEvidenceSegment] = transcript.segments.enumerated().compactMap {
                pair -> SpeakerEvidenceSegment? in
                let (index, segment) = pair
                let end = min(segment.end, limitSeconds)
                guard segment.start.isFinite, end.isFinite, segment.start >= 0,
                    segment.start < end else { return nil }
                return SpeakerEvidenceSegment(
                    id: String(format: "moss-%06d", index),
                    start: segment.start,
                    end: end,
                    chunkIndex: segment.chunkIndex,
                    localSpeakerLabel: segment.speakerLabel)
            }
            guard !evidence.isEmpty else {
                throw BenchmarkError.invalidArgument("MOSS evidence has no segment in scoring interval")
            }

            let inferenceStarted = Date()
            let result = try await engine.attribute(
                audioURL: audioURL,
                segments: evidence,
                progress: { completed, total in
                    progress.append(
                        BenchmarkProgress(
                            completed: completed,
                            total: total,
                            recordedAt: EvidenceIO.now()))
                    if consoleProgress.shouldPrint(completed: completed, total: total) {
                        print("attribution \(completed)/\(total)")
                    }
                })
            wallSeconds = Date().timeIntervalSince(inferenceStarted)
            diagnostics = result.diagnostics
            attributionEvidence = result.evidence
            attributionTimelineTurns = result.speakerTimeline
            centroidDimensions = result.speakerCentroids.mapValues { $0.count }
            let speakerBySegment: [String: String] = Dictionary(
                uniqueKeysWithValues: result.assignments.map { ($0.segmentId, $0.speakerId) })
            hypothesis = evidence.compactMap { segment in
                guard let speakerId = speakerBySegment[segment.id] else { return nil }
                return DiarizedSpeakerTurn(
                    speakerId: speakerId, start: segment.start, end: segment.end)
            }
            guard hypothesis.count == evidence.count else {
                throw BenchmarkError.invalidArgument("attribution did not cover every MOSS segment")
            }

            // 真值刻意在 inference 完成後才讀取，且從未傳給 MOSS、Fluid、WeSpeaker 或 solver。
            rttmHash = try EvidenceIO.sha256(file: rttmURL)
            reference = try RTTM.parse(url: rttmURL, limitSeconds: limitSeconds)
            let referenceSpeakerCount = Set(reference.map(\.speakerId)).count
            guard referenceSpeakerCount >= config.minimumReferenceSpeakers || limitSeconds < 3600 else {
                throw BenchmarkError.insufficientSpeakers(
                    actual: referenceSpeakerCount,
                    required: config.minimumReferenceSpeakers)
            }
            await engine.unload()
        } catch {
            caughtError = error
            await engine.unload()
        }

        let mossCountText = diagnostics.map { value in
            value.mossSpeakerCountByChunk.keys.sorted().map { key in
                "\(key):\(value.mossSpeakerCountByChunk[key]!)"
            }.joined(separator: ",")
        } ?? "unavailable"
        let engineConfiguration = [
            "implementation": architecture.implementation,
            "algorithmVersion": architecture.algorithmVersion,
            "oracleSpeakerCount": "none",
            "referenceRTTMAtInference": "false",
            "accuracyDependentThreshold": "false",
            "mossSpeakerCountByChunk": mossCountText,
            "fluidEvidenceSpeakerCount": diagnostics.map { String($0.fluidEvidenceSpeakerCount) }
                ?? "unavailable",
            "selectedSpeakerCount": diagnostics.map { String($0.selectedSpeakerCount) }
                ?? "unavailable",
            "transcriptSourceAudioSHA256": transcriptSourceAudioHash ?? "unavailable",
        ]
        let record = BenchmarkRawRecord(
            schemaVersion: 2,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            engineConfigPath: architectureConfigURL.path,
            engineConfigSHA256: architectureHash,
            specSHA256: try? EvidenceIO.sha256(file: specURL),
            environment: BenchmarkRuntime.environment(workspaceURL: workspaceURL),
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds: audioDuration,
            transcriptPath: transcriptURL.path,
            transcriptSHA256: transcriptHash,
            mossSegmentCount: transcript.segments.count,
            rttmPath: rttmURL.path,
            rttmSHA256: rttmHash,
            limitSeconds: limitSeconds,
            referenceSegments: reference,
            hypothesisTurns: hypothesis,
            centroidDimensions: centroidDimensions,
            attributionDiagnostics: diagnostics,
            attributionEvidence: attributionEvidence,
            attributionTimelineTurns: attributionTimelineTurns,
            progress: progress.snapshot(),
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map { BenchmarkRuntime.errorDescription($0) },
            engineConfiguration: engineConfiguration)
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

private final class HybridConsoleProgress: @unchecked Sendable {
    private let lock = NSLock()
    private var lastBucket = -1

    func shouldPrint(completed: Int, total: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        let bucket = total > 0 ? min(100, completed * 100 / total) : 100
        guard bucket == 100 || bucket >= lastBucket + 5 else { return false }
        lastBucket = bucket
        return true
    }
}

enum BenchmarkRuntime {
    static func environment(workspaceURL: URL) -> BenchmarkEnvironment {
        let revision = EvidenceIO.commandOutput(
            executable: "/usr/bin/git", arguments: ["rev-parse", "HEAD"],
            workingDirectory: workspaceURL)
        let status = EvidenceIO.commandOutput(
            executable: "/usr/bin/git", arguments: ["status", "--porcelain"],
            workingDirectory: workspaceURL)
        let architecture = EvidenceIO.commandOutput(
            executable: "/usr/bin/uname", arguments: ["-m"])
        return BenchmarkEnvironment(
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            architecture: architecture.output,
            processorCount: ProcessInfo.processInfo.processorCount,
            gitRevision: revision.status == 0 ? revision.output : nil,
            gitDirty: status.status == 0 ? !status.output.isEmpty : nil,
            packageResolvedSHA256: try? EvidenceIO.sha256(
                file: workspaceURL.appendingPathComponent("Package.resolved")),
            fluidAudioVersion: "0.15.5")
    }

    static func errorDescription(_ error: Error) -> String {
        (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    }
}

private final class HybridProgressLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [BenchmarkProgress] = []

    func append(_ entry: BenchmarkProgress) {
        lock.lock()
        entries.append(entry)
        lock.unlock()
    }

    func snapshot() -> [BenchmarkProgress] {
        lock.lock()
        defer { lock.unlock() }
        return entries
    }
}
