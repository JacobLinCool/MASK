import AVFoundation
import Foundation
import MilkTranscribeCore
import MilkTranscribeEngine

public enum BenchmarkRunner {
    public static func run(
        configURL: URL,
        engineConfigURL: URL,
        audioURL: URL,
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
        let engineConfig = try EvidenceIO.loadJSON(
            FluidSpeakerRunConfiguration.self, from: engineConfigURL)
        try engineConfig.validate()
        let environment = makeEnvironment(workspaceURL: workspaceURL)
        let configHash = try EvidenceIO.sha256(file: configURL)
        let engineConfigHash = try EvidenceIO.sha256(file: engineConfigURL)
        let specURL = configURL.deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")
        let specHash = try? EvidenceIO.sha256(file: specURL)
        let progressLog = ProgressLog()
        let engineConfiguration = [
            "implementation": engineConfig.implementation,
            "clusteringThreshold": String(engineConfig.clusteringThreshold),
            "segmentationStepRatio": String(engineConfig.segmentationStepRatio),
            "minSegmentDuration": String(engineConfig.minSegmentDuration),
            "exclusiveSegments": String(engineConfig.exclusiveSegments),
            "oracleSpeakerCount": "none",
        ]

        var audioHash: String?
        var audioDuration: Double?
        var rttmHash: String?
        var reference: [RTTMSegment] = []
        var hypothesis: [DiarizedSpeakerTurn] = []
        var centroidDimensions: [String: Int] = [:]
        var inferenceWallSeconds: Double?
        var caughtError: Error?
        var engine: FluidSpeakerEngine?

        do {
            audioHash = try EvidenceIO.sha256(file: audioURL)
            rttmHash = try EvidenceIO.sha256(file: rttmURL)
            let audioFile = try AVAudioFile(forReading: audioURL)
            audioDuration = Double(audioFile.length) / audioFile.fileFormat.sampleRate
            guard let audioDuration,
                audioDuration + config.frameStepSeconds >= limitSeconds
            else {
                throw BenchmarkError.insufficientDuration(
                    actual: audioDuration ?? 0, required: limitSeconds)
            }

            reference = try RTTM.parse(url: rttmURL, limitSeconds: limitSeconds)
            let referenceSpeakerCount = Set(reference.map(\.speakerId)).count
            guard referenceSpeakerCount >= config.minimumReferenceSpeakers || limitSeconds < 3600
            else {
                throw BenchmarkError.insufficientSpeakers(
                    actual: referenceSpeakerCount,
                    required: config.minimumReferenceSpeakers)
            }

            let activeEngine = FluidSpeakerEngine(
                configuration: FluidSpeakerConfiguration(
                    clusteringThreshold: engineConfig.clusteringThreshold,
                    segmentationStepRatio: engineConfig.segmentationStepRatio,
                    minSegmentDuration: engineConfig.minSegmentDuration,
                    exclusiveSegments: engineConfig.exclusiveSegments))
            engine = activeEngine
            let inferenceStarted = Date()
            let result = try await activeEngine.diarize(
                audioURL: audioURL,
                inferredSpeakerCount: nil,
                progress: { completed, total in
                    progressLog.append(
                        BenchmarkProgress(
                            completed: completed,
                            total: total,
                            recordedAt: EvidenceIO.now()))
                    print("diarization \(completed)/\(total)")
                })
            inferenceWallSeconds = Date().timeIntervalSince(inferenceStarted)
            hypothesis = result.turns.compactMap { turn in
                let end = min(turn.end, limitSeconds)
                guard turn.start < end else { return nil }
                return DiarizedSpeakerTurn(
                    speakerId: turn.speakerId, start: turn.start, end: end)
            }
            centroidDimensions = result.speakerCentroids.mapValues(\.count)
            await activeEngine.unload()
            engine = nil
        } catch {
            caughtError = error
            if let engine {
                await engine.unload()
            }
        }

        let record = BenchmarkRawRecord(
            schemaVersion: 1,
            experimentId: config.experimentId,
            runId: runId,
            attemptId: attemptId,
            status: caughtError == nil ? .succeeded : .failed,
            startedAt: startedAt,
            endedAt: EvidenceIO.now(),
            configPath: configURL.path,
            configSHA256: configHash,
            engineConfigPath: engineConfigURL.path,
            engineConfigSHA256: engineConfigHash,
            specSHA256: specHash,
            environment: environment,
            audioPath: audioURL.path,
            audioSHA256: audioHash,
            audioDurationSeconds: audioDuration,
            transcriptPath: nil,
            transcriptSHA256: nil,
            mossSegmentCount: nil,
            rttmPath: rttmURL.path,
            rttmSHA256: rttmHash,
            limitSeconds: limitSeconds,
            referenceSegments: reference,
            hypothesisTurns: hypothesis,
            centroidDimensions: centroidDimensions,
            attributionDiagnostics: nil,
            attributionEvidence: nil,
            attributionTimelineTurns: nil,
            progress: progressLog.snapshot(),
            inferenceWallSeconds: inferenceWallSeconds,
            error: caughtError.map { ($0 as? LocalizedError)?.errorDescription ?? String(describing: $0) },
            engineConfiguration: engineConfiguration)
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }

    private static func makeEnvironment(workspaceURL: URL) -> BenchmarkEnvironment {
        let revision = EvidenceIO.commandOutput(
            executable: "/usr/bin/git",
            arguments: ["rev-parse", "HEAD"],
            workingDirectory: workspaceURL)
        let status = EvidenceIO.commandOutput(
            executable: "/usr/bin/git",
            arguments: ["status", "--porcelain"],
            workingDirectory: workspaceURL)
        let architecture = EvidenceIO.commandOutput(
            executable: "/usr/bin/uname", arguments: ["-m"])
        let resolvedURL = workspaceURL.appendingPathComponent("Package.resolved")
        return BenchmarkEnvironment(
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            architecture: architecture.output,
            processorCount: ProcessInfo.processInfo.processorCount,
            gitRevision: revision.status == 0 ? revision.output : nil,
            gitDirty: status.status == 0 ? !status.output.isEmpty : nil,
            packageResolvedSHA256: try? EvidenceIO.sha256(file: resolvedURL),
            fluidAudioVersion: "0.15.5")
    }
}

private final class ProgressLog: @unchecked Sendable {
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
