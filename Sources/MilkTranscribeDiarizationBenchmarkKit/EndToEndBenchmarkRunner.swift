import AVFoundation
@preconcurrency import FluidAudio
import Foundation
import MilkTranscribeCore

public enum EndToEndBenchmarkRunner {
    public static func run(
        configURL: URL,
        architectureConfigURL: URL,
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
        let architecture = try EvidenceIO.loadJSON(
            EndToEndDiarizerRunConfiguration.self, from: architectureConfigURL)
        try architecture.validate()
        let configHash = try EvidenceIO.sha256(file: configURL)
        let architectureHash = try EvidenceIO.sha256(file: architectureConfigURL)
        let specURL = configURL.deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("SPEC.md")

        var audioHash: String?
        var audioDuration: Double?
        var rttmHash: String?
        var reference: [RTTMSegment] = []
        var hypothesis: [DiarizedSpeakerTurn] = []
        var wallSeconds: Double?
        var modelSpeakerCapacity: Int?
        var caughtError: Error?
        let progress = EndToEndProgressLog()

        do {
            audioHash = try EvidenceIO.sha256(file: audioURL)
            let audioFile = try AVAudioFile(forReading: audioURL)
            audioDuration = Double(audioFile.length) / audioFile.fileFormat.sampleRate
            guard let audioDuration, audioDuration + config.frameStepSeconds >= limitSeconds else {
                throw BenchmarkError.insufficientDuration(
                    actual: audioDuration ?? 0, required: limitSeconds)
            }

            let diarizer = try await LSEENDDiarizer(
                variant: .ami, stepSize: .step100ms)
            modelSpeakerCapacity = diarizer.numSpeakers
            let inferenceStarted = Date()
            let timeline = try diarizer.processComplete(
                audioFileURL: audioURL,
                progressCallback: { completed, total, _ in
                    progress.append(
                        BenchmarkProgress(
                            completed: completed,
                            total: total,
                            recordedAt: EvidenceIO.now()))
                })
            wallSeconds = Date().timeIntervalSince(inferenceStarted)
            hypothesis = timeline.speakers.values.flatMap(\.finalizedSegments).compactMap { segment in
                let start = Double(segment.startTime)
                let end = min(Double(segment.endTime), limitSeconds)
                guard start < end else { return nil }
                return DiarizedSpeakerTurn(
                    speakerId: "E\(segment.speakerIndex + 1)",
                    start: start,
                    end: end)
            }.sorted { ($0.start, $0.end, $0.speakerId) < ($1.start, $1.end, $1.speakerId) }
            guard !hypothesis.isEmpty else {
                throw BenchmarkError.invalidArgument("LS-EEND emitted no speaker timeline")
            }

            // Reference evidence is intentionally unavailable until inference has completed.
            rttmHash = try EvidenceIO.sha256(file: rttmURL)
            reference = try RTTM.parse(url: rttmURL, limitSeconds: limitSeconds)
            let referenceSpeakerCount = Set(reference.map(\.speakerId)).count
            guard referenceSpeakerCount >= config.minimumReferenceSpeakers || limitSeconds < 3600 else {
                throw BenchmarkError.insufficientSpeakers(
                    actual: referenceSpeakerCount,
                    required: config.minimumReferenceSpeakers)
            }
            diarizer.cleanup()
        } catch {
            caughtError = error
        }

        let engineConfiguration = [
            "implementation": architecture.implementation,
            "modelVariant": architecture.modelVariant,
            "stepMilliseconds": String(architecture.stepMilliseconds),
            "oracleSpeakerCount": "none",
            "referenceRTTMAtInference": "false",
            "accuracyDependentThreshold": "false",
            "modelSpeakerCapacity": modelSpeakerCapacity.map(String.init) ?? "unavailable",
        ]
        let record = BenchmarkRawRecord(
            schemaVersion: 3,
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
            transcriptPath: nil,
            transcriptSHA256: nil,
            mossSegmentCount: nil,
            rttmPath: rttmURL.path,
            rttmSHA256: rttmHash,
            limitSeconds: limitSeconds,
            referenceSegments: reference,
            hypothesisTurns: hypothesis,
            centroidDimensions: [:],
            attributionDiagnostics: nil,
            attributionEvidence: nil,
            attributionTimelineTurns: hypothesis,
            progress: progress.snapshot(),
            inferenceWallSeconds: wallSeconds,
            error: caughtError.map { BenchmarkRuntime.errorDescription($0) },
            engineConfiguration: engineConfiguration)
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
        if let caughtError { throw caughtError }
    }
}

private final class EndToEndProgressLog: @unchecked Sendable {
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
