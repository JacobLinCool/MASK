import AVFoundation
import Foundation

public enum PreparationManifest {
    public static func build(
        configURL: URL,
        selectionURL: URL,
        sourceAudioDirectory: URL,
        compositeAudioURL: URL,
        compositeRTTMURL: URL,
        outputURL: URL,
        preparationCommand: String,
        sourceURLTemplate: String
    ) throws {
        let config = try EvidenceIO.loadJSON(DiarizationBenchmarkConfig.self, from: configURL)
        let selection = try EvidenceIO.loadJSON(BenchmarkSelection.self, from: selectionURL)
        guard selection.experimentId == config.experimentId else {
            throw BenchmarkError.invalidArgument("selection and config experiment IDs differ")
        }

        let revision = config.datasetRevision.replacingOccurrences(of: "hf:", with: "")
        guard sourceURLTemplate.contains("{recordingId}") else {
            throw BenchmarkError.invalidArgument(
                "source URL template must contain {recordingId}")
        }
        let sourceArtifacts = try selection.sources.map { source in
            let audioURL = sourceAudioDirectory
                .appendingPathComponent(source.recordingId)
                .appendingPathExtension("flac")
            let rttmURL = URL(fileURLWithPath: source.rttmPath)
            return BenchmarkSourceArtifact(
                recordingId: source.recordingId,
                sourceURL: sourceURLTemplate
                    .replacingOccurrences(of: "{revision}", with: revision)
                    .replacingOccurrences(of: "{recordingId}", with: source.recordingId),
                annotatedDurationSeconds: source.annotatedDurationSeconds,
                audioPath: audioURL.path,
                audioSHA256: try EvidenceIO.sha256(file: audioURL),
                audioByteCount: try byteCount(audioURL),
                rttmPath: rttmURL.path,
                rttmSHA256: try EvidenceIO.sha256(file: rttmURL),
                rttmByteCount: try byteCount(rttmURL))
        }
        let audioFile = try AVAudioFile(forReading: compositeAudioURL)
        let duration = Double(audioFile.length) / audioFile.fileFormat.sampleRate
        guard abs(duration - config.durationSeconds) <= config.frameStepSeconds else {
            throw BenchmarkError.insufficientDuration(
                actual: duration, required: config.durationSeconds)
        }

        let ffmpeg = EvidenceIO.commandOutput(
            executable: "/opt/homebrew/bin/ffmpeg", arguments: ["-version"])
        guard ffmpeg.status == 0, let firstLine = ffmpeg.output.split(separator: "\n").first else {
            throw BenchmarkError.invalidArgument("ffmpeg version could not be recorded")
        }
        let manifest = BenchmarkPreparationManifest(
            schemaVersion: 1,
            experimentId: config.experimentId,
            datasetId: config.datasetId,
            datasetRevision: config.datasetRevision,
            configSHA256: try EvidenceIO.sha256(file: configURL),
            selectionSHA256: try EvidenceIO.sha256(file: selectionURL),
            generatedAt: EvidenceIO.now(),
            audioChannel: config.audioChannel,
            audioSampleRate: config.audioSampleRate,
            sourceArtifacts: sourceArtifacts,
            compositeAudioPath: compositeAudioURL.path,
            compositeAudioSHA256: try EvidenceIO.sha256(file: compositeAudioURL),
            compositeAudioByteCount: try byteCount(compositeAudioURL),
            compositeAudioDurationSeconds: duration,
            compositeRTTMPath: compositeRTTMURL.path,
            compositeRTTMSHA256: try EvidenceIO.sha256(file: compositeRTTMURL),
            compositeRTTMByteCount: try byteCount(compositeRTTMURL),
            preparationCommand: preparationCommand,
            ffmpegVersion: String(firstLine))
        try EvidenceIO.writeJSON(manifest, to: outputURL, appendOnly: true)
    }

    private static func byteCount(_ url: URL) throws -> UInt64 {
        let values = try url.resourceValues(forKeys: [.fileSizeKey])
        guard let size = values.fileSize, size >= 0 else {
            throw BenchmarkError.invalidArgument("file size unavailable: \(url.path)")
        }
        return UInt64(size)
    }
}
