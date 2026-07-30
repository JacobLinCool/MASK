import AVFoundation
import Foundation
import MilkTranscribeCore

public enum RTTMScoring {
    private struct Recipe: Decodable {
        struct Inference: Decodable {
            var oracleVAD: Bool
            var oracleSpeakerCount: Bool
            var referenceRTTM: Bool
            var transcriptSpeakerLabels: Bool
            var perRecordingOrLanguageParameterSearch: Bool
            var retry: Bool
            var decode: String
        }

        var schemaVersion: Int
        var architectureId: String
        var inference: Inference

        func validate() throws {
            guard schemaVersion == 1,
                architectureId == "mask_global_memory_eend_vc_v1",
                !inference.oracleVAD,
                !inference.oracleSpeakerCount,
                !inference.referenceRTTM,
                !inference.transcriptSpeakerLabels,
                !inference.perRecordingOrLanguageParameterSearch,
                !inference.retry,
                inference.decode == "categorical-argmax"
            else {
                throw BenchmarkError.invalidArgument("unsupported architecture recipe")
            }
        }
    }

    private static let inferenceFields: Set<String> = [
        "audio_filepath", "duration", "label", "language", "offset", "recording_id",
        "text",
    ]

    public static func score(
        acceptanceURL: URL,
        recipeURL: URL,
        modelURL: URL,
        inferenceManifestURL: URL,
        audioURL: URL,
        referenceRTTMURL: URL,
        hypothesisRTTMURL: URL,
        outputURL: URL,
        recordingId: String,
        language: String,
        attemptId: String
    ) throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let acceptance = try EvidenceIO.loadJSON(
            BilingualDiarizationAcceptance.self, from: acceptanceURL)
        try acceptance.validate()
        guard acceptance.languages.contains(language) else {
            throw BenchmarkError.invalidArgument("language must be zh or en")
        }
        guard attemptId == "1" else {
            throw BenchmarkError.invalidArgument("only frozen attempt 1 is eligible")
        }
        guard !recordingId.isEmpty else {
            throw BenchmarkError.invalidArgument("recording ID must not be empty")
        }

        let recipe = try EvidenceIO.loadJSON(Recipe.self, from: recipeURL)
        try recipe.validate()
        let audioDuration = try durationSeconds(audioURL: audioURL)
        guard abs(audioDuration - acceptance.requiredDurationSeconds) <= 0.01 else {
            throw BenchmarkError.insufficientDuration(
                actual: audioDuration, required: acceptance.requiredDurationSeconds)
        }
        try validateInferenceManifest(
            manifestURL: inferenceManifestURL,
            audioURL: audioURL,
            requiredDuration: acceptance.requiredDurationSeconds)

        let reference = try RTTM.parse(
            url: referenceRTTMURL, limitSeconds: acceptance.requiredDurationSeconds)
        let referenceSpeakerCount = Set(reference.map(\.speakerId)).count
        guard referenceSpeakerCount >= acceptance.minimumReferenceSpeakers else {
            throw BenchmarkError.insufficientSpeakers(
                actual: referenceSpeakerCount,
                required: acceptance.minimumReferenceSpeakers)
        }
        let hypothesisSegments = try RTTM.parse(
            url: hypothesisRTTMURL, limitSeconds: acceptance.requiredDurationSeconds)
        let hypothesis = hypothesisSegments.map {
            DiarizedSpeakerTurn(speakerId: $0.speakerId, start: $0.start, end: $0.end)
        }
        let evaluation = try DiarizationEvaluator.evaluate(
            reference: reference,
            hypothesis: hypothesis,
            durationSeconds: acceptance.requiredDurationSeconds,
            frameStepSeconds: acceptance.frameStepSeconds,
            collarSeconds: acceptance.collarSeconds,
            ignoreReferenceOverlap: acceptance.ignoreReferenceOverlap)

        let record = BilingualDiarizationScoreRecord(
            schemaVersion: 1,
            experimentId: acceptance.experimentId,
            recordingId: recordingId,
            language: language,
            metric: acceptance.metric,
            value: evaluation.attributionAccuracy,
            attemptId: attemptId,
            architectureId: recipe.architectureId,
            modelSHA256: try EvidenceIO.sha256(file: modelURL),
            recipeSHA256: try EvidenceIO.sha256(file: recipeURL),
            audioPath: audioURL.path,
            audioSHA256: try EvidenceIO.sha256(file: audioURL),
            audioDurationSeconds: audioDuration,
            inferenceManifestPath: inferenceManifestURL.path,
            inferenceManifestSHA256: try EvidenceIO.sha256(file: inferenceManifestURL),
            referenceAvailableAtInference: false,
            referenceRTTMPath: referenceRTTMURL.path,
            referenceRTTMSHA256: try EvidenceIO.sha256(file: referenceRTTMURL),
            hypothesisRTTMPath: hypothesisRTTMURL.path,
            hypothesisRTTMSHA256: try EvidenceIO.sha256(file: hypothesisRTTMURL),
            referenceSpeakerCount: evaluation.referenceSpeakerCount,
            detectedSpeakerCount: evaluation.detectedSpeakerCount,
            der: evaluation.der,
            confusionSeconds: evaluation.confusionSeconds,
            missedSpeechSeconds: evaluation.missedSpeechSeconds,
            falseAlarmSeconds: evaluation.falseAlarmSeconds,
            attributionMapping: evaluation.attributionMapping,
            scoredAt: EvidenceIO.now())
        try EvidenceIO.writeJSON(record, to: outputURL, appendOnly: true)
    }

    private static func durationSeconds(audioURL: URL) throws -> Double {
        let audio = try AVAudioFile(forReading: audioURL)
        return Double(audio.length) / audio.processingFormat.sampleRate
    }

    static func validateInferenceManifest(
        manifestURL: URL,
        audioURL: URL,
        requiredDuration: Double
    ) throws {
        let target = audioURL.standardizedFileURL.resolvingSymlinksInPath().path
        var matchingRows = 0
        let text = try String(contentsOf: manifestURL, encoding: .utf8)
        for (lineIndex, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            let data = Data(rawLine.utf8)
            guard let row = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let audioPath = row["audio_filepath"] as? String
            else {
                throw BenchmarkError.invalidArgument(
                    "invalid inference manifest line \(lineIndex + 1)")
            }
            guard Set(row.keys) == inferenceFields else {
                throw BenchmarkError.invalidArgument(
                    "inference manifest line \(lineIndex + 1) has non-contract fields")
            }
            let unresolved = URL(fileURLWithPath: audioPath, relativeTo: manifestURL.deletingLastPathComponent())
            let resolved = unresolved.standardizedFileURL
                .resolvingSymlinksInPath().path
            guard resolved == target else { continue }
            matchingRows += 1
            guard let duration = row["duration"] as? Double,
                abs(duration - requiredDuration) <= 0.01
            else {
                throw BenchmarkError.invalidArgument(
                    "inference manifest duration does not match frozen duration")
            }
        }
        guard matchingRows == 1 else {
            throw BenchmarkError.invalidArgument(
                "inference manifest must contain the scored audio exactly once")
        }
    }
}
