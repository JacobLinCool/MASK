import Foundation
import MilkTranscribeCore
@testable import MilkTranscribeDiarizationBenchmarkKit
import Testing

@Suite("Diarization benchmark metrics")
struct DiarizationBenchmarkTests {
    @Test("optimal mapping preserves perfect five-speaker attribution")
    func perfectFiveSpeakerMapping() throws {
        let reference = (0..<5).map { index in
            RTTMSegment(
                recordingId: "meeting", speakerId: "R\(index)",
                start: Double(index * 10), end: Double((index + 1) * 10))
        }
        let hypothesis = (0..<5).map { index in
            DiarizedSpeakerTurn(
                speakerId: "H\((index + 2) % 5)",
                start: Double(index * 10), end: Double((index + 1) * 10))
        }
        let result = try DiarizationEvaluator.evaluate(
            reference: reference,
            hypothesis: hypothesis,
            durationSeconds: 50,
            frameStepSeconds: 0.01,
            collarSeconds: 0,
            ignoreReferenceOverlap: true)
        #expect(result.referenceSpeakerCount == 5)
        #expect(result.detectedSpeakerCount == 5)
        #expect(abs(result.attributionAccuracy - 1) < 1e-12)
        #expect(abs(result.der) < 1e-12)
    }

    @Test("MILK Transcribe-gated attribution fills gaps while DER still reports misses")
    func gapFillingDoesNotHideDER() throws {
        let reference = [
            RTTMSegment(recordingId: "m", speakerId: "A", start: 0, end: 10)
        ]
        let hypothesis = [
            DiarizedSpeakerTurn(speakerId: "X", start: 0, end: 4),
            DiarizedSpeakerTurn(speakerId: "X", start: 6, end: 10),
        ]
        let result = try DiarizationEvaluator.evaluate(
            reference: reference,
            hypothesis: hypothesis,
            durationSeconds: 10,
            frameStepSeconds: 0.01,
            collarSeconds: 0,
            ignoreReferenceOverlap: true)
        #expect(abs(result.attributionAccuracy - 1) < 1e-12)
        #expect(abs(result.missedSpeechSeconds - 2) < 0.02)
        #expect(abs(result.der - 0.2) < 0.002)
    }

    @Test("reference overlap is excluded from the frozen primary panel")
    func excludesReferenceOverlap() throws {
        let reference = [
            RTTMSegment(recordingId: "m", speakerId: "A", start: 0, end: 6),
            RTTMSegment(recordingId: "m", speakerId: "B", start: 4, end: 10),
        ]
        let hypothesis = [
            DiarizedSpeakerTurn(speakerId: "X", start: 0, end: 5),
            DiarizedSpeakerTurn(speakerId: "Y", start: 5, end: 10),
        ]
        let result = try DiarizationEvaluator.evaluate(
            reference: reference,
            hypothesis: hypothesis,
            durationSeconds: 10,
            frameStepSeconds: 0.01,
            collarSeconds: 0,
            ignoreReferenceOverlap: true)
        #expect(abs(result.attributionAccuracy - 1) < 1e-12)
        #expect(abs(result.scoredReferenceSeconds - 8) < 0.02)
    }

    @Test("selection rule chooses first eligible one-hour five-speaker RTTM")
    func deterministicSelection() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-benchmark-selection-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let ineligible = directory.appendingPathComponent("a.rttm")
        let eligible = directory.appendingPathComponent("b.rttm")
        try rttmText(speakers: 4).write(to: ineligible, atomically: true, encoding: .utf8)
        try rttmText(speakers: 5).write(to: eligible, atomically: true, encoding: .utf8)
        let configURL = directory.appendingPathComponent("config.json")
        let config = makeConfig()
        try EvidenceIO.writeJSON(config, to: configURL)

        let selection = try RTTM.select(
            config: config, directory: directory, configURL: configURL)
        #expect(selection.sources.count == 1)
        #expect(
            URL(fileURLWithPath: selection.sources[0].rttmPath).resolvingSymlinksInPath()
                == eligible.resolvingSymlinksInPath())
        #expect(selection.referenceSpeakerCount == 5)
        #expect(selection.combinedAnnotatedSeconds == 3600)
    }

    @Test("bilingual gate freezes metric semantics and forbids oracle inputs")
    func bilingualAcceptanceValidation() throws {
        var acceptance = BilingualDiarizationAcceptance(
            schemaVersion: 1,
            experimentId: "bilingual_speaker_activity_1h_5plus_20260723",
            metric: "mask_speaker_attribution_accuracy_v1",
            languages: ["zh", "en"],
            minimumExclusiveAccuracy: 0.975,
            requiredDurationSeconds: 3600,
            minimumReferenceSpeakers: 5,
            minimumHoldoutsPerLanguage: 3,
            attemptsPerRecording: 1,
            aggregation: "minimum_recording_score",
            frameStepSeconds: 0.01,
            collarSeconds: 0.25,
            ignoreReferenceOverlap: true,
            oracleSpeakerCount: false,
            referenceAvailableAtInference: false)
        try acceptance.validate()
        acceptance.oracleSpeakerCount = true
        #expect(throws: BenchmarkError.self) {
            try acceptance.validate()
        }
    }

    @Test("frozen inference manifest resolves relative audio and rejects null speaker fields")
    func frozenInferenceManifestContract() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-inference-manifest-\(UUID().uuidString)")
        let audioDirectory = directory.appendingPathComponent("audio")
        try FileManager.default.createDirectory(
            at: audioDirectory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let audio = audioDirectory.appendingPathComponent("meeting.wav")
        try Data().write(to: audio)
        let manifest = directory.appendingPathComponent("inference_manifest.jsonl")
        let valid = """
            {"audio_filepath":"audio/meeting.wav","duration":3600.0,"label":"infer","language":"en","offset":0,"recording_id":"meeting","text":"-"}
            """
        try valid.write(to: manifest, atomically: true, encoding: .utf8)
        try RTTMScoring.validateInferenceManifest(
            manifestURL: manifest, audioURL: audio, requiredDuration: 3600)

        let leaky = """
            {"audio_filepath":"audio/meeting.wav","duration":3600.0,"label":"infer","language":"en","num_speakers":null,"offset":0,"recording_id":"meeting","text":"-"}
            """
        try leaky.write(to: manifest, atomically: true, encoding: .utf8)
        #expect(throws: BenchmarkError.self) {
            try RTTMScoring.validateInferenceManifest(
                manifestURL: manifest, audioURL: audio, requiredDuration: 3600)
        }
    }

    private func makeConfig() -> DiarizationBenchmarkConfig {
        DiarizationBenchmarkConfig(
            schemaVersion: 1,
            experimentId: "test",
            datasetId: "test",
            datasetRevision: "1",
            selectionRule: "first eligible",
            durationSeconds: 3600,
            minimumReferenceSpeakers: 5,
            frameStepSeconds: 0.01,
            collarSeconds: 0.25,
            ignoreReferenceOverlap: true,
            primaryMetric: "accuracy",
            successThreshold: 0.95,
            audioChannel: 0,
            audioSampleRate: 16000)
    }

    private func rttmText(speakers: Int) -> String {
        (0..<speakers).map { index in
            let start = Double(index) * 10
            let duration = index == speakers - 1 ? 3600 - start : 10
            return "SPEAKER meeting 1 \(start) \(duration) <NA> <NA> S\(index) <NA> <NA>"
        }.joined(separator: "\n")
    }
}
