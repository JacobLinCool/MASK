import Foundation
import Testing

@testable import MilkTranscribeCore

@Suite("Speaker activity architecture")
struct SpeakerActivityTests {
    private func result(turns: [SpeakerActivityTurn]) -> SpeakerActivityResult {
        let speakers = Set(turns.map(\.speakerId)).sorted()
        return SpeakerActivityResult(
            turns: turns,
            voiceprintBanks: speakers.map {
                SpeakerVoiceprintBank(
                    speakerId: $0,
                    exemplars: [[$0 == "A" ? 1 : 0, $0 == "B" ? 1 : 0]])
            },
            diagnostics: SpeakerActivityDiagnostics(
                architectureId: "test-overlap-aware-decoder",
                modelSHA256: String(repeating: "a", count: 64),
                frameStepSeconds: 0.01,
                overlapAware: true,
                detectedSpeakerCount: speakers.count))
    }

    @Test("raw-audio result preserves simultaneous speakers and exemplar banks")
    func validatesOverlapAndBanks() throws {
        let activity = result(turns: [
            SpeakerActivityTurn(speakerId: "A", start: 0, end: 2, meanPosterior: 0.9),
            SpeakerActivityTurn(speakerId: "B", start: 1, end: 3, meanPosterior: 0.8),
        ])

        let validated = try activity.validated(durationSeconds: 3, voiceprintDimensions: 2)
        #expect(validated.turns.count == 2)
        #expect(validated.voiceprintBanks.allSatisfy { $0.exemplars.count == 1 })
    }

    @Test("text alignment uses independent activity duration")
    func alignsByActivity() throws {
        let activity = result(turns: [
            SpeakerActivityTurn(speakerId: "A", start: 0, end: 2.5, meanPosterior: 0.9),
            SpeakerActivityTurn(speakerId: "B", start: 2, end: 5, meanPosterior: 0.9),
        ])
        let assignments = try TranscriptSpeakerAlignment.align(
            segments: [
                TimedTranscriptSegment(id: "first", start: 0, end: 2),
                TimedTranscriptSegment(id: "second", start: 2, end: 5),
            ],
            activity: activity)

        #expect(assignments.map(\.speakerId) == ["A", "B"])
        #expect(assignments[1].confidence == 3.0 / 3.5)
    }

    @Test("missing speaker activity fails instead of using an ASR fallback")
    func rejectsMissingActivity() {
        let activity = result(turns: [
            SpeakerActivityTurn(speakerId: "A", start: 0, end: 1, meanPosterior: 1)
        ])
        #expect(throws: MilkTranscribeError.self) {
            try TranscriptSpeakerAlignment.align(
                segments: [TimedTranscriptSegment(id: "gap", start: 2, end: 3)],
                activity: activity)
        }
    }

    @Test("every activity speaker must own a non-empty voiceprint bank")
    func rejectsMissingVoiceprintBank() {
        let activity = SpeakerActivityResult(
            turns: [
                SpeakerActivityTurn(speakerId: "A", start: 0, end: 1, meanPosterior: 1)
            ],
            voiceprintBanks: [],
            diagnostics: SpeakerActivityDiagnostics(
                architectureId: "test-overlap-aware-decoder",
                modelSHA256: String(repeating: "a", count: 64),
                frameStepSeconds: 0.01,
                overlapAware: true,
                detectedSpeakerCount: 1))
        #expect(throws: MilkTranscribeError.self) {
            try activity.validated(durationSeconds: 1, voiceprintDimensions: 2)
        }
    }
}
