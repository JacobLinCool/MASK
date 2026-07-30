import Foundation
import Testing

@testable import MilkTranscribeCore

@Suite("Engine wire format")
struct EngineWireFormatTests {
    @Test("engine boundary DTOs survive Codable round-trip")
    func roundTrip() throws {
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()

        let options = TranscriptionOptions(
            maxTokens: 8_192,
            chunkDuration: 1_800,
            temperature: 0.2,
            prompt: "MILK Transcribe")
        let decodedOptions = try decoder.decode(
            TranscriptionOptions.self,
            from: encoder.encode(options))
        #expect(decodedOptions.maxTokens == options.maxTokens)
        #expect(decodedOptions.chunkDuration == options.chunkDuration)
        #expect(decodedOptions.temperature == options.temperature)
        #expect(decodedOptions.prompt == options.prompt)

        let segment = MossSegment(
            start: 1.25,
            end: 3.5,
            speakerLabel: "S01",
            text: "你好",
            chunkIndex: 2)
        let result = TranscriptionResult(
            segments: [segment],
            fullText: "你好",
            language: "zh",
            stats: EngineStats(totalTokens: 42, tokensPerSecond: 8.5),
            modelId: "OpenMOSS-Team/MOSS-Transcribe-Diarize@abc123")
        let events: [EngineEvent] = [
            .progress(fraction: 0.5, detail: "decoding"),
            .partial(segments: [segment]),
            .finished(result),
        ]
        let decodedEvents = try decoder.decode(
            [EngineEvent].self,
            from: encoder.encode(events))
        #expect(decodedEvents.count == 3)
        guard case let .progress(fraction, detail) = decodedEvents[0] else {
            Issue.record("progress event changed case")
            return
        }
        #expect(fraction == 0.5)
        #expect(detail == "decoding")
        guard case let .partial(segments) = decodedEvents[1] else {
            Issue.record("partial event changed case")
            return
        }
        #expect(segments == [segment])
        guard case let .finished(decodedResult) = decodedEvents[2] else {
            Issue.record("finished event changed case")
            return
        }
        #expect(decodedResult.segments == [segment])
        #expect(decodedResult.fullText == result.fullText)
        #expect(decodedResult.language == result.language)
        #expect(decodedResult.stats == result.stats)
        #expect(decodedResult.modelId == result.modelId)

        let attribution = SpeakerAttributionResult(
            assignments: [
                SpeakerAttribution(segmentId: "segment-1", speakerId: "speaker-1", confidence: 0.9)
            ],
            speakerCentroids: ["speaker-1": [1, 0]],
            diagnostics: SpeakerAttributionDiagnostics(
                localTrackletCount: 1,
                mossSpeakerCountByChunk: [2: 1],
                fluidEvidenceSpeakerCount: 1,
                selectedSpeakerCount: 1,
                acousticObservationCount: 1),
            evidence: [
                SpeakerAttributionEvidence(
                    segmentId: "segment-1",
                    embedding: [1, 0],
                    acousticSpeakerId: "speaker-1",
                    localSpeakerId: "S01",
                    fluidSpeakerId: "fluid-1",
                    acousticSimilarityBySpeaker: ["speaker-1": 0.9])
            ],
            sourceSpeakerIdMapping: ["fluid-1": "speaker-1"],
            speakerTimeline: [
                DiarizedSpeakerTurn(speakerId: "speaker-1", start: 1.25, end: 3.5)
            ])
        let decodedAttribution = try decoder.decode(
            SpeakerAttributionResult.self,
            from: encoder.encode(attribution))
        #expect(decodedAttribution == attribution)
    }
}
