import Foundation

/// Anonymous recording-level speaker activity emitted directly from raw audio.
/// Overlap is represented by overlapping turns with different `speakerId` values.
public struct SpeakerActivityTurn: Codable, Sendable, Equatable {
    public var speakerId: String
    public var start: Double
    public var end: Double
    public var meanPosterior: Double

    public init(
        speakerId: String,
        start: Double,
        end: Double,
        meanPosterior: Double
    ) {
        self.speakerId = speakerId
        self.start = start
        self.end = end
        self.meanPosterior = meanPosterior
    }
}

/// A speaker is represented by multiple acoustic modes instead of one centroid.
/// Implementations should retain clean exemplars across channel, distance, and phonetic context.
public struct SpeakerVoiceprintBank: Codable, Sendable, Equatable {
    public var speakerId: String
    public var exemplars: [[Float]]

    public init(speakerId: String, exemplars: [[Float]]) {
        self.speakerId = speakerId
        self.exemplars = exemplars
    }
}

public struct SpeakerActivityDiagnostics: Codable, Sendable, Equatable {
    public var architectureId: String
    public var modelSHA256: String
    public var frameStepSeconds: Double
    public var overlapAware: Bool
    public var detectedSpeakerCount: Int

    public init(
        architectureId: String,
        modelSHA256: String,
        frameStepSeconds: Double,
        overlapAware: Bool,
        detectedSpeakerCount: Int
    ) {
        self.architectureId = architectureId
        self.modelSHA256 = modelSHA256
        self.frameStepSeconds = frameStepSeconds
        self.overlapAware = overlapAware
        self.detectedSpeakerCount = detectedSpeakerCount
    }
}

public struct SpeakerActivityResult: Codable, Sendable, Equatable {
    public var turns: [SpeakerActivityTurn]
    public var voiceprintBanks: [SpeakerVoiceprintBank]
    public var diagnostics: SpeakerActivityDiagnostics

    public init(
        turns: [SpeakerActivityTurn],
        voiceprintBanks: [SpeakerVoiceprintBank],
        diagnostics: SpeakerActivityDiagnostics
    ) {
        self.turns = turns
        self.voiceprintBanks = voiceprintBanks
        self.diagnostics = diagnostics
    }

    /// Enforces the production contract at the model boundary. There is no permissive path that
    /// drops malformed speakers, clips invalid turns, or synthesizes missing voiceprints.
    public func validated(durationSeconds: Double, voiceprintDimensions: Int) throws -> Self {
        guard durationSeconds.isFinite, durationSeconds > 0,
            voiceprintDimensions > 0,
            diagnostics.overlapAware,
            diagnostics.frameStepSeconds.isFinite,
            diagnostics.frameStepSeconds > 0,
            !diagnostics.architectureId.isEmpty,
            diagnostics.modelSHA256.count == 64,
            diagnostics.modelSHA256.allSatisfy(\.isHexDigit)
        else {
            throw MaskError.speakerAnalysisFailed(
                String(localized: "speaker activity diagnostics 無效"))
        }

        let turnSpeakers = Set(turns.map(\.speakerId))
        let bankSpeakers = Set(voiceprintBanks.map(\.speakerId))
        guard !turns.isEmpty,
            turnSpeakers.count == diagnostics.detectedSpeakerCount,
            bankSpeakers == turnSpeakers,
            bankSpeakers.count == voiceprintBanks.count
        else {
            throw MaskError.speakerAnalysisFailed(
                String(localized: "speaker activity identities 不完整"))
        }

        for turn in turns {
            guard !turn.speakerId.isEmpty,
                turn.start.isFinite,
                turn.end.isFinite,
                turn.start >= 0,
                turn.end <= durationSeconds,
                turn.end > turn.start,
                turn.meanPosterior.isFinite,
                (0...1).contains(turn.meanPosterior)
            else {
                throw MaskError.speakerAnalysisFailed(
                    String(localized: "speaker activity turn 無效"))
            }
        }

        for bank in voiceprintBanks {
            guard !bank.speakerId.isEmpty, !bank.exemplars.isEmpty else {
                throw MaskError.speakerAnalysisFailed(
                    String(localized: "speaker voiceprint bank 為空"))
            }
            for exemplar in bank.exemplars {
                guard exemplar.count == voiceprintDimensions,
                    exemplar.allSatisfy(\.isFinite),
                    exemplar.contains(where: { $0 != 0 })
                else {
                    throw MaskError.speakerAnalysisFailed(
                        String(localized: "speaker voiceprint exemplar 無效"))
                }
            }
        }
        return self
    }
}

/// The canonical offline speaker path. It receives raw audio only and therefore cannot inherit
/// MOSS chunk labels, transcript boundaries, reference speaker count, or RTTM annotations.
public protocol SpeakerActivityEngine: Sendable {
    var voiceprintDimensions: Int { get }

    func analyze(
        audioURL: URL,
        durationSeconds: Double,
        progress: @escaping @Sendable (_ completed: Int, _ total: Int) -> Void
    ) async throws -> SpeakerActivityResult
}
