import Foundation

/// 一段「誰在何時說話」的離線 diarization 結果。
public struct DiarizedSpeakerTurn: Codable, Sendable, Equatable {
    public var speakerId: String
    public var start: Double
    public var end: Double

    public init(speakerId: String, start: Double, end: Double) {
        self.speakerId = speakerId
        self.start = start
        self.end = end
    }
}

/// 完整錄音的 speaker timeline 與每位 speaker 的 WeSpeaker centroid。
public struct SpeakerDiarizationResult: Sendable, Equatable {
    public var turns: [DiarizedSpeakerTurn]
    public var speakerCentroids: [String: [Float]]

    public init(
        turns: [DiarizedSpeakerTurn],
        speakerCentroids: [String: [Float]]
    ) {
        self.turns = turns
        self.speakerCentroids = speakerCentroids
    }
}
