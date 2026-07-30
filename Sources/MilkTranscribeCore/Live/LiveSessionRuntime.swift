import Foundation

/// A transcribed live turn together with the immutable model revision that produced it.
public struct LiveTurnTranscription: Sendable, Equatable {
  public var segments: [MossSegment]
  public var modelId: String

  public init(segments: [MossSegment], modelId: String) {
    self.segments = segments
    self.modelId = modelId
  }
}

/// One speaker embedding and the exact embedding space it belongs to.
public struct LiveSpeakerEmbedding: Sendable, Equatable {
  public var vector: [Float]
  public var modelId: String

  public init(vector: [Float], modelId: String) {
    self.vector = vector
    self.modelId = modelId
  }
}

/// Machine-local capabilities needed by the business-level live session pipeline.
///
/// Implementations own capture devices and mutable inference state. They must emit 16 kHz
/// mono Float samples and report immutable model identifiers for every persisted/comparable
/// result. `LiveSessionManager` owns session state, persistence, identity matching, and jobs.
public protocol LiveSessionRuntime: Sendable {
  var transcriptionModelId: String { get }

  func prepare() async throws
  func startCapture(source: LiveAudioSource) async throws -> AsyncStream<[Float]>
  func stopCapture() async

  func speechProbability(for hop: [Float]) async throws -> Float
  func endpointIsComplete(for samples: [Float]) async throws -> Bool
  func transcribeTurn(
    samples: [Float],
    offsetSeconds: Double,
    prompt: String?
  ) async throws -> LiveTurnTranscription
  func speakerEmbedding(for samples: [Float]) async throws -> LiveSpeakerEmbedding?

  /// Clears session-scoped inference and capture state without unloading reusable models.
  func resetSession() async
}
