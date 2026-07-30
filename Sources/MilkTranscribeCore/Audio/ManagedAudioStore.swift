import Foundation

/// Resolves MILK Transcribe-owned audio artifacts from stable recording identifiers.
///
/// This is the single source of truth for the on-disk `audio/` and `peaks/`
/// layout. User-owned original files deliberately do not go through this type.
public struct ManagedAudioStore: Sendable {
  public let dataDirectory: URL

  public init(dataDirectory: URL) {
    self.dataDirectory = dataDirectory.standardizedFileURL
  }

  public var audioDirectory: URL {
    dataDirectory.appendingPathComponent("audio", isDirectory: true)
  }

  public var peaksDirectory: URL {
    dataDirectory.appendingPathComponent("peaks", isDirectory: true)
  }

  /// Pure path derivation. Validate untrusted identifiers through `AudioRef.validated()`
  /// or use `resolve(_:)`, which performs validation and existence checks.
  public func audioURL(for recordingId: String) -> URL {
    return audioDirectory.appendingPathComponent(
      "\(recordingId).wav", isDirectory: false)
  }

  public func peaksURL(for recordingId: String) -> URL {
    return peaksDirectory.appendingPathComponent(
      "\(recordingId).peaks", isDirectory: false)
  }

  /// Resolves a managed reference and fails explicitly when its WAV is absent.
  public func resolve(_ reference: AudioRef) throws -> URL {
    let validated = try reference.validated()
    let url = audioURL(for: validated.recordingId)
    guard FileManager.default.fileExists(atPath: url.path) else {
      throw MilkTranscribeError.fileNotFound(url.path)
    }
    return url
  }

  public func createDirectories() throws {
    try FileManager.default.createDirectory(
      at: audioDirectory, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(
      at: peaksDirectory, withIntermediateDirectories: true)
  }
}
