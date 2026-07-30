import Foundation

/// A location-independent reference to audio managed by MILK Transcribe.
///
/// Time bounds use recording-global seconds. A nil lower or upper bound means the
/// beginning or end of the recording respectively.
public struct AudioRef: Codable, Sendable, Equatable, Hashable {
  public var recordingId: String
  public var startSeconds: Double?
  public var endSeconds: Double?

  public init(
    recordingId: String,
    startSeconds: Double? = nil,
    endSeconds: Double? = nil
  ) {
    self.recordingId = recordingId
    self.startSeconds = startSeconds
    self.endSeconds = endSeconds
  }

  /// Validates the identifier and optional recording-global time bounds.
  @discardableResult
  public func validated() throws -> Self {
    guard Self.isSafeRecordingId(recordingId) else {
      throw AudioReferenceError.invalidRecordingId(recordingId)
    }
    if let startSeconds {
      guard startSeconds.isFinite, startSeconds >= 0 else {
        throw AudioReferenceError.invalidStartSeconds(startSeconds)
      }
    }
    if let endSeconds {
      guard endSeconds.isFinite, endSeconds > 0 else {
        throw AudioReferenceError.invalidEndSeconds(endSeconds)
      }
    }
    if let startSeconds, let endSeconds, endSeconds <= startSeconds {
      throw AudioReferenceError.invalidRange(
        startSeconds: startSeconds,
        endSeconds: endSeconds)
    }
    return self
  }

  private static func isSafeRecordingId(_ value: String) -> Bool {
    guard !value.isEmpty, value != ".", value != ".." else { return false }
    return value.unicodeScalars.allSatisfy {
      $0 != "/" && $0 != "\\" && $0.value != 0
    }
  }
}

public enum AudioReferenceError: Error, LocalizedError, Sendable, Equatable {
  case invalidRecordingId(String)
  case invalidStartSeconds(Double)
  case invalidEndSeconds(Double)
  case invalidRange(startSeconds: Double, endSeconds: Double)

  public var errorDescription: String? {
    switch self {
    case .invalidRecordingId(let recordingId):
      return String(localized: "錄音 ID 無效：\(recordingId)")
    case .invalidStartSeconds(let seconds):
      return String(localized: "音訊起點無效：\(seconds)")
    case .invalidEndSeconds(let seconds):
      return String(localized: "音訊終點無效：\(seconds)")
    case .invalidRange(let startSeconds, let endSeconds):
      return String(
        localized: "音訊範圍無效：\(startSeconds)–\(endSeconds)")
    }
  }
}
