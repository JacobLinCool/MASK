import Foundation

/// A deterministic, contiguous plan whose bounds use recording-global seconds.
public struct ChunkPlan: Codable, Sendable, Equatable {
  public struct Chunk: Codable, Sendable, Equatable, Hashable {
    public var index: Int
    public var startSeconds: Double
    public var endSeconds: Double

    public init(index: Int, startSeconds: Double, endSeconds: Double) {
      self.index = index
      self.startSeconds = startSeconds
      self.endSeconds = endSeconds
    }

    public var durationSeconds: Double {
      endSeconds - startSeconds
    }
  }

  public var chunks: [Chunk]

  public init(chunks: [Chunk]) {
    self.chunks = chunks
  }

  /// Validates ordering, contiguity, and complete coverage of the recording.
  ///
  /// `toleranceSeconds` exists only for serialization-level floating-point noise;
  /// planners should produce sample-aligned, exactly contiguous boundaries.
  @discardableResult
  public func validated(
    durationSeconds: Double,
    toleranceSeconds: Double = 1.0 / 16_000.0
  ) throws -> Self {
    guard durationSeconds.isFinite, durationSeconds > 0 else {
      throw ChunkPlanError.invalidDuration(durationSeconds)
    }
    guard toleranceSeconds.isFinite, toleranceSeconds >= 0 else {
      throw ChunkPlanError.invalidTolerance(toleranceSeconds)
    }
    guard !chunks.isEmpty else {
      throw ChunkPlanError.empty
    }

    for (expectedIndex, chunk) in chunks.enumerated() {
      guard chunk.index == expectedIndex else {
        throw ChunkPlanError.invalidIndex(
          expected: expectedIndex, actual: chunk.index)
      }
      guard chunk.startSeconds.isFinite, chunk.endSeconds.isFinite,
        chunk.startSeconds >= 0, chunk.endSeconds > chunk.startSeconds
      else {
        throw ChunkPlanError.invalidBounds(
          index: chunk.index,
          startSeconds: chunk.startSeconds,
          endSeconds: chunk.endSeconds)
      }
      if expectedIndex == 0 {
        guard abs(chunk.startSeconds) <= toleranceSeconds else {
          throw ChunkPlanError.incompleteCoverage(
            expectedDuration: durationSeconds,
            actualStart: chunk.startSeconds,
            actualEnd: chunks.last?.endSeconds ?? chunk.endSeconds)
        }
      } else {
        let previous = chunks[expectedIndex - 1]
        guard abs(previous.endSeconds - chunk.startSeconds) <= toleranceSeconds else {
          throw ChunkPlanError.nonContiguous(
            previousIndex: previous.index,
            previousEnd: previous.endSeconds,
            nextStart: chunk.startSeconds)
        }
      }
    }

    guard let lastEnd = chunks.last?.endSeconds,
      abs(lastEnd - durationSeconds) <= toleranceSeconds
    else {
      throw ChunkPlanError.incompleteCoverage(
        expectedDuration: durationSeconds,
        actualStart: chunks[0].startSeconds,
        actualEnd: chunks.last?.endSeconds ?? 0)
    }
    return self
  }
}

public enum ChunkPlanError: Error, LocalizedError, Sendable, Equatable {
  case invalidDuration(Double)
  case invalidTolerance(Double)
  case empty
  case invalidIndex(expected: Int, actual: Int)
  case invalidBounds(index: Int, startSeconds: Double, endSeconds: Double)
  case nonContiguous(previousIndex: Int, previousEnd: Double, nextStart: Double)
  case incompleteCoverage(
    expectedDuration: Double,
    actualStart: Double,
    actualEnd: Double)

  public var errorDescription: String? {
    switch self {
    case .invalidDuration(let seconds):
      return String(localized: "切塊音訊時長無效：\(seconds)")
    case .invalidTolerance(let seconds):
      return String(localized: "切塊容許誤差無效：\(seconds)")
    case .empty:
      return String(localized: "切塊計畫不可為空")
    case .invalidIndex(let expected, let actual):
      return String(localized: "切塊序號無效：預期 \(expected)，實際 \(actual)")
    case .invalidBounds(let index, let startSeconds, let endSeconds):
      return String(
        localized: "第 \(index) 塊範圍無效：\(startSeconds)–\(endSeconds)")
    case .nonContiguous(let previousIndex, let previousEnd, let nextStart):
      return String(
        localized:
          "第 \(previousIndex) 塊與下一塊不連續：\(previousEnd) → \(nextStart)")
    case .incompleteCoverage(let expectedDuration, let actualStart, let actualEnd):
      return String(
        localized:
          "切塊未完整覆蓋音訊：預期 0–\(expectedDuration)，實際 \(actualStart)–\(actualEnd)")
    }
  }
}

/// Plans low-cost, location-bound chunk boundaries without loading an inference model.
public protocol ChunkPlanning: Sendable {
  func plan(
    audioURL: URL,
    durationSeconds: Double,
    options: TranscriptionOptions
  ) async throws -> ChunkPlan
}

/// Transcribes one independent chunk.
///
/// Every emitted segment timestamp is chunk-local. The orchestrator owns the
/// recording-global offset and always overwrites `chunkIndex`.
public protocol ChunkTranscribing: Sendable {
  func transcribeChunk(
    audio: AudioRef,
    chunk: ChunkPlan.Chunk,
    options: TranscriptionOptions
  ) -> AsyncThrowingStream<EngineEvent, Error>
}
