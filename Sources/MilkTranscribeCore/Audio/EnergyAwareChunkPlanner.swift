@preconcurrency import AVFoundation
import Foundation

/// Reproduces MILK Transcribe's existing low-energy chunk boundary behavior without loading MLX.
///
/// Around each nominal maximum-duration boundary, the planner finds the first
/// lowest-energy 100 ms window within ±5 seconds and cuts at its center.
public struct EnergyAwareChunkPlanner: ChunkPlanning, Sendable {
  public let searchExpansionSeconds: Double
  public let energyWindowMilliseconds: Double

  public init(
    searchExpansionSeconds: Double = 5,
    energyWindowMilliseconds: Double = 100
  ) {
    self.searchExpansionSeconds = searchExpansionSeconds
    self.energyWindowMilliseconds = energyWindowMilliseconds
  }

  public func plan(
    audioURL: URL,
    durationSeconds: Double,
    options: TranscriptionOptions
  ) async throws -> ChunkPlan {
    let searchExpansionSeconds = self.searchExpansionSeconds
    let energyWindowMilliseconds = self.energyWindowMilliseconds
    return try await Task.detached(priority: .userInitiated) {
      try Self.planSynchronously(
        audioURL: audioURL,
        durationSeconds: durationSeconds,
        options: options,
        searchExpansionSeconds: searchExpansionSeconds,
        energyWindowMilliseconds: energyWindowMilliseconds)
    }.value
  }

  private static func planSynchronously(
    audioURL: URL,
    durationSeconds: Double,
    options: TranscriptionOptions,
    searchExpansionSeconds: Double,
    energyWindowMilliseconds: Double
  ) throws -> ChunkPlan {
    guard FileManager.default.fileExists(atPath: audioURL.path) else {
      throw MilkTranscribeError.fileNotFound(audioURL.path)
    }
    guard durationSeconds.isFinite, durationSeconds > 0 else {
      throw ChunkPlanError.invalidDuration(durationSeconds)
    }
    guard searchExpansionSeconds.isFinite, searchExpansionSeconds >= 0,
      energyWindowMilliseconds.isFinite, energyWindowMilliseconds > 0
    else {
      throw MilkTranscribeError.invalidInput("切塊能量搜尋參數無效")
    }

    let file: AVAudioFile
    do {
      file = try AVAudioFile(forReading: audioURL)
    } catch {
      throw MilkTranscribeError.audioDecodeFailed(
        "無法開啟 \(audioURL.lastPathComponent)：\(error.localizedDescription)")
    }

    let format = file.processingFormat
    guard format.channelCount == 1 else {
      throw MilkTranscribeError.invalidInput("切塊輸入必須是 mono 音訊")
    }
    let sampleRate = Int(format.sampleRate.rounded())
    guard sampleRate > 0,
      abs(format.sampleRate - Double(sampleRate)) < 0.001
    else {
      throw MilkTranscribeError.invalidInput("切塊輸入的 sample rate 無效")
    }
    let totalFrames = Int(file.length)
    guard totalFrames > 0 else {
      throw MilkTranscribeError.audioDecodeFailed("切塊輸入不可為空")
    }

    let resolvedChunkDuration = options.resolvedChunkDuration(
      durationSeconds: durationSeconds)
    guard resolvedChunkDuration.isFinite, resolvedChunkDuration > 0,
      resolvedChunkDuration <= Double(Float.greatestFiniteMagnitude)
    else {
      throw MilkTranscribeError.invalidInput("chunkDuration 必須是有限正數")
    }

    // Match the existing upstream implementation's Float-based frame conversion.
    let chunkDuration = Float(resolvedChunkDuration)
    let totalSeconds = Float(totalFrames) / Float(sampleRate)
    if totalSeconds <= chunkDuration {
      let plan = ChunkPlan(chunks: [
        .init(
          index: 0,
          startSeconds: 0,
          endSeconds: Double(totalFrames) / Double(sampleRate))
      ])
      return try plan.validated(
        durationSeconds: Double(totalFrames) / Double(sampleRate),
        toleranceSeconds: 1.0 / Double(sampleRate))
    }

    let maximumChunkFrames = Int(chunkDuration * Float(sampleRate))
    let searchFrames = Int(Float(searchExpansionSeconds) * Float(sampleRate))
    let energyWindowFrames = Int(
      Float(energyWindowMilliseconds) * Float(sampleRate) / 1_000)
    guard maximumChunkFrames > 0, energyWindowFrames > 0 else {
      throw MilkTranscribeError.invalidInput("切塊參數小於一個 audio frame")
    }

    var chunks: [ChunkPlan.Chunk] = []
    var startFrame = 0
    while startFrame < totalFrames {
      let nominalEnd = min(startFrame + maximumChunkFrames, totalFrames)
      if nominalEnd >= totalFrames {
        chunks.append(
          chunk(
            index: chunks.count,
            startFrame: startFrame,
            endFrame: totalFrames,
            sampleRate: sampleRate))
        break
      }

      let searchStart = max(startFrame, nominalEnd - searchFrames)
      let searchEnd = min(totalFrames, nominalEnd + searchFrames)
      let cutFrame: Int
      if searchEnd - searchStart > energyWindowFrames {
        let samples = try readFrames(
          file: file,
          format: format,
          startFrame: searchStart,
          frameCount: searchEnd - searchStart)
        let lowestWindowStart = lowestEnergyWindowStart(
          samples: samples,
          windowFrames: energyWindowFrames)
        cutFrame =
          searchStart + lowestWindowStart + energyWindowFrames / 2
      } else {
        cutFrame = nominalEnd
      }

      // The legacy splitter always advances by at least one second.
      let advancedCut = max(cutFrame, startFrame + sampleRate)
      let actualEnd = min(advancedCut, totalFrames)
      chunks.append(
        chunk(
          index: chunks.count,
          startFrame: startFrame,
          endFrame: actualEnd,
          sampleRate: sampleRate))
      startFrame = actualEnd
    }

    let actualDuration = Double(totalFrames) / Double(sampleRate)
    return try ChunkPlan(chunks: chunks).validated(
      durationSeconds: actualDuration,
      toleranceSeconds: 1.0 / Double(sampleRate))
  }

  private static func readFrames(
    file: AVAudioFile,
    format: AVAudioFormat,
    startFrame: Int,
    frameCount: Int
  ) throws -> [Float] {
    guard
      let buffer = AVAudioPCMBuffer(
        pcmFormat: format,
        frameCapacity: AVAudioFrameCount(frameCount))
    else {
      throw MilkTranscribeError.audioDecodeFailed("切塊緩衝區配置失敗")
    }
    file.framePosition = AVAudioFramePosition(startFrame)
    do {
      try file.read(
        into: buffer,
        frameCount: AVAudioFrameCount(frameCount))
    } catch {
      throw MilkTranscribeError.audioDecodeFailed(error.localizedDescription)
    }
    guard let channel = buffer.floatChannelData?[0] else {
      throw MilkTranscribeError.audioDecodeFailed("切塊輸入沒有可讀取的聲道")
    }
    return Array(
      UnsafeBufferPointer(
        start: channel,
        count: Int(buffer.frameLength)))
  }

  /// Returns the first minimum on ties, matching the existing splitter.
  private static func lowestEnergyWindowStart(
    samples: [Float],
    windowFrames: Int
  ) -> Int {
    var rollingEnergy: Float = 0
    for sample in samples[0..<windowFrames] {
      rollingEnergy += sample * sample
    }
    var minimumEnergy = rollingEnergy
    var minimumIndex = 0
    let finalStart = samples.count - windowFrames
    guard finalStart > 0 else { return 0 }

    for index in 1...finalStart {
      let outgoing = samples[index - 1]
      let incoming = samples[index + windowFrames - 1]
      rollingEnergy += incoming * incoming - outgoing * outgoing
      if rollingEnergy < minimumEnergy {
        minimumEnergy = rollingEnergy
        minimumIndex = index
      }
    }
    return minimumIndex
  }

  private static func chunk(
    index: Int,
    startFrame: Int,
    endFrame: Int,
    sampleRate: Int
  ) -> ChunkPlan.Chunk {
    ChunkPlan.Chunk(
      index: index,
      startSeconds: Double(startFrame) / Double(sampleRate),
      endSeconds: Double(endFrame) / Double(sampleRate))
  }
}
