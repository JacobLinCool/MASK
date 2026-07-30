import Foundation
import Testing

@testable import MilkTranscribeCore

@Suite("AudioRef 與 ManagedAudioStore")
struct ManagedAudioStoreTests {
  @Test("DTO JSON round-trip 保留 recording-global 範圍")
  func audioReferenceRoundTrip() throws {
    let reference = AudioRef(
      recordingId: "recording-1",
      startSeconds: 12.5,
      endSeconds: 30.25)

    let data = try JSONEncoder().encode(reference)
    let decoded = try JSONDecoder().decode(AudioRef.self, from: data)

    #expect(decoded == reference)
    #expect(try decoded.validated() == reference)
  }

  @Test("不安全 ID 與無效時間範圍明確失敗")
  func rejectsInvalidReferences() {
    #expect(throws: AudioReferenceError.self) {
      try AudioRef(recordingId: "../escape").validated()
    }
    #expect(throws: AudioReferenceError.self) {
      try AudioRef(
        recordingId: "recording-1",
        startSeconds: 5,
        endSeconds: 5
      ).validated()
    }
    #expect(throws: AudioReferenceError.self) {
      try AudioRef(
        recordingId: "recording-1",
        startSeconds: .nan
      ).validated()
    }
  }

  @Test("managed 路徑只由 data directory 與 recording ID 推導")
  func derivesAndResolvesManagedPaths() throws {
    let temporaryDirectory = FileManager.default.temporaryDirectory
      .appendingPathComponent("milk-transcribe-store-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: temporaryDirectory) }

    let store = ManagedAudioStore(dataDirectory: temporaryDirectory)
    try store.createDirectories()
    let audioURL = store.audioURL(for: "recording-1")
    let peaksURL = store.peaksURL(for: "recording-1")

    #expect(
      audioURL
        == temporaryDirectory
        .appendingPathComponent("audio/recording-1.wav"))
    #expect(
      peaksURL
        == temporaryDirectory
        .appendingPathComponent("peaks/recording-1.peaks"))

    try Data([0]).write(to: audioURL)
    #expect(
      try store.resolve(AudioRef(recordingId: "recording-1"))
        == audioURL)
    #expect(throws: MilkTranscribeError.self) {
      try store.resolve(AudioRef(recordingId: "missing"))
    }
    #expect(throws: AudioReferenceError.self) {
      try store.resolve(AudioRef(recordingId: "../escape"))
    }
  }
}

@Suite("ChunkPlan")
struct ChunkPlanTests {
  @Test("DTO round-trip 並驗證完整連續覆蓋")
  func roundTripAndValidation() throws {
    let plan = ChunkPlan(chunks: [
      .init(index: 0, startSeconds: 0, endSeconds: 10),
      .init(index: 1, startSeconds: 10, endSeconds: 20),
    ])

    let data = try JSONEncoder().encode(plan)
    let decoded = try JSONDecoder().decode(ChunkPlan.self, from: data)

    #expect(decoded == plan)
    #expect(try decoded.validated(durationSeconds: 20) == plan)
  }

  @Test("空計畫、錯誤序號、gap 與不完整終點都拒絕")
  func rejectsBrokenPlans() {
    #expect(throws: ChunkPlanError.self) {
      try ChunkPlan(chunks: []).validated(durationSeconds: 1)
    }
    #expect(throws: ChunkPlanError.self) {
      try ChunkPlan(chunks: [
        .init(index: 1, startSeconds: 0, endSeconds: 1)
      ]).validated(durationSeconds: 1)
    }
    #expect(throws: ChunkPlanError.self) {
      try ChunkPlan(chunks: [
        .init(index: 0, startSeconds: 0, endSeconds: 1),
        .init(index: 1, startSeconds: 1.1, endSeconds: 2),
      ]).validated(durationSeconds: 2)
    }
    #expect(throws: ChunkPlanError.self) {
      try ChunkPlan(chunks: [
        .init(index: 0, startSeconds: 0, endSeconds: 1)
      ]).validated(durationSeconds: 2)
    }
  }
}

@Suite("EnergyAwareChunkPlanner")
struct EnergyAwareChunkPlannerTests {
  private let sampleRate = 16_000

  @Test("短音訊產生單一完整 chunk")
  func shortAudioIsOneChunk() async throws {
    let (directory, audioURL) = try writeAudio(
      samples: [Float](repeating: 0.25, count: sampleRate))
    defer { try? FileManager.default.removeItem(at: directory) }

    let plan = try await EnergyAwareChunkPlanner().plan(
      audioURL: audioURL,
      durationSeconds: 1,
      options: TranscriptionOptions(chunkDuration: 2))

    #expect(
      plan.chunks == [
        .init(index: 0, startSeconds: 0, endSeconds: 1)
      ])
  }

  @Test("在 nominal cut 附近第一個最低能量窗中心下刀")
  func selectsLowEnergyBoundaries() async throws {
    var samples = [Float](repeating: 0, count: sampleRate * 8)
    for index in samples.indices {
      let seconds = Double(index) / Double(sampleRate)
      let isSilent =
        (seconds >= 2 && seconds < 3)
        || (seconds >= 5 && seconds < 6)
      if !isSilent {
        samples[index] =
          index.isMultiple(of: 2) ? 0.75 : -0.75
      }
    }
    let (directory, audioURL) = try writeAudio(samples: samples)
    defer { try? FileManager.default.removeItem(at: directory) }

    let planner = EnergyAwareChunkPlanner(
      searchExpansionSeconds: 1.5,
      energyWindowMilliseconds: 100)
    let plan = try await planner.plan(
      audioURL: audioURL,
      durationSeconds: 8,
      options: TranscriptionOptions(chunkDuration: 3))

    #expect(plan.chunks.count == 3)
    #expect(abs(plan.chunks[0].endSeconds - 2.05) < 0.002)
    #expect(abs(plan.chunks[1].startSeconds - 2.05) < 0.002)
    #expect(abs(plan.chunks[1].endSeconds - 5.05) < 0.002)
    #expect(plan.chunks[2].endSeconds == 8)
    #expect(try plan.validated(durationSeconds: 8) == plan)
  }

  @Test("等能量時固定選搜尋區第一個 window")
  func flatEnergyTieIsDeterministic() async throws {
    let samples = [Float](repeating: 0.25, count: sampleRate * 5)
    let (directory, audioURL) = try writeAudio(samples: samples)
    defer { try? FileManager.default.removeItem(at: directory) }

    let planner = EnergyAwareChunkPlanner(
      searchExpansionSeconds: 0.5,
      energyWindowMilliseconds: 100)
    let first = try await planner.plan(
      audioURL: audioURL,
      durationSeconds: 5,
      options: TranscriptionOptions(chunkDuration: 2))
    let second = try await planner.plan(
      audioURL: audioURL,
      durationSeconds: 5,
      options: TranscriptionOptions(chunkDuration: 2))

    #expect(first == second)
    #expect(abs(first.chunks[0].endSeconds - 1.55) < 0.002)
    #expect(try first.validated(durationSeconds: 5) == first)
  }

  @Test("缺檔與非法 chunkDuration 明確失敗")
  func rejectsInvalidInput() async {
    let missing = FileManager.default.temporaryDirectory
      .appendingPathComponent("missing-\(UUID().uuidString).wav")
    await #expect(throws: MilkTranscribeError.self) {
      try await EnergyAwareChunkPlanner().plan(
        audioURL: missing,
        durationSeconds: 1,
        options: TranscriptionOptions(chunkDuration: 1))
    }

    let samples = [Float](repeating: 0.25, count: sampleRate)
    guard let (directory, audioURL) = try? writeAudio(samples: samples) else {
      Issue.record("無法建立 planner 測試音訊")
      return
    }
    defer { try? FileManager.default.removeItem(at: directory) }
    await #expect(throws: MilkTranscribeError.self) {
      try await EnergyAwareChunkPlanner().plan(
        audioURL: audioURL,
        durationSeconds: 1,
        options: TranscriptionOptions(chunkDuration: 0))
    }
  }

  private func writeAudio(samples: [Float]) throws -> (URL, URL) {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("milk-transcribe-planner-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
      at: directory,
      withIntermediateDirectories: true)
    let audioURL = directory.appendingPathComponent("audio.wav")
    try AudioFileWriter.writeWav16kMono(samples, to: audioURL)
    return (directory, audioURL)
  }
}
