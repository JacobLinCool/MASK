import Foundation
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

private struct LiveNoopBackend: TranscriptionBackend {
  let location: ComputeLocation = .local

  func state() async -> BackendState {
    BackendState(
      location: .local,
      isAvailable: true,
      modelId: "milk-transcribe-tests/file-transcriber@abc123",
      needsDownload: false)
  }

  func prepare() async throws {}
  func release() async {}

  func transcribeChunk(
    audio: AudioRef,
    chunk: ChunkPlan.Chunk,
    options: TranscriptionOptions
  ) -> AsyncThrowingStream<EngineEvent, Error> {
    AsyncThrowingStream { $0.finish() }
  }
}

private actor LiveRuntimeSpy: LiveSessionRuntime {
  struct Snapshot: Sendable, Equatable {
    var prepareCount: Int
    var startCount: Int
    var stopCount: Int
    var resetCount: Int
    var transcribeCount: Int
  }

  nonisolated let transcriptionModelId = "milk-transcribe-tests/live-transcriber@abc123"

  /// 每個 turn 要吐幾句。預設 0 讓既有測試維持原本的形狀。
  private let segmentsPerTurn: Int

  init(segmentsPerTurn: Int = 0) {
    self.segmentsPerTurn = segmentsPerTurn
  }

  private var continuation: AsyncStream<[Float]>.Continuation?
  private var prepareCount = 0
  private var startCount = 0
  private var stopCount = 0
  private var resetCount = 0
  private var transcribeCount = 0

  func prepare() {
    prepareCount += 1
  }

  func startCapture(
    source: LiveAudioSource
  ) -> AsyncStream<[Float]> {
    startCount += 1
    let (stream, continuation) = AsyncStream.makeStream(of: [Float].self)
    self.continuation = continuation
    return stream
  }

  func stopCapture() {
    stopCount += 1
    continuation?.finish()
    continuation = nil
  }

  /// 有訊號＝說話、全靜音＝沒說話，測試才驅動得出 turn 邊界。
  func speechProbability(for hop: [Float]) throws -> Float {
    guard hop.count == 512 else {
      throw MilkTranscribeError.liveSession("invalid test hop")
    }
    return hop.contains(where: { $0 != 0 }) ? 0.9 : 0.0
  }

  func endpointIsComplete(for samples: [Float]) -> Bool {
    true
  }

  func transcribeTurn(
    samples: [Float],
    offsetSeconds: Double,
    prompt: String?
  ) -> LiveTurnTranscription {
    transcribeCount += 1
    let segments = (0..<segmentsPerTurn).map { index in
      MossSegment(
        start: offsetSeconds + Double(index),
        end: offsetSeconds + Double(index) + 1,
        speakerLabel: "S01",
        text: "turn \(transcribeCount) 第 \(index + 1) 句")
    }
    return LiveTurnTranscription(
      segments: segments,
      modelId: transcriptionModelId)
  }

  func speakerEmbedding(for samples: [Float]) -> LiveSpeakerEmbedding? {
    nil
  }

  func resetSession() {
    resetCount += 1
    continuation = nil
  }

  func emit(_ samples: [Float]) {
    continuation?.yield(samples)
  }

  func snapshot() -> Snapshot {
    Snapshot(
      prepareCount: prepareCount,
      startCount: startCount,
      stopCount: stopCount,
      resetCount: resetCount,
      transcribeCount: transcribeCount)
  }
}

@Suite("LiveSessionManager", .timeLimit(.minutes(1)))
struct LiveSessionManagerTests {
  @Test("Core manager owns lifecycle and persists runtime model provenance")
  func lifecycleAndPersistence() async throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("milk-transcribe-live-core-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
      at: directory,
      withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }

    let database = try AppDatabase.inMemory()
    let services = MilkTranscribeServices(
      database: database,
      transcriptionBackend: LiveNoopBackend(),
      dataDirectory: directory)
    let runtime = LiveRuntimeSpy()
    let manager = LiveSessionManager(
      services: services,
      runtime: runtime)

    _ = try await manager.start(
      collectionId: nil,
      source: .microphone)
    let events = try #require(await manager.subscribe())
    let processed = Task { () -> Bool in
      for await event in events {
        if case .level = event { return true }
      }
      return false
    }

    await runtime.emit([Float](repeating: 0.25, count: 5_120))
    #expect(await processed.value)

    let recordingId = try await manager.stop()
    #expect(!(await manager.isActive))

    let recording = try #require(
      try await services.recordings.fetch(id: recordingId))
    #expect(recording.sourceType == .live)
    let transcriptId = try #require(recording.activeTranscriptId)
    let transcript = try #require(
      try await services.transcripts.fetchTranscript(id: transcriptId))
    #expect(transcript.modelRevision == runtime.transcriptionModelId)
    #expect(transcript.chunking == .turn)

    let store = ManagedAudioStore(dataDirectory: directory)
    #expect(
      FileManager.default.fileExists(
        atPath: store.audioURL(for: recordingId).path))
    #expect(
      FileManager.default.fileExists(
        atPath: store.peaksURL(for: recordingId).path))

    let snapshot = await runtime.snapshot()
    #expect(snapshot.prepareCount == 1)
    #expect(snapshot.startCount == 1)
    #expect(snapshot.stopCount >= 1)
    #expect(snapshot.resetCount == 1)
    #expect(snapshot.transcribeCount == 1)
  }

  /// 存檔中途被「放棄」打斷，不得留下「音訊在、逐字稿是空的」幽靈錄音。
  ///
  /// `save()` 會停在寫 WAV／peaks 與插入 recording 上好幾秒，actor 在那裡會重入；
  /// `cancel()` 走 `cleanupSession()` → `resetBuffers()` 會把 `finishedTurns` 清空。
  /// 只要 `save()` 在第一個 await 之後才讀那些欄位，逐字稿就會是空的而 `stop()` 仍回報成功。
  ///
  /// 兩種結果都算正確：cancel 完全搶在前面（`stop()` 丟錯、什麼都沒落地），
  /// 或 `stop()` 成功且逐字稿完整。錯的是第三種——回傳 id、卻是空逐字稿。
  @Test("存檔中途被取消：要嘛整份不落地，要嘛逐字稿完整；不得存出空逐字稿")
  func cancelDuringSaveNeverPersistsEmptyTranscript() async throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("milk-transcribe-live-cancel-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
      at: directory,
      withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }

    let database = try AppDatabase.inMemory()
    let services = MilkTranscribeServices(
      database: database,
      transcriptionBackend: LiveNoopBackend(),
      dataDirectory: directory)
    // "none"＝空 chain，避免存檔後又排一個後處理 job 進來攪局。
    try await services.settings.set(
      SettingsRepository.Key.postprocessDefaultChain, "none")

    // 「放棄」落在 save() 的哪個 await 上是時序決定的，所以把延遲從 0 掃到 ~2ms，
    // 讓其中幾輪一定會落在寫 WAV／插 recording 的窗口內。
    var sawCompletedSave = false
    for attempt in 0..<12 {
      let runtime = LiveRuntimeSpy(segmentsPerTurn: 2)
      let manager = LiveSessionManager(services: services, runtime: runtime)

      _ = try await manager.start(collectionId: nil, source: .microphone)
      let events = try #require(await manager.subscribe())
      let turnFinished = Task { () -> Bool in
        for await event in events {
          if case .turnFinal = event { return true }
        }
        return false
      }
      // 語音 → 靜音，讓 TurnDetector 收掉一個 turn（樣本數要過 finalizeTurn 的 4000 門檻）。
      await runtime.emit([Float](repeating: 0.5, count: 512 * 40))
      await runtime.emit([Float](repeating: 0, count: 512 * 40))
      #expect(await turnFinished.value)

      let stopping = Task { try await manager.stop() }
      if attempt == 0 {
        await Task.yield()
      } else {
        try await Task.sleep(for: .microseconds(attempt * 200))
      }
      await manager.cancel()

      guard let recordingId = try? await stopping.value else {
        // cancel 完全搶在前面：stop() 丟錯、什麼都沒落地，這是正確結果。
        continue
      }
      sawCompletedSave = true
      let recording = try #require(try await services.recordings.fetch(id: recordingId))
      let transcriptId = try #require(recording.activeTranscriptId)
      let segments = try await services.transcripts.segments(transcriptId: transcriptId)
      #expect(
        segments.count == 2,
        "存檔回報成功卻只落地 \(segments.count) 句（第 \(attempt) 輪）")
    }
    #expect(sawCompletedSave, "12 輪都被 cancel 搶先，這個測試沒有真的驗到存檔路徑")
  }
}
