import Foundation
import HuggingFace
import MLX
import MLXAudioVAD
import MilkTranscribeCore

/// Pinned, reusable Silero VAD lifecycle. The live runtime delegates inference
/// here so model management and actual execution share the same instance.
public actor LocalVADBackend: ComputeBackend {
  public static let repo = "mlx-community/silero-vad"
  public static let revision = "7bc17f22d3c0451bd3a6cd71e759b009271ff49a"
  public static let modelId = "\(repo)@\(revision)"
  public static let expectedMB = 2.08
  public static let minimumWeightBytes: Int64 = 2_179_454

  public nonisolated let location = ComputeLocation.local

  private var model: SileroVAD?
  private var streamingState: SileroVADStreamingState?

  public init() {}

  public func state() -> BackendState {
    let downloaded = ModelCatalog.isPinnedAudioSnapshotComplete(
      ModelCatalog.modelDirectory(repo: Self.repo, revision: Self.revision),
      minimumWeightBytes: Self.minimumWeightBytes,
      requiresTokenizer: false)
    return BackendState(
      location: .local,
      isAvailable: true,
      modelId: Self.modelId,
      needsDownload: !downloaded,
      downloadFraction: ModelCatalog.statuses()
        .first(where: { $0.id == "silero" })?.fraction)
  }

  public func prepare() async throws {
    if model == nil {
      let directory = try await Self.downloadedModelDirectory()
      model = try SileroVAD.fromModelDirectory(directory)
    }
    guard let model else {
      throw MilkTranscribeError.liveSession(String(localized: "VAD 模型未載入"))
    }
    streamingState = try model.initialState()
  }

  public func release() {
    model = nil
    streamingState = nil
    Memory.clearCache()
  }

  func speechProbability(for hop: [Float]) throws -> Float {
    guard hop.count == 512, let model, let streamingState else {
      throw MilkTranscribeError.liveSession(String(localized: "VAD runtime 尚未準備完成"))
    }
    let (probability, newState) = try model.feed(
      chunk: MLXArray(hop),
      state: streamingState)
    self.streamingState = newState
    guard let value = probability.asArray(Float.self).first, value.isFinite else {
      throw MilkTranscribeError.liveSession(String(localized: "VAD 回傳無效機率"))
    }
    return value
  }

  func resetSession() {
    streamingState = nil
  }

  private static func downloadedModelDirectory() async throws -> URL {
    guard let repoId = Repo.ID(rawValue: repo) else {
      throw MilkTranscribeError.invalidInput("無效的模型 repository：\(repo)")
    }
    let directory = ModelCatalog.modelDirectory(repo: repo, revision: revision)
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: true)
    _ = try await HubClient.default.downloadSnapshot(
      of: repoId,
      kind: .model,
      to: directory,
      revision: revision,
      matching: ["*.safetensors", "*.json"])
    return directory
  }
}

/// Pinned, reusable Smart Turn lifecycle.
public actor LocalSmartTurnBackend: ComputeBackend {
  public static let repo = "mlx-community/smart-turn-v3"
  public static let revision = "74af1538ebace37b0fcc667a6a8a3d902d73eee0"
  public static let modelId = "\(repo)@\(revision)"
  public static let expectedMB = 30.5
  public static let minimumWeightBytes: Int64 = 32_010_016

  public nonisolated let location = ComputeLocation.local

  private var model: SmartTurnModel?

  public init() {}

  public func state() -> BackendState {
    let downloaded = ModelCatalog.isPinnedAudioSnapshotComplete(
      ModelCatalog.modelDirectory(repo: Self.repo, revision: Self.revision),
      minimumWeightBytes: Self.minimumWeightBytes,
      requiresTokenizer: false)
    return BackendState(
      location: .local,
      isAvailable: true,
      modelId: Self.modelId,
      needsDownload: !downloaded,
      downloadFraction: ModelCatalog.statuses()
        .first(where: { $0.id == "smartturn" })?.fraction)
  }

  public func prepare() async throws {
    guard model == nil else { return }
    guard let repoId = Repo.ID(rawValue: Self.repo) else {
      throw MilkTranscribeError.invalidInput("無效的模型 repository：\(Self.repo)")
    }
    let directory = ModelCatalog.modelDirectory(
      repo: Self.repo, revision: Self.revision)
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: true)
    _ = try await HubClient.default.downloadSnapshot(
      of: repoId,
      kind: .model,
      to: directory,
      revision: Self.revision,
      matching: ["*.safetensors", "*.json"])
    model = try SmartTurnModel.fromModelDirectory(directory)
  }

  public func release() {
    model = nil
    Memory.clearCache()
  }

  func endpointIsComplete(for samples: [Float]) throws -> Bool {
    guard !samples.isEmpty, let model else {
      throw MilkTranscribeError.liveSession(String(localized: "SmartTurn runtime 尚未準備完成"))
    }
    let output = try model.predictEndpoint(
      MLXArray(samples),
      sampleRate: 16_000,
      threshold: nil)
    return output.prediction == 1
  }
}

/// Local Core Audio + MLX implementation of the live-session runtime contract.
public actor LocalLiveRuntime: LiveSessionRuntime {
  public nonisolated let transcriptionModelId: String
  public nonisolated let vadBackend: LocalVADBackend
  public nonisolated let smartTurnBackend: LocalSmartTurnBackend

  private let transcriber: MossTranscriber
  private let speakerEngine: (any SpeakerEmbeddingEngine)?
  private let inferenceLane: LocalInferenceLane
  /// 錄音期間的入場保留。`resetSession()` 是唯一的釋放點。
  private var reservation: LocalInferenceReservation?

  private var micCapture: MicCapture?
  private var systemCapture: SystemAudioCapture?

  public init(
    transcriber: MossTranscriber,
    speakerEngine: (any SpeakerEmbeddingEngine)?,
    vadBackend: LocalVADBackend = LocalVADBackend(),
    smartTurnBackend: LocalSmartTurnBackend = LocalSmartTurnBackend(),
    inferenceLane: LocalInferenceLane = .shared
  ) {
    self.transcriber = transcriber
    self.speakerEngine = speakerEngine
    self.vadBackend = vadBackend
    self.smartTurnBackend = smartTurnBackend
    self.inferenceLane = inferenceLane
    self.transcriptionModelId = transcriber.modelId
  }

  /// 順序不能反：`preload()` 會取得 lease，先拿到入場保留才不會排在一個
  /// 最長 6.4 分鐘的批次工作後面。保留取得失敗（`interactiveAdmissionTimeout`）
  /// 直接往上丟給 `LiveSessionManager.start()`，由 UI 給使用者可行動的選擇。
  public func prepare() async throws {
    if reservation == nil {
      // `beginInteractiveSession()` 是跨 actor 的 await，本 actor 會在這裡重入：
      // 兩個並行的 `prepare()` 都會看到 `reservation == nil`、各自拿到一份保留，
      // 而 `self.reservation` 只留得下最後一份。被覆蓋掉的那份沒有任何釋放路徑，
      // 於是 `canAdmit(.batch)` 永遠是 false——整個 process 生命週期內所有檔案轉錄、
      // 語者推論與摘要都會停在「等待本機 GPU」，而且 1.8GB 的 MOSS 也永遠卸不掉。
      // 檢查必須在 await 之後重做，輸的那一份當場歸還。
      let acquired = try await inferenceLane.beginInteractiveSession()
      if reservation == nil {
        reservation = acquired
      } else {
        await inferenceLane.endInteractiveSession(acquired)
      }
    }
    do {
      try await vadBackend.prepare()
      try await smartTurnBackend.prepare()
      try await transcriber.preload()
    } catch {
      await releaseReservation()
      throw error
    }
  }

  public func startCapture(
    source: LiveAudioSource
  ) throws -> AsyncStream<[Float]> {
    guard micCapture == nil, systemCapture == nil else {
      throw MilkTranscribeError.liveSession(String(localized: "音訊擷取已啟動"))
    }
    switch source {
    case .microphone:
      let capture = MicCapture()
      let stream = try capture.start()
      micCapture = capture
      return stream
    case .system, .both:
      let capture = SystemAudioCapture()
      let stream = try capture.start(includeMicrophone: source == .both)
      systemCapture = capture
      return stream
    }
  }

  public func stopCapture() {
    micCapture?.stop()
    micCapture = nil
    systemCapture?.stop()
    systemCapture = nil
  }

  public func speechProbability(for hop: [Float]) async throws -> Float {
    try await vadBackend.speechProbability(for: hop)
  }

  public func endpointIsComplete(for samples: [Float]) async throws -> Bool {
    try await smartTurnBackend.endpointIsComplete(for: samples)
  }

  public func transcribeTurn(
    samples: [Float],
    offsetSeconds: Double,
    prompt: String?
  ) async throws -> LiveTurnTranscription {
    let segments = try await transcriber.transcribeSamples(
      samples,
      offsetSeconds: offsetSeconds,
      prompt: prompt)
    return LiveTurnTranscription(
      segments: segments,
      modelId: transcriptionModelId)
  }

  public func speakerEmbedding(
    for samples: [Float]
  ) async throws -> LiveSpeakerEmbedding? {
    guard let speakerEngine else { return nil }
    let vectors = try await speakerEngine.embeddings(for: [samples])
    guard vectors.count == 1,
      let vector = vectors.first,
      vector.count == speakerEngine.dimensions,
      vector.allSatisfy(\.isFinite)
    else {
      throw MilkTranscribeError.speakerAnalysisFailed(
        String(localized: "即時聲紋結果數量或維度不符"))
    }
    return LiveSpeakerEmbedding(
      vector: vector,
      modelId: speakerEngine.modelId)
  }

  /// `LiveSessionManager` 的每一條退出路徑都會走到 `cleanupSession()` → 這裡，
  /// 所以這是入場保留的唯一釋放點。冪等。
  public func resetSession() async {
    stopCapture()
    await vadBackend.resetSession()
    await releaseReservation()
    Memory.clearCache()
  }

  private func releaseReservation() async {
    guard let reservation else { return }
    self.reservation = nil
    await inferenceLane.endInteractiveSession(reservation)
  }
}
