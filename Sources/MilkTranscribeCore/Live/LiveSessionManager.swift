import Foundation
import MilkTranscribeData

/// Business-level live recording pipeline.
///
/// Capture devices and local inference live behind `LiveSessionRuntime`. This actor owns the
/// session state machine, post-processing, persistence, identity hints, and downstream jobs.
public actor LiveSessionManager: LiveSessionControlling {
  private let services: MilkTranscribeServices
  private let runtime: any LiveSessionRuntime
  private let postProcess: PostProcessRegistry
  private let transcriptionModelId: String

  private var pumpTask: Task<Void, Never>?
  private var subscribers: [UUID: AsyncStream<LiveEvent>.Continuation] = [:]

  /// `start()` 的同步佔位。`sessionId` 要等 `runtime.prepare()`／`startCapture()`
  /// 之後才寫得下去，中間全是 suspension point，光靠 `sessionId == nil` 擋不住
  /// 兩個並行的 `start()`（UI 一條、`POST /v1/live/sessions` 一條）。兩個都跑進去的話，
  /// 慢的那個會在 `startCapture` 丟「音訊擷取已啟動」，然後它的 catch 會把**贏家**的
  /// session 一起拆掉（`cleanupSession()` → `runtime.resetSession()`）。
  private var starting = false

  private var sessionId: String?
  private var collectionId: String?
  private var hotwordPrompt: String?
  private var state: LiveSessionState = .idle
  private var sessionChain: [String] = []
  private var streamingSteps: [any PostProcessStep] = []

  private var allSamples: [Float] = []
  private var pending: [Float] = []
  private var preRoll: [Float] = []
  private var turnBuffer: [Float] = []
  private var turnStartSample = 0
  private var detector = TurnDetector()
  private var turnCounter = 0
  private var hopsSinceLevel = 0

  private struct FinishedTurn: Sendable {
    var turnId: Int
    var segments: [MossSegment]
    var modelId: String
  }
  private var finishedTurns: [FinishedTurn] = []

  /// 512 samples at 16 kHz = 32 ms.
  private static let hopSize = 512
  private static let preRollSamples = 4_800

  public init(services: MilkTranscribeServices, runtime: any LiveSessionRuntime) {
    self.services = services
    self.runtime = runtime
    self.postProcess = services.postProcess
    self.transcriptionModelId = runtime.transcriptionModelId
  }

  public var isActive: Bool { sessionId != nil }

  public func start(
    collectionId: String?,
    source: LiveAudioSource = .microphone
  ) async throws -> String {
    guard sessionId == nil, !starting else {
      throw MilkTranscribeError.liveSession(String(localized: "已有進行中的 session"))
    }
    try ModelIdentifier.requireCurrent(transcriptionModelId)
    // 在第一個 await 之前佔位，這一輪才真的是獨佔的。
    starting = true
    defer { starting = false }
    setState(.preparingModels)
    self.collectionId = collectionId

    do {
      hotwordPrompt = try await HotwordPromptBuilder(database: services.database)
        .prompt(forCollection: collectionId)
      let rawChain = try await services.settings.get(
        SettingsRepository.Key.postprocessDefaultChain)
      sessionChain = postProcess.parseChain(rawChain)
      streamingSteps = postProcess.streamingSteps(for: sessionChain)

      try await runtime.prepare()
      resetBuffers()
      let stream = try await runtime.startCapture(source: source)

      let id = UUID().uuidString
      sessionId = id
      setState(.listening)
      pumpTask = Task { [weak self] in
        for await chunk in stream {
          guard !Task.isCancelled else { break }
          await self?.ingest(chunk)
        }
      }
      return id
    } catch {
      await teardownCapture()
      setState(.idle)
      await cleanupSession()
      throw error
    }
  }

  /// 每個 await 之後都要重新確認自己還是同一個 session。
  ///
  /// actor 在每個 suspension point 都可能重入：「按停止 → 還沒存完 → 又按取消／又按開始」
  /// 會讓這一輪的收尾寫出幽靈錄音，或把新 session 的緩衝當成舊 session 的內容存檔。
  private func isCurrentSession(_ token: String?) -> Bool {
    token != nil && sessionId == token
  }

  public func stop() async throws -> String {
    guard let token = sessionId else {
      throw MilkTranscribeError.liveSession(String(localized: "沒有進行中的 session"))
    }
    await teardownCapture()
    guard isCurrentSession(token) else {
      throw MilkTranscribeError.liveSession(String(localized: "session 已結束"))
    }
    setState(.finalizing)

    if !turnBuffer.isEmpty {
      await finalizeTurn(session: token)
    }
    guard isCurrentSession(token) else {
      throw MilkTranscribeError.liveSession(String(localized: "session 已結束"))
    }

    do {
      let recordingId = try await save()
      // save() 內有多個 await；期間若被 cancel／重新 start，這一輪就不該再改動狀態，
      // 但錄音本身已經落地，仍要把 id 回傳給呼叫端。
      guard isCurrentSession(token) else { return recordingId }
      broadcast(.saved(recordingId: recordingId))
      setState(.done)
      await cleanupSession()
      return recordingId
    } catch {
      guard isCurrentSession(token) else { throw error }
      broadcast(.failed(String(localized: "存檔失敗：\(error.localizedDescription)")))
      setState(.idle)
      await cleanupSession()
      throw error
    }
  }

  public func cancel() async {
    await teardownCapture()
    setState(.idle)
    await cleanupSession()
  }

  public func subscribe() -> AsyncStream<LiveEvent>? {
    guard sessionId != nil else { return nil }
    let id = UUID()
    let (stream, continuation) = AsyncStream.makeStream(
      of: LiveEvent.self,
      bufferingPolicy: .bufferingNewest(256))
    subscribers[id] = continuation
    continuation.yield(.stateChanged(state))
    continuation.onTermination = { [weak self] _ in
      Task { await self?.unsubscribe(id) }
    }
    return stream
  }

  private func ingest(_ chunk: [Float]) async {
    guard let token = sessionId else { return }
    allSamples.append(contentsOf: chunk)
    pending.append(contentsOf: chunk)
    while pending.count >= Self.hopSize, isCurrentSession(token) {
      let hop = Array(pending.prefix(Self.hopSize))
      pending.removeFirst(Self.hopSize)
      await processHop(hop, session: token)
    }
  }

  private func processHop(_ hop: [Float], session token: String) async {
    let probability: Float
    do {
      probability = try await runtime.speechProbability(for: hop)
    } catch {
      guard isCurrentSession(token) else { return }
      await failRuntime(
        String(localized: "VAD 失敗：\(error.localizedDescription)"))
      return
    }
    // VAD 期間 session 可能已經被停止／取消／換成新的一輪，此時這個 hop 的樣本
    // 已經不屬於現行 session，繼續往下寫會污染新 session 的緩衝。
    guard isCurrentSession(token) else { return }

    hopsSinceLevel += 1
    if hopsSinceLevel >= 10 {
      hopsSinceLevel = 0
      let meanSquare = hop.reduce(Float(0)) { $0 + $1 * $1 } / Float(hop.count)
      broadcast(.level(Double(min(meanSquare.squareRoot() * 4, 1))))
    }

    if detector.isInTurn {
      turnBuffer.append(contentsOf: hop)
    } else {
      preRoll.append(contentsOf: hop)
      if preRoll.count > Self.preRollSamples {
        preRoll.removeFirst(preRoll.count - Self.preRollSamples)
      }
    }

    let action = detector.process(
      speechProbability: probability,
      hopMs: Double(Self.hopSize) / 16.0)
    switch action {
    case .none:
      break
    case .startTurn:
      turnCounter += 1
      turnStartSample = max(0, allSamples.count - preRoll.count)
      turnBuffer = preRoll
      preRoll = []
      setState(.inTurn)
      broadcast(
        .turnStarted(
          turnId: turnCounter,
          atSeconds: Double(turnStartSample) / 16_000.0))
    case .requestEndpointCheck:
      do {
        let window = Array(turnBuffer.suffix(8 * 16_000))
        let complete = try await runtime.endpointIsComplete(for: window)
        guard isCurrentSession(token) else { return }
        if case .closeTurn = detector.endpointResult(isComplete: complete) {
          await finalizeTurn(session: token)
        }
      } catch {
        guard isCurrentSession(token) else { return }
        await failRuntime(
          String(localized: "語意斷句失敗：\(error.localizedDescription)"))
      }
    case .closeTurn:
      await finalizeTurn(session: token)
    }
  }

  private func finalizeTurn(session token: String) async {
    let samples = turnBuffer
    turnBuffer = []
    guard samples.count >= 4_000 else {
      setState(.listening)
      return
    }
    let startSeconds = Double(turnStartSample) / 16_000.0
    let turnId = turnCounter
    setState(.transcribingTurn)

    do {
      let transcription = try await runtime.transcribeTurn(
        samples: samples,
        offsetSeconds: startSeconds,
        prompt: hotwordPrompt)
      // turn 轉錄可能跑上數秒；期間 session 可能已經結束或換成新的一輪，
      // 此時這段文字不屬於現行 session，寫進 finishedTurns 會變成別人的錄音內容。
      guard isCurrentSession(token) else { return }
      try ModelIdentifier.requireCurrent(transcription.modelId)
      guard transcription.modelId == transcriptionModelId else {
        throw MilkTranscribeDataError.inconsistentModelIdentifiers
      }

      var display = transcription.segments
      if !streamingSteps.isEmpty {
        for index in display.indices {
          display[index].text = await postProcess.applyPreview(
            streamingSteps,
            to: display[index].text)
        }
      }
      guard isCurrentSession(token) else { return }

      let hint = await speakerHint(
        samples: samples,
        hasSegments: !transcription.segments.isEmpty,
        session: token)
      guard isCurrentSession(token) else { return }
      finishedTurns.append(
        FinishedTurn(
          turnId: turnId,
          segments: transcription.segments,
          modelId: transcription.modelId))
      broadcast(
        .turnFinal(
          turnId: turnId,
          segments: display,
          personId: hint.personId,
          personName: hint.personName,
          confidence: hint.confidence))
    } catch {
      guard isCurrentSession(token) else { return }
      // 走 `describe` 而不是 `localizedDescription`：停止／放棄會取消 pump task，
      // 已經在飛的 turn 有機會撞上取消，而 `CancellationError` 不是 `LocalizedError`，
      // 直接印會在 UI 上變成「The operation couldn't be completed. (Swift.CancellationError…)」。
      broadcast(
        .failed(
          String(localized: "turn 轉錄失敗：\(JobLifecycle.describe(error))")))
    }
    if isCurrentSession(token) {
      setState(.listening)
    }
  }

  private func speakerHint(
    samples: [Float],
    hasSegments: Bool,
    session token: String
  ) async -> (personId: String?, personName: String?, confidence: Double?) {
    guard hasSegments else { return (nil, nil, nil) }
    do {
      let clip = Array(samples.prefix(10 * 16_000))
      guard let embedding = try await runtime.speakerEmbedding(for: clip) else {
        return (nil, nil, nil)
      }
      try ModelIdentifier.requireCurrent(embedding.modelId)
      let candidates = try await services.identity.matchCandidates(
        collectionId: collectionId)
      guard
        case .auto(let personId, let score) = PersonMatcher.match(
          centroid: embedding.vector,
          modelId: embedding.modelId,
          candidates: candidates,
          thresholds: .live)
      else {
        return (nil, nil, nil)
      }
      guard let person = try await services.persons.fetch(id: personId) else {
        throw MilkTranscribeError.notFound("person \(personId)")
      }
      return (personId, person.name, score)
    } catch {
      guard isCurrentSession(token) else { return (nil, nil, nil) }
      broadcast(
        .failed(
          String(localized: "即時人物提示失敗：\(error.localizedDescription)")))
      return (nil, nil, nil)
    }
  }

  /// 這一輪要落地的內容**全部**在第一個 await 之前同步快照。
  ///
  /// `save()` 是唯一沒有 token 重檢的路徑，而它中間會停在「寫 WAV／peaks」與
  /// 「插入 recording」上好幾秒。actor 在那些 suspension point 會重入：一個併發的
  /// `cancel()`（「放棄」鈕在 `.finalizing` 已停用，但結束 app 的放棄路徑仍會呼叫）或 runtime 失敗走的
  /// `failRuntime()`，都會經由 `cleanupSession()` → `resetBuffers()` 把
  /// `finishedTurns`／`sessionChain` 清成空。await 之後才讀的話，落地的是
  /// 「音訊在、逐字稿是空的」幽靈錄音，而且 `stop()` 仍回報成功、UI 還會跳過去。
  private func save() async throws -> String {
    let samples = allSamples
    let turns = finishedTurns.sorted(by: { $0.turnId < $1.turnId })
    let chain = sessionChain
    let recordingCollectionId = collectionId

    let formatter = DateFormatter()
    formatter.dateFormat = "yyyy-MM-dd HH:mm"
    let recording = RecordingRecord(
      title: String(localized: "即時錄音 \(formatter.string(from: Date()))"),
      sourceType: .live,
      durationSeconds: Double(samples.count) / 16_000.0,
      collectionId: recordingCollectionId)

    let audioStore = ManagedAudioStore(dataDirectory: services.dataDirectory)
    let wavURL = audioStore.audioURL(for: recording.id)
    let peaksURL = audioStore.peaksURL(for: recording.id)
    try await Task.detached(priority: .userInitiated) {
      try AudioFileWriter.writeWav16kMono(samples, to: wavURL)
      try AudioFileWriter.writePeaks(samples, to: peaksURL)
    }.value
    try await services.recordings.insert(recording)

    let modelIds = Set(turns.map(\.modelId))
    guard modelIds.count <= 1,
      modelIds.first == nil || modelIds.first == transcriptionModelId
    else {
      throw MilkTranscribeDataError.inconsistentModelIdentifiers
    }
    let transcript = TranscriptRecord(
      recordingId: recording.id,
      engine: "moss",
      modelRevision: transcriptionModelId,
      chunking: .turn)
    var segmentRecords: [SegmentRecord] = []
    var index = 0
    for turn in turns {
      for segment in turn.segments {
        segmentRecords.append(
          SegmentRecord(
            transcriptId: transcript.id,
            idx: index,
            startTime: segment.start,
            endTime: segment.end,
            textRaw: segment.text,
            charCount: TextMetrics.charCount(segment.text),
            chunkIndex: turn.turnId,
            localSpeakerLabel: segment.speakerLabel))
        index += 1
      }
    }
    try await services.transcripts.insertTranscript(
      transcript,
      segments: segmentRecords)

    // 排程下游是 best-effort：錄音與逐字稿已經落地，排不出 job 不代表「存檔失敗」。
    // 讓它往上丟會讓使用者看到假的失敗訊息，然後找不到自己剛剛錄的東西。
    // 兩者都是隱含的自動流程 → 吃預設的 `.preserve`。
    if !segmentRecords.isEmpty {
      _ = try? await services.orchestrator.enqueueIdentify(
        recordingId: recording.id)
      if !chain.isEmpty {
        _ = try? await services.orchestrator.enqueuePostprocess(
          recordingId: recording.id,
          chain: chain)
      }
    }
    return recording.id
  }

  private func failRuntime(_ message: String) async {
    broadcast(.failed(message))
    await teardownCapture()
    setState(.idle)
    await cleanupSession()
  }

  private func unsubscribe(_ id: UUID) {
    subscribers[id] = nil
  }

  private func setState(_ newState: LiveSessionState) {
    state = newState
    broadcast(.stateChanged(newState))
  }

  private func broadcast(_ event: LiveEvent) {
    for continuation in subscribers.values {
      continuation.yield(event)
    }
  }

  private func teardownCapture() async {
    pumpTask?.cancel()
    pumpTask = nil
    await runtime.stopCapture()
  }

  private func cleanupSession() async {
    for continuation in subscribers.values {
      continuation.finish()
    }
    subscribers.removeAll()
    sessionId = nil
    collectionId = nil
    hotwordPrompt = nil
    sessionChain = []
    streamingSteps = []
    resetBuffers()
    await runtime.resetSession()
  }

  private func resetBuffers() {
    allSamples = []
    pending = []
    preRoll = []
    turnBuffer = []
    finishedTurns = []
    detector = TurnDetector()
    turnCounter = 0
    turnStartSample = 0
    hopsSinceLevel = 0
  }
}
