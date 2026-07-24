import Foundation
import MLX
import MLXAudioVAD
import MaskCore
import MaskData

/// 即時錄音 session：mic → SileroVAD → TurnDetector（SmartTurn 語意斷句）→ MOSS 逐 turn 轉錄。
/// stop 後存為一般 recording，並排入正式 identify＋postprocess job（與檔案模式共用 pipeline）。
public actor LiveSessionManager: LiveSessionControlling {
    public static let vadRepo = "mlx-community/silero-vad"
    public static let smartTurnRepo = "mlx-community/smart-turn-v3"

    private let services: MaskServices
    private let transcriber: MossTranscriber
    private let speakerEngine: (any SpeakerEmbeddingEngine)?

    private var vad: SileroVAD?
    private var vadState: SileroVADStreamingState?
    private var smartTurn: SmartTurnModel?

    private var mic: MicCapture?
    private var systemCapture: SystemAudioCapture?
    private var pumpTask: Task<Void, Never>?
    private var subscribers: [UUID: AsyncStream<LiveEvent>.Continuation] = [:]

    private var sessionId: String?
    private var collectionId: String?
    /// 此 session 的 hotword prompt（依場景詞彙表＋成員組出；nil 場景＝預設場景）。
    /// session 開始時組一次，每個 turn 轉錄都帶上。
    private var hotwordPrompt: String?
    private var state: LiveSessionState = .idle
    /// 此 session 的後處理 chain（settings 預設）；快速步驟即時套用在 turn 顯示。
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
    }
    private var finishedTurns: [FinishedTurn] = []

    /// 512 samples @16kHz = 32ms
    private static let hopSize = 512
    private static let preRollSamples = 4800  // 300ms

    public init(
        services: MaskServices,
        transcriber: MossTranscriber,
        speakerEngine: (any SpeakerEmbeddingEngine)?
    ) {
        self.services = services
        self.transcriber = transcriber
        self.speakerEngine = speakerEngine
    }

    public var isActive: Bool { sessionId != nil }

    // MARK: - 控制

    public func start(
        collectionId: String?, source: LiveAudioSource = .microphone
    ) async throws -> String {
        guard sessionId == nil else {
            throw MaskError.liveSession(String(localized: "已有進行中的 session"))
        }
        setState(.preparingModels)
        self.collectionId = collectionId
        // 依場景（nil＝預設場景）組 hotword prompt，即時逐 turn 轉錄都帶上。
        hotwordPrompt = try? await HotwordPromptBuilder(database: services.database)
            .prompt(forCollection: collectionId)

        let rawChain = try? await services.settings.get(
            SettingsRepository.Key.postprocessDefaultChain)
        sessionChain = PostProcessRegistry.parseChain(rawChain ?? nil)
        streamingSteps = PostProcessRegistry.streamingSteps(for: sessionChain)

        do {
            if vad == nil {
                vad = try await SileroVAD.fromPretrained(Self.vadRepo)
            }
            vadState = try vad?.initialState()
            if smartTurn == nil {
                smartTurn = try await SmartTurnModel.fromPretrained(Self.smartTurnRepo)
            }
            try await transcriber.preload()

            allSamples = []
            pending = []
            preRoll = []
            turnBuffer = []
            finishedTurns = []
            detector = TurnDetector()
            turnCounter = 0

            let stream: AsyncStream<[Float]>
            switch source {
            case .microphone:
                let capture = MicCapture()
                stream = try capture.start()
                mic = capture
            case .system, .both:
                let capture = SystemAudioCapture()
                stream = try capture.start(includeMicrophone: source == .both)
                systemCapture = capture
            }

            let id = UUID().uuidString
            sessionId = id
            setState(.listening)

            pumpTask = Task { [weak self] in
                for await chunk in stream {
                    await self?.ingest(chunk)
                }
            }
            return id
        } catch {
            teardownCapture()
            sessionId = nil
            setState(.idle)
            throw error
        }
    }

    public func stop() async throws -> String {
        guard sessionId != nil else {
            throw MaskError.liveSession(String(localized: "沒有進行中的 session"))
        }
        teardownCapture()
        setState(.finalizing)

        // 收掉未完成的 turn
        if !turnBuffer.isEmpty {
            await finalizeTurn()
        }

        do {
            let recordingId = try await save()
            broadcast(.saved(recordingId: recordingId))
            setState(.done)
            cleanupSession()
            return recordingId
        } catch {
            broadcast(.failed(String(localized: "存檔失敗：\(error.localizedDescription)")))
            setState(.idle)
            cleanupSession()
            throw error
        }
    }

    public func cancel() async {
        teardownCapture()
        cleanupSession()
        setState(.idle)
    }

    public func subscribe() -> AsyncStream<LiveEvent>? {
        guard sessionId != nil else { return nil }
        let id = UUID()
        let (stream, continuation) = AsyncStream.makeStream(
            of: LiveEvent.self, bufferingPolicy: .bufferingNewest(256))
        subscribers[id] = continuation
        continuation.yield(.stateChanged(state))
        continuation.onTermination = { [weak self] _ in
            Task { await self?.unsubscribe(id) }
        }
        return stream
    }

    // MARK: - 音訊處理

    private func ingest(_ chunk: [Float]) async {
        allSamples.append(contentsOf: chunk)
        pending.append(contentsOf: chunk)
        while pending.count >= Self.hopSize {
            let hop = Array(pending.prefix(Self.hopSize))
            pending.removeFirst(Self.hopSize)
            await processHop(hop)
        }
    }

    private func processHop(_ hop: [Float]) async {
        guard let vad, sessionId != nil else { return }

        let probability: Float
        do {
            let (probArray, newState) = try vad.feed(chunk: MLXArray(hop), state: vadState)
            vadState = newState
            probability = probArray.asArray(Float.self).first ?? 0
        } catch {
            broadcast(.failed(String(localized: "VAD 失敗：\(error.localizedDescription)")))
            return
        }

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
            speechProbability: probability, hopMs: Double(Self.hopSize) / 16.0)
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
                    turnId: turnCounter, atSeconds: Double(turnStartSample) / 16000.0))

        case .requestEndpointCheck:
            // SmartTurn 8M 參數、推論數毫秒——直接在 actor 內做
            var complete = true
            if let smartTurn {
                let window = Array(turnBuffer.suffix(8 * 16000))
                if let output = try? smartTurn.predictEndpoint(
                    MLXArray(window), sampleRate: 16000, threshold: nil)
                {
                    complete = output.prediction == 1
                }
            }
            if case .closeTurn = detector.endpointResult(isComplete: complete) {
                await finalizeTurn()
            }

        case .closeTurn:
            await finalizeTurn()
        }
    }

    private func finalizeTurn() async {
        let samples = turnBuffer
        turnBuffer = []
        guard samples.count >= 4000 else {  // <0.25s 的 turn 丟棄
            setState(.listening)
            return
        }
        let startSeconds = Double(turnStartSample) / 16000.0
        let turnId = turnCounter
        setState(.transcribingTurn)

        do {
            let segments = try await transcriber.transcribeSamples(
                samples, offsetSeconds: startSeconds, prompt: hotwordPrompt)

            // 顯示層即時套用快速後處理（原文保留給存檔）
            var display = segments
            if !streamingSteps.isEmpty {
                for index in display.indices {
                    display[index].text = await PostProcessRegistry.apply(
                        streamingSteps, to: display[index].text)
                }
            }

            // 即時人物提示（最終身分由存檔後的正式 identify 決定）
            var personId: String?
            var personName: String?
            var confidence: Double?
            if let speakerEngine, !segments.isEmpty {
                let clip = Array(samples.prefix(10 * 16000))
                if let vector = try? await speakerEngine.embedding(for: clip) {
                    let candidates =
                        (try? await services.identity.matchCandidates(
                            collectionId: collectionId)) ?? []
                    if case .auto(let matchedId, let score) = PersonMatcher.match(
                        centroid: vector, candidates: candidates, thresholds: .live)
                    {
                        personId = matchedId
                        personName = try? await services.persons.fetch(id: matchedId)?.name
                        confidence = score
                    }
                }
            }

            finishedTurns.append(FinishedTurn(turnId: turnId, segments: segments))
            broadcast(
                .turnFinal(
                    turnId: turnId, segments: display,
                    personId: personId, personName: personName, confidence: confidence))
        } catch {
            broadcast(.failed(String(localized: "turn 轉錄失敗：\(error.localizedDescription)")))
        }
        if sessionId != nil {
            setState(.listening)
        }
    }

    // MARK: - 存檔

    private func save() async throws -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd HH:mm"
        var recording = RecordingRecord(
            title: String(localized: "即時錄音 \(formatter.string(from: Date()))"),
            sourceType: .live,
            durationSeconds: Double(allSamples.count) / 16000.0,
            collectionId: collectionId
        )

        let wavURL = services.dataDirectory
            .appendingPathComponent("audio/\(recording.id).wav")
        let peaksURL = services.dataDirectory
            .appendingPathComponent("peaks/\(recording.id).peaks")
        let samples = allSamples
        try await Task.detached(priority: .userInitiated) {
            try AudioFileWriter.writeWav16kMono(samples, to: wavURL)
            try AudioFileWriter.writePeaks(samples, to: peaksURL)
        }.value
        recording.storedAudioPath = wavURL.path
        recording.peaksPath = peaksURL.path
        try await services.recordings.insert(recording)

        // turns → segments（chunkIndex = turnId：MOSS 標籤只在 turn 內一致；
        // 儲存後由完整錄音的 offline diarization 建立 recording-level speaker timeline）
        let transcript = TranscriptRecord(
            recordingId: recording.id, engine: "moss", chunking: .turn)
        var segmentRecords: [SegmentRecord] = []
        var index = 0
        for turn in finishedTurns.sorted(by: { $0.turnId < $1.turnId }) {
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
                        localSpeakerLabel: segment.speakerLabel
                    ))
                index += 1
            }
        }
        try await services.transcripts.insertTranscript(transcript, segments: segmentRecords)

        // 正式 pipeline：跨 turn 語者 clustering＋人物比對、完整後處理（含慢速步驟）
        if !segmentRecords.isEmpty {
            _ = try? await services.orchestrator.enqueueIdentify(recordingId: recording.id)
            if !sessionChain.isEmpty {
                _ = try? await services.orchestrator.enqueuePostprocess(
                    recordingId: recording.id, chain: sessionChain)
            }
        }
        return recording.id
    }

    // MARK: - 內部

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

    private func teardownCapture() {
        mic?.stop()
        mic = nil
        systemCapture?.stop()
        systemCapture = nil
        pumpTask?.cancel()
        pumpTask = nil
    }

    private func cleanupSession() {
        for continuation in subscribers.values {
            continuation.finish()
        }
        subscribers.removeAll()
        sessionId = nil
        collectionId = nil
        hotwordPrompt = nil
        allSamples = []
        pending = []
        preRoll = []
        turnBuffer = []
        finishedTurns = []
        Memory.clearCache()
    }
}
