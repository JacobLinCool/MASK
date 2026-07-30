import Foundation
import HuggingFace
import MLX
import MLXAudioCore
import MLXAudioSTT
import MilkTranscribeCore

/// MOSS-Transcribe-Diarize 單塊推論封裝。
///
/// 模型生命週期由本 actor 管理（lazy 載入；`unload()` 釋放參照＋清 GPU cache），
/// 而**互斥也在這一層**：只有真正持有 MLX model 的 actor 取得 `LocalInferenceLane`
/// 的 lease，上層一律不得再取得。這樣新增呼叫端不會再漏掉互斥
/// （`MossSpeakerPathInference` 的三個呼叫點因此一行都不必改）。
public actor MossTranscriber {
    public static let defaultRepo = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    public static let defaultRevision = "e6d68cdfcddbdad1a7e8454f0cb859cad76e2502"

    public nonisolated let modelRepo: String
    public nonisolated let modelRevision: String
    public nonisolated let modelId: String
    private let idleUnloadMinutes: Int
    private let lane: LocalInferenceLane
    private var model: MossTranscribeDiarizeModel?
    private var lastUse = ContinuousClock.now
    private var idleWatcher: Task<Void, Never>?
    /// 排隊中＋執行中的工作數。**在取得 lease 之前**遞增：排隊期間模型不得被卸載，
    /// 否則排到了還要重載 1.8GB。
    private var inFlight = 0
    /// `unload()` 在推論中／錄音中被呼叫時記下來，等真的閒下來再卸載。
    private var unloadRequested = false
    /// 1.8GB 下載不持鎖，且併發呼叫共用同一個 Task，不重複下載。
    private var snapshotTask: Task<URL, Error>?

    /// - Parameters:
    ///   - idleUnloadMinutes: 閒置多少分鐘後自動卸載模型（0＝不卸載）。
    ///   - inferenceLane: 預設是全程序共享的 `.shared`（fail-safe）。
    public init(
        modelRepo: String = MossTranscriber.defaultRepo,
        modelRevision: String = MossTranscriber.defaultRevision,
        idleUnloadMinutes: Int = 30,
        inferenceLane: LocalInferenceLane = .shared
    ) {
        self.modelRepo = modelRepo
        self.modelRevision = modelRevision
        self.modelId = "\(modelRepo)@\(modelRevision)"
        self.idleUnloadMinutes = idleUnloadMinutes
        self.lane = inferenceLane
    }

    /// 預先載入模型（首次會觸發 HuggingFace 下載，約 1.8GB）。
    ///
    /// materialize 以 `.interactive` 取得 lease：`LocalLiveRuntime.prepare()` 會在
    /// `beginInteractiveSession()` 之後呼叫它，保留開啟期間 `.batch` 不得入場，
    /// 用 `.batch` 會直接卡到錄音結束。工作單位本身只是載入權重，很短。
    public func preload() async throws {
        beginWork()
        defer { endWork() }
        let directory = try await ensureSnapshot()
        try await lane.withLease("moss.preload", priority: .interactive) { [self] in
            try await materializeModel(at: directory)
        }
    }

    /// 卸載模型。
    ///
    /// `inFlight > 0` 或有進行中的錄音 session 時**只記下請求**，絕不碰 `model`
    /// 或 `Memory.clearCache()`：live runtime 與檔案轉錄 backend 共用同一個
    /// `MossTranscriber` 實例，`PreferredTranscriptionBackend.setPreferred(remote)`
    /// 會呼叫 `release()` → `unload()`。沒有這條規則，錄音中切到遠端會讓每一輪
    /// turn 都重載 1.8GB（症狀是「錄音變得超級卡」，很難聯想到這裡）。
    public func unload() async {
        guard inFlight == 0 else {
            unloadRequested = true
            return
        }
        guard !(await lane.snapshot().interactiveSessionActive) else {
            unloadRequested = true
            return
        }
        unloadNow()
    }

    public var isLoaded: Bool { model != nil }

    /// 排隊中＋執行中的工作數。`@testable` 用。
    var inFlightCount: Int { inFlight }

    /// 即時模式：直接轉錄一段 in-memory 樣本（單一 turn，數秒～兩分鐘）。
    /// 回傳的 segments 時間已加上 offsetSeconds（session 絕對時間）。
    public func transcribeSamples(
        _ samples: [Float], offsetSeconds: Double, prompt: String? = nil
    ) async throws -> [MossSegment] {
        let seconds = Double(samples.count) / 16000.0
        // 不可自己再包一層 lease——這裡就是呼叫 transcribeSingleContextSamples，
        // 包兩層會被重入偵測擋下。優先權往下傳才是正確作法。
        let result = try await transcribeSingleContextSamples(
            samples,
            offsetSeconds: offsetSeconds,
            options: TranscriptionOptions(
                maxTokens: min(
                    max(Int(seconds / 60.0 * 500.0) + 512, 1024),
                    8192),
                prompt: prompt),
            priority: .interactive)
        return result.segments
    }

    /// Runs one complete in-memory context without invoking the upstream chunk combiner.
    ///
    /// Long-form speaker-path windows and identity montages use this boundary so every
    /// returned `Sxx` label is scoped to exactly one explicit context.
    public func transcribeSingleContextSamples(
        _ samples: [Float],
        offsetSeconds: Double = 0,
        options: TranscriptionOptions = .init(),
        priority: LocalInferencePriority = .batch
    ) async throws -> TranscriptionResult {
        guard !samples.isEmpty else {
            throw MilkTranscribeError.audioDecodeFailed("MOSS single context 不可為空")
        }
        beginWork()
        defer { endWork() }
        let directory = try await ensureSnapshot()
        let label = priority == .interactive ? "moss.live-turn" : "moss.single-context"
        return try await lane.withLease(label, priority: priority) { [self] in
            try await runSingleContextUnderLease(
                samples,
                offsetSeconds: offsetSeconds,
                options: options,
                directory: directory)
        }
    }

    /// One planner-owned chunk. Emitted timestamps are chunk-local; the orchestrator
    /// is the only layer allowed to add the recording-global offset and chunk index.
    public nonisolated func transcribeChunkSamples(
        _ samples: [Float],
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                await self.runChunkSamples(
                    samples, options: options, continuation: continuation)
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    // MARK: - 生命週期

    private func beginWork() {
        inFlight += 1
        // 有新工作進來就代表模型還要用，撤銷先前延後的卸載請求。
        unloadRequested = false
        lastUse = ContinuousClock.now
    }

    private func endWork() {
        inFlight -= 1
        lastUse = ContinuousClock.now
    }

    /// `generateStream` 的每一個 event 都刷新，否則計時起點會停在「這次推論開始」，
    /// 單塊超過 `idleUnloadMinutes` 時 watcher 會在推論進行中把模型設 nil。
    private func noteActivity() {
        lastUse = ContinuousClock.now
    }

    /// 下載在鎖外。併發呼叫共用同一個 Task，不重複下載 1.8GB。
    ///
    /// 這個 Task 刻意不隨單一消費端的取消而中止：下載是共用資源，
    /// 因為一個 live turn 被取消就把整份下載丟掉會讓下一次從頭開始。
    private func ensureSnapshot() async throws -> URL {
        if let snapshotTask {
            return try await snapshotTask.value
        }
        let repo = modelRepo
        let revision = modelRevision
        let task = Task<URL, Error> {
            guard let repoId = Repo.ID(rawValue: repo) else {
                throw MilkTranscribeError.invalidInput("無效的模型 repository：\(repo)")
            }
            let modelDirectory = ModelCatalog.modelDirectory(
                repo: repo,
                revision: revision)
            try FileManager.default.createDirectory(
                at: modelDirectory,
                withIntermediateDirectories: true)
            _ = try await HubClient.default.downloadSnapshot(
                of: repoId,
                kind: .model,
                to: modelDirectory,
                revision: revision,
                matching: ["*.safetensors", "*.json", "*.txt", "*.wav"])
            return modelDirectory
        }
        snapshotTask = task
        do {
            return try await task.value
        } catch {
            if snapshotTask == task { snapshotTask = nil }
            throw error
        }
    }

    /// `withLease` 的 `work` 是 nonisolated 閉包，非 Sendable 的 model 不得跨出 actor，
    /// 所以 preload 只要「確保已 materialize」這個副作用。
    private func materializeModel(at directory: URL) async throws {
        _ = try await materializedModel(at: directory)
    }

    /// 持鎖內呼叫：`fromModelDirectory` 會配置 GPU 記憶體。
    private func materializedModel(
        at directory: URL
    ) async throws -> MossTranscribeDiarizeModel {
        if let model {
            lastUse = ContinuousClock.now
            return model
        }
        let loaded = try await MossTranscribeDiarizeModel.fromModelDirectory(directory)
        model = loaded
        lastUse = ContinuousClock.now
        startIdleWatcherIfNeeded()
        return loaded
    }

    private func unloadNow() {
        model = nil
        unloadRequested = false
        idleWatcher?.cancel()
        idleWatcher = nil
        Memory.clearCache()
    }

    private func startIdleWatcherIfNeeded() {
        guard idleUnloadMinutes > 0, idleWatcher == nil else { return }
        // 刻意用 detached：watcher 在持有 lease 的推論中被建立，`Task {}` 會把
        // `currentLeaseLabel` 這個 task-local 一起繼承到一個長壽的背景迴圈裡。
        // 它現在不取得 lease，但繼承一個永不失效的「我持有 lease」標記是個陷阱。
        idleWatcher = Task.detached { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(60))
                if await self?.unloadIfIdle() != false { break }
            }
        }
    }

    /// 回傳 true 表示已卸載（或不需要再看）。
    private func unloadIfIdle() async -> Bool {
        guard model != nil else { return true }
        guard inFlight == 0 else { return false }
        guard !(await lane.snapshot().interactiveSessionActive) else { return false }
        if unloadRequested {
            unloadNow()
            return true
        }
        if ContinuousClock.now - lastUse > .seconds(Int64(idleUnloadMinutes) * 60) {
            unloadNow()
            return true
        }
        return false
    }

    // MARK: - 持鎖內的推論

    private func runSingleContextUnderLease(
        _ samples: [Float],
        offsetSeconds: Double,
        options: TranscriptionOptions,
        directory: URL
    ) async throws -> TranscriptionResult {
        let model = try await materializedModel(at: directory)
        let seconds = Double(samples.count) / 16000.0
        let parameters = STTGenerateParameters(
            maxTokens: options.resolvedMaxTokens(durationSeconds: seconds),
            temperature: options.temperature,
            topP: 1.0,
            chunkDuration: Float(seconds + 1),
            minChunkDuration: 0.0,
            repetitionPenalty: 1.0,
            repetitionContextSize: 100,
            prompt: options.prompt
        )
        let audio = MLXArray(samples)
        var segments: [MossSegment] = []
        var fullText = ""
        var language: String?
        var stats: EngineStats?
        for try await generation in model.generateStream(
            audio: audio, generationParameters: parameters)
        {
            noteActivity()
            if case .result(let output) = generation {
                segments = MossSegmentParser.parse(output.segments ?? [])
                fullText = output.text.trimmingCharacters(
                    in: .whitespacesAndNewlines)
                language = output.language
                stats = EngineStats(
                    totalTokens: output.totalTokens,
                    tokensPerSecond: output.totalTime > 0
                        ? Double(output.totalTokens) / output.totalTime : nil,
                    totalTime: output.totalTime,
                    peakMemoryGB: output.peakMemoryUsage)
            }
        }
        Memory.clearCache()
        let shiftedSegments = segments.map { segment in
            var shifted = segment
            shifted.start += offsetSeconds
            shifted.end += offsetSeconds
            return shifted
        }
        guard !shiftedSegments.isEmpty else {
            throw MilkTranscribeError.engineReturnedNoResult
        }
        return TranscriptionResult(
            segments: shiftedSegments,
            fullText: fullText,
            language: language,
            stats: stats,
            modelId: modelId)
    }

    private func runChunkSamples(
        _ samples: [Float],
        options: TranscriptionOptions,
        continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    ) async {
        do {
            guard !samples.isEmpty else {
                throw MilkTranscribeError.audioDecodeFailed("MOSS chunk 不可為空")
            }
            beginWork()
            defer { endWork() }
            // 等待期間工作會停著不動；把原因寫進 detail，
            // `ChunkTranscriptionPipeline` 會把它透傳成 job 進度文字。
            continuation.yield(
                .progress(fraction: 0, detail: String(localized: "等待本機 GPU")))
            let directory = try await ensureSnapshot()
            try await lane.withLease("moss.chunk", priority: .batch) { [self] in
                try await streamChunkUnderLease(
                    samples,
                    options: options,
                    directory: directory,
                    continuation: continuation)
            }
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
    }

    private func streamChunkUnderLease(
        _ samples: [Float],
        options: TranscriptionOptions,
        directory: URL,
        continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    ) async throws {
        do {
            continuation.yield(
                .progress(fraction: 0, detail: String(localized: "載入模型中")))
            let model = try await materializedModel(at: directory)
            let seconds = Double(samples.count) / 16_000
            let parameters = STTGenerateParameters(
                maxTokens: options.resolvedMaxTokens(durationSeconds: seconds),
                temperature: options.temperature,
                topP: 1,
                chunkDuration: Float(seconds + 1),
                minChunkDuration: 0,
                repetitionPenalty: 1,
                repetitionContextSize: 100,
                prompt: options.prompt)

            var accumulated = ""
            var lastParsedLength = 0
            var emittedSegments = 0
            var sawResult = false
            var lastFraction = 0.0
            for try await generation in model.generateStream(
                audio: MLXArray(samples),
                generationParameters: parameters)
            {
                try Task.checkCancellation()
                noteActivity()
                switch generation {
                case .token(let token):
                    accumulated += token
                    guard accumulated.count - lastParsedLength >= 64 else { continue }
                    lastParsedLength = accumulated.count
                    let parsed = MossSegmentParser.parse(streamText: accumulated)
                    if parsed.count > emittedSegments {
                        let fresh = Array(parsed[emittedSegments...])
                        emittedSegments = parsed.count
                        continuation.yield(.partial(segments: fresh))
                        if let lastEnd = fresh.last?.end, seconds > 0 {
                            lastFraction = min(max(lastEnd / seconds, lastFraction), 0.999)
                            continuation.yield(
                                .progress(
                                    fraction: lastFraction,
                                    detail: nil))
                        }
                    }
                case .info(let info):
                    continuation.yield(
                        .progress(
                            fraction: lastFraction,
                            detail: String(
                                format: String(localized: "%.1f tokens/s・峰值 %.1fGB"),
                                info.tokensPerSecond,
                                info.peakMemoryUsage)))
                case .result(let output):
                    guard !sawResult else { throw MilkTranscribeError.engineReturnedNoResult }
                    sawResult = true
                    let segments = MossSegmentParser.parse(output.segments ?? [])
                    continuation.yield(
                        .finished(
                            TranscriptionResult(
                                segments: segments,
                                fullText: output.text.trimmingCharacters(
                                    in: .whitespacesAndNewlines),
                                language: output.language,
                                stats: EngineStats(
                                    totalTokens: output.totalTokens,
                                    tokensPerSecond: output.totalTime > 0
                                        ? Double(output.totalTokens) / output.totalTime : nil,
                                    totalTime: output.totalTime,
                                    peakMemoryGB: output.peakMemoryUsage),
                                modelId: modelId)))
                }
            }
            guard sawResult else { throw MilkTranscribeError.engineReturnedNoResult }
            Memory.clearCache()
        } catch {
            Memory.clearCache()
            throw error
        }
    }
}
