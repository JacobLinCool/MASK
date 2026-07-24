import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MaskCore

/// MOSS-Transcribe-Diarize 引擎封裝：實作 MaskCore 的 TranscriptionEngine。
/// 模型生命週期由本 actor 管理（lazy 載入；`unload()` 釋放參照＋清 GPU cache）。
public actor MossTranscriber {
    public static let defaultRepo = "OpenMOSS-Team/MOSS-Transcribe-Diarize"

    private let modelRepo: String
    private let idleUnloadMinutes: Int
    private var model: MossTranscribeDiarizeModel?
    private var lastUse = ContinuousClock.now
    private var idleWatcher: Task<Void, Never>?

    /// - Parameter idleUnloadMinutes: 閒置多少分鐘後自動卸載模型（0＝不卸載）。
    public init(
        modelRepo: String = MossTranscriber.defaultRepo,
        idleUnloadMinutes: Int = 30
    ) {
        self.modelRepo = modelRepo
        self.idleUnloadMinutes = idleUnloadMinutes
    }

    /// 預先載入模型（首次會觸發 HuggingFace 下載，約 1.8GB）。
    public func preload() async throws {
        _ = try await loadedModel()
    }

    public func unload() {
        model = nil
        idleWatcher?.cancel()
        idleWatcher = nil
        Memory.clearCache()
    }

    public var isLoaded: Bool { model != nil }

    private func loadedModel() async throws -> MossTranscribeDiarizeModel {
        lastUse = ContinuousClock.now
        if let model { return model }
        let loaded = try await MossTranscribeDiarizeModel.fromPretrained(modelRepo)
        model = loaded
        startIdleWatcherIfNeeded()
        return loaded
    }

    private func startIdleWatcherIfNeeded() {
        guard idleUnloadMinutes > 0, idleWatcher == nil else { return }
        idleWatcher = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(60))
                if await self?.unloadIfIdle() != false { break }
            }
        }
    }

    /// 回傳 true 表示已卸載（或不需要再看）。
    private func unloadIfIdle() -> Bool {
        guard model != nil else { return true }
        if ContinuousClock.now - lastUse > .seconds(Int64(idleUnloadMinutes) * 60) {
            model = nil
            Memory.clearCache()
            idleWatcher = nil
            return true
        }
        return false
    }

    /// 即時模式：直接轉錄一段 in-memory 樣本（單一 turn，數秒～兩分鐘）。
    /// 回傳的 segments 時間已加上 offsetSeconds（session 絕對時間）。
    public func transcribeSamples(
        _ samples: [Float], offsetSeconds: Double, prompt: String? = nil
    ) async throws -> [MossSegment] {
        let seconds = Double(samples.count) / 16000.0
        let result = try await transcribeSingleContextSamples(
            samples,
            offsetSeconds: offsetSeconds,
            options: TranscriptionOptions(
                maxTokens: min(
                    max(Int(seconds / 60.0 * 500.0) + 512, 1024),
                    8192),
                prompt: prompt))
        return result.segments
    }

    /// Runs one complete in-memory context without invoking the upstream chunk combiner.
    ///
    /// Long-form speaker-path windows and identity montages use this boundary so every
    /// returned `Sxx` label is scoped to exactly one explicit context.
    public func transcribeSingleContextSamples(
        _ samples: [Float],
        offsetSeconds: Double = 0,
        options: TranscriptionOptions = .init()
    ) async throws -> TranscriptionResult {
        guard !samples.isEmpty else {
            throw MaskError.audioDecodeFailed("MOSS single context 不可為空")
        }
        let model = try await loadedModel()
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
            throw MaskError.engineReturnedNoResult
        }
        return TranscriptionResult(
            segments: shiftedSegments,
            fullText: fullText,
            language: language,
            stats: stats)
    }

    // MARK: - 轉錄主流程

    /// 長音訊由 MASK 自己切塊、逐塊生成。
    /// 不能把整段丟給上游的多塊路徑：`combineChunkOutputs` 會把各塊 segments 平接，
    /// 塊界資訊就丟了——chunkIndex 全部變 0，不同塊的 S0x（各塊獨立編號）會在
    /// identity pipeline 被靜默當成同一人。切點演算法用上游同一個
    /// `splitAudioIntoChunks`（切塊上限秒數內找最低能量點下刀），行為不變。
    private func run(
        audioURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions,
        continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    ) async {
        do {
            continuation.yield(.progress(fraction: 0, detail: String(localized: "載入模型中")))
            let model = try await loadedModel()

            let (_, audio) = try loadAudioArray(from: audioURL, sampleRate: 16000)
            let chunks = splitAudioIntoChunks(
                audio,
                sampleRate: 16000,
                chunkDuration: Float(
                    options.resolvedChunkDuration(durationSeconds: durationSeconds)),
                minChunkDuration: 0
            )

            var allSegments: [MossSegment] = []
            var textParts: [String] = []
            var language: String?
            var totalTokens = 0
            var totalTime = 0.0
            var peakMemoryGB = 0.0
            var lastFraction = 0.0

            for (chunkIndex, (chunkAudio, offsetFloat)) in chunks.enumerated() {
                let offset = Double(offsetFloat)
                let chunkSeconds = Double(chunkAudio.dim(0)) / 16000.0
                // chunkDuration 蓋過塊長 → 上游視為單塊，一次生成、塊內標籤一致
                let parameters = STTGenerateParameters(
                    maxTokens: options.maxTokens
                        ?? options.resolvedMaxTokens(durationSeconds: chunkSeconds),
                    temperature: options.temperature,
                    topP: 1.0,
                    chunkDuration: Float(chunkSeconds + 1),
                    minChunkDuration: 0.0,
                    repetitionPenalty: 1.0,
                    repetitionContextSize: 100,
                    prompt: options.prompt
                )

                func located(_ segment: MossSegment) -> MossSegment {
                    var shifted = segment
                    shifted.start += offset
                    shifted.end += offset
                    shifted.chunkIndex = chunkIndex
                    return shifted
                }

                var accumulated = ""
                var lastParsedLength = 0
                var emittedSegments = 0

                for try await generation in model.generateStream(
                    audio: chunkAudio, generationParameters: parameters)
                {
                    switch generation {
                    case .token(let token):
                        accumulated += token
                        // 每累積 64 字元重新掃一次完整 segments（避免逐 token 全文 regex）
                        guard accumulated.count - lastParsedLength >= 64 else { continue }
                        lastParsedLength = accumulated.count
                        let parsed = MossSegmentParser.parse(streamText: accumulated)
                        if parsed.count > emittedSegments {
                            let fresh = parsed[emittedSegments...].map(located)
                            emittedSegments = parsed.count
                            continuation.yield(.partial(segments: Array(fresh)))
                            if durationSeconds > 0, let lastEnd = fresh.last?.end {
                                lastFraction = min(
                                    max(lastEnd / durationSeconds, lastFraction), 0.999)
                                continuation.yield(
                                    .progress(fraction: lastFraction, detail: nil))
                            }
                        }
                    case .info(let info):
                        continuation.yield(
                            .progress(
                                fraction: lastFraction,
                                detail: String(
                                    format: String(localized: "%.1f tokens/s・峰值 %.1fGB"),
                                    info.tokensPerSecond, info.peakMemoryUsage)
                            ))
                    case .result(let output):
                        allSegments.append(
                            contentsOf: MossSegmentParser.parse(output.segments ?? []).map(located))
                        let trimmed = output.text.trimmingCharacters(
                            in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty { textParts.append(trimmed) }
                        if language == nil { language = output.language }
                        totalTokens += output.totalTokens
                        totalTime += output.totalTime
                        peakMemoryGB = max(peakMemoryGB, output.peakMemoryUsage)
                    }
                }
                // 每塊結束清一次 GPU buffer cache，控制常駐記憶體
                Memory.clearCache()
            }

            guard !allSegments.isEmpty else { throw MaskError.engineReturnedNoResult }
            let result = TranscriptionResult(
                segments: allSegments,
                fullText: textParts.joined(separator: "\n"),
                language: language,
                stats: EngineStats(
                    totalTokens: totalTokens,
                    tokensPerSecond: totalTime > 0 ? Double(totalTokens) / totalTime : nil,
                    totalTime: totalTime,
                    peakMemoryGB: peakMemoryGB
                )
            )
            continuation.yield(.finished(result))
            continuation.finish()
        } catch {
            Memory.clearCache()
            continuation.finish(throwing: error)
        }
    }

}

extension MossTranscriber: TranscriptionEngine {
    public nonisolated func transcribe(
        audioURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                await self.run(
                    audioURL: audioURL,
                    durationSeconds: durationSeconds,
                    options: options,
                    continuation: continuation
                )
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
