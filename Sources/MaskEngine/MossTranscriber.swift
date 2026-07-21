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
        _ samples: [Float], offsetSeconds: Double
    ) async throws -> [MossSegment] {
        let model = try await loadedModel()
        let seconds = Double(samples.count) / 16000.0
        let parameters = STTGenerateParameters(
            maxTokens: min(max(Int(seconds / 60.0 * 500.0) + 512, 1024), 8192),
            temperature: 0,
            topP: 1.0,
            chunkDuration: Float(seconds + 1),
            minChunkDuration: 0.0,
            repetitionPenalty: 1.0,
            repetitionContextSize: 100
        )
        let audio = MLXArray(samples)
        var segments: [MossSegment] = []
        for try await generation in model.generateStream(
            audio: audio, generationParameters: parameters)
        {
            if case .result(let output) = generation {
                segments = MossSegmentParser.parse(output.segments ?? [])
            }
        }
        Memory.clearCache()
        return segments.map { segment in
            var shifted = segment
            shifted.start += offsetSeconds
            shifted.end += offsetSeconds
            return shifted
        }
    }

    // MARK: - 轉錄主流程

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

            let parameters = STTGenerateParameters(
                maxTokens: options.resolvedMaxTokens(durationSeconds: durationSeconds),
                temperature: options.temperature,
                topP: 1.0,
                chunkDuration: Float(options.resolvedChunkDuration(durationSeconds: durationSeconds)),
                minChunkDuration: 0.0,
                repetitionPenalty: 1.0,
                repetitionContextSize: 100
            )

            var accumulated = ""
            var lastParsedLength = 0
            var emittedSegments = 0
            var lastFraction = 0.0
            var finalResult: TranscriptionResult?

            for try await generation in model.generateStream(
                audio: audio, generationParameters: parameters)
            {
                switch generation {
                case .token(let token):
                    accumulated += token
                    // 每累積 64 字元重新掃一次完整 segments（避免逐 token 全文 regex）
                    guard accumulated.count - lastParsedLength >= 64 else { continue }
                    lastParsedLength = accumulated.count
                    let parsed = MossSegmentParser.parse(streamText: accumulated)
                    if parsed.count > emittedSegments {
                        let fresh = Array(parsed[emittedSegments...])
                        emittedSegments = parsed.count
                        continuation.yield(.partial(segments: fresh))
                        if durationSeconds > 0, let lastEnd = fresh.last?.end {
                            lastFraction = min(max(lastEnd / durationSeconds, lastFraction), 0.999)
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
                    let segments = MossSegmentParser.parse(output.segments ?? [])
                    finalResult = TranscriptionResult(
                        segments: segments,
                        fullText: output.text,
                        language: output.language,
                        stats: EngineStats(
                            totalTokens: output.totalTokens,
                            tokensPerSecond: output.generationTps,
                            totalTime: output.totalTime,
                            peakMemoryGB: output.peakMemoryUsage
                        )
                    )
                }
            }

            // 每個 job 結束就清 GPU buffer cache，控制常駐記憶體
            Memory.clearCache()

            guard let finalResult else { throw MaskError.engineReturnedNoResult }
            continuation.yield(.finished(finalResult))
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
