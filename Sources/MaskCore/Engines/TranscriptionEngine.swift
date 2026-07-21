import Foundation

public struct TranscriptionOptions: Sendable {
    /// nil＝按音長自動預算（約 500 tokens/分鐘＋餘裕）。
    public var maxTokens: Int?
    /// nil＝自動：≤45 分鐘單塊，否則 1800 秒切塊。
    public var chunkDuration: Double?
    public var temperature: Float
    public var prompt: String?

    public init(
        maxTokens: Int? = nil,
        chunkDuration: Double? = nil,
        temperature: Float = 0,
        prompt: String? = nil
    ) {
        self.maxTokens = maxTokens
        self.chunkDuration = chunkDuration
        self.temperature = temperature
        self.prompt = prompt
    }

    /// 依音長計算實際 maxTokens：實測 MOSS 約 400 tokens/分鐘，取 500 加餘裕。
    public func resolvedMaxTokens(durationSeconds: Double) -> Int {
        if let maxTokens { return maxTokens }
        let budget = Int(durationSeconds / 60.0 * 500.0) + 2048
        return min(max(budget, 4096), 65536)
    }

    /// 依音長決定 chunkDuration：≤45 分鐘單塊（語者標籤才全域一致）。
    public func resolvedChunkDuration(durationSeconds: Double) -> Double {
        if let chunkDuration { return chunkDuration }
        return durationSeconds <= 2700 ? durationSeconds + 1 : 1800
    }
}

public struct EngineStats: Sendable, Codable, Equatable {
    public var totalTokens: Int?
    public var tokensPerSecond: Double?
    public var totalTime: Double?
    public var peakMemoryGB: Double?

    public init(
        totalTokens: Int? = nil,
        tokensPerSecond: Double? = nil,
        totalTime: Double? = nil,
        peakMemoryGB: Double? = nil
    ) {
        self.totalTokens = totalTokens
        self.tokensPerSecond = tokensPerSecond
        self.totalTime = totalTime
        self.peakMemoryGB = peakMemoryGB
    }
}

public struct TranscriptionResult: Sendable {
    public var segments: [MossSegment]
    public var fullText: String
    public var language: String?
    public var stats: EngineStats?

    public init(
        segments: [MossSegment],
        fullText: String,
        language: String? = nil,
        stats: EngineStats? = nil
    ) {
        self.segments = segments
        self.fullText = fullText
        self.language = language
        self.stats = stats
    }
}

public enum EngineEvent: Sendable {
    /// fraction ∈ 0...1（引擎自身的進度，orchestrator 再映射到整體 job 進度）
    case progress(fraction: Double, detail: String?)
    /// 增量解析出的新 segments（轉錄途中 UI 逐段長出文字用）
    case partial(segments: [MossSegment])
    case finished(TranscriptionResult)
}

/// 轉錄引擎抽象。MaskEngine 的 MossTranscriber 實作之；測試用 mock。
public protocol TranscriptionEngine: Sendable {
    /// - Parameter audioURL: 必須是 AudioPreparer 產出的 16kHz mono wav。
    func transcribe(
        audioURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error>
}
