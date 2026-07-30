import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MilkTranscribeCore
import MilkTranscribeData
import Tokenizers

/// 本地 MLX LLM 文字引擎（摘要與智慧格式化用）。
/// 預設模型：Ternary-Bonsai-27B（Qwen3.6-27B 混合注意力基底、2-bit ternary、
/// ~8.5GB、支援 thinking、Apache 2.0）。實測輾壓 8B 版：會議紀錄能抓出逐人
/// 分工、每人觀點不會重複崩潰；代價是每次生成 2–3.5 分鐘。
/// 快速替代：`--summary-model prism-ml/Ternary-Bonsai-8B-mlx-2bit`（10 倍快、品質差）。
/// 首次使用自動下載；跑 GPU，與轉錄共用同一條 `LocalInferenceLane`。
/// （不要以為 job queue 已經序列化——即時錄音根本不進 `JobScheduler`。）
public actor MLXLMSummaryEngine: SummaryEngine, ComputeBackend {
    public static let defaultRepo = "prism-ml/Ternary-Bonsai-27B-mlx-2bit"
    public static let defaultRevision = "70f75f3ad081ab840a42f3304c02c27e7f89bfb7"
    public static let expectedMB: Double = 8123

    public nonisolated let engineName: String
    public nonisolated var isAvailable: Bool { true }
    public nonisolated let location = ComputeLocation.local
    public nonisolated let modelId: String
    /// Bonsai context 65,536 tokens：24,000 字元（約 3 萬 tokens）仍留大量輸出空間。
    /// 50 分鐘會議的逐字稿含時間/語者前綴約 1.7 萬字元 → 整篇單次直出、跳過 map。
    public nonisolated var preferredInputCharacterLimit: Int { 24_000 }

    private let modelRepo: String
    private let modelRevision: String
    private let lane: LocalInferenceLane
    private var container: ModelContainer?

    public init(
        modelRepo: String = MLXLMSummaryEngine.defaultRepo,
        modelRevision: String = MLXLMSummaryEngine.defaultRevision,
        inferenceLane: LocalInferenceLane = .shared
    ) throws {
        let modelId = "\(modelRepo)@\(modelRevision)"
        try ModelIdentifier.requireCurrent(modelId)
        self.modelRepo = modelRepo
        self.modelRevision = modelRevision
        self.lane = inferenceLane
        self.modelId = modelId
        self.engineName = "mlx:\(modelId)"
    }

    /// 批次用（map 濃縮、逐段格式化）：關閉 thinking 求快。
    public func generate(instructions: String, input: String) async throws -> String {
        try await lane.withLease("summary.generate", priority: .batch) { [self] in
            try await generateUnderLease(instructions: instructions, input: input)
        }
    }

    private func generateUnderLease(
        instructions: String, input: String
    ) async throws -> String {
        let container = try await loadedContainer()
        let session = ChatSession(
            container,
            instructions: instructions + "\n/no_think",
            generateParameters: GenerateParameters(
                maxTokens: 2048, temperature: 0.7, topP: 0.8)
        )
        let output = try await session.respond(to: input)
        return Summarizer.stripThinking(output)
    }

    /// 串流生成。thinking＝true 開啟 Qwen3 思考模式
    /// （官方建議取樣：think 0.6/0.95、no-think 0.7/0.8；think 輸出上限放大到 4096）。
    public nonisolated func generateStream(
        instructions: String, input: String, thinking: Bool
    ) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    // lease 必須涵蓋整個串流消費過程：只包 makeStream 的話，
                    // lease 在第一個 token 之前就釋放了，2–3.5 分鐘的 27B 生成
                    // 完全不受保護。
                    try await self.lane.withLease(
                        "summary.stream", priority: .batch
                    ) {
                        try await self.streamUnderLease(
                            instructions: instructions,
                            input: input,
                            thinking: thinking,
                            continuation: continuation)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func streamUnderLease(
        instructions: String,
        input: String,
        thinking: Bool,
        continuation: AsyncThrowingStream<String, Error>.Continuation
    ) async throws {
        let stream = try await makeStream(
            instructions: instructions, input: input, thinking: thinking)
        for try await chunk in stream {
            try Task.checkCancellation()
            continuation.yield(chunk)
        }
    }

    private func makeStream(
        instructions: String, input: String, thinking: Bool
    ) async throws -> AsyncThrowingStream<String, Error> {
        let container = try await loadedContainer()
        let session = ChatSession(
            container,
            // Qwen3 軟開關：/think 強制思考、/no_think 直接作答
            instructions: instructions + (thinking ? "\n/think" : "\n/no_think"),
            // thinking 的輸出上限要吃下「冗長思考＋完整答案」
            // （實測 27B 思考一次可達 ~4k tokens）
            generateParameters: GenerateParameters(
                maxTokens: thinking ? 12288 : 2048,
                temperature: thinking ? 0.6 : 0.7,
                topP: thinking ? 0.95 : 0.8)
        )
        return session.streamResponse(to: input)
    }

    public func releaseResources() {
        container = nil
        Memory.clearCache()
    }

    /// 預先下載並載入模型（設定頁的「下載並載入模型」）。
    ///
    /// 切成兩段的理由與 `MossTranscriber.preload()` 相同：
    /// - **下載不進 lease**：8.5GB 可能跑上數十分鐘，卻完全不碰 GPU。包進 lease 會讓
    ///   即時錄音的 `moss.preload`（同為 `.interactive`）排在後面無限期等待。
    /// - **materialize 一定要在 lease 內**：`loadedContainer()` 會把 8.5GB 配置到 GPU，
    ///   那正是 lane 存在的理由（不得與 MOSS 的 chunk 推論同時發生）。
    ///   用 `.batch` 會在錄音期間永遠拿不到（保留開啟時 batch 不得入場），故取 `.interactive`。
    public func preload() async throws {
        guard container == nil else { return }
        try await ensureSnapshot()
        try await lane.withLease("summary.preload", priority: .interactive) { [self] in
            _ = try await loadedContainer()
        }
    }

    public var isLoaded: Bool { container != nil }

    public func state() -> BackendState {
        let directory = ModelCatalog.huggingFaceSnapshotDirectory(
            repo: modelRepo,
            revision: modelRevision)
        let downloaded =
            container != nil
            || ModelCatalog.isHuggingFaceSnapshotComplete(directory)
        return BackendState(
            location: .local,
            isAvailable: true,
            modelId: modelId,
            needsDownload: !downloaded,
            downloadFraction: modelRepo == Self.defaultRepo
                ? min(1, ModelCatalog.directorySizeMB(directory) / Self.expectedMB)
                : nil)
    }

    public func prepare() async throws {
        try await preload()
    }

    public func release() {
        releaseResources()
    }

    /// 只把 HuggingFace 快照抓齊，不碰 GPU。已完整就直接命中快取。
    /// 走 `MLXLMCommon.resolve` 而不是自己拼下載規則，載入端才不會因為少抓一個檔而失敗。
    private func ensureSnapshot() async throws {
        _ = try await MLXLMCommon.resolve(
            configuration: ModelConfiguration(
                id: modelRepo,
                revision: modelRevision),
            from: #hubDownloader(),
            useLatest: false,
            progressHandler: { _ in })
    }

    /// - Important: 持 lease 內呼叫——這裡會把權重配置到 GPU。
    private func loadedContainer() async throws -> ModelContainer {
        if let container { return container }
        let loaded = try await #huggingFaceLoadModelContainer(
            configuration: ModelConfiguration(
                id: modelRepo,
                revision: modelRevision))
        container = loaded
        return loaded
    }
}
