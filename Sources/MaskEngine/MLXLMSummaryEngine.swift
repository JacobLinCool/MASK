import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MaskCore
import Tokenizers

/// 本地 MLX LLM 文字引擎（摘要與智慧格式化用）。
/// 預設模型：Ternary-Bonsai-27B（Qwen3.6-27B 混合注意力基底、2-bit ternary、
/// ~8.5GB、支援 thinking、Apache 2.0）。實測輾壓 8B 版：會議紀錄能抓出逐人
/// 分工、每人觀點不會重複崩潰；代價是每次生成 2–3.5 分鐘。
/// 快速替代：`--summary-model prism-ml/Ternary-Bonsai-8B-mlx-2bit`（10 倍快、品質差）。
/// 首次使用自動下載；跑 GPU（與轉錄共用，job queue 已序列化）。
public actor MLXLMSummaryEngine: SummaryEngine {
    public static let defaultRepo = "prism-ml/Ternary-Bonsai-27B-mlx-2bit"

    public nonisolated let engineName: String
    public nonisolated var isAvailable: Bool { true }
    /// Bonsai context 65,536 tokens：24,000 字元（約 3 萬 tokens）仍留大量輸出空間。
    /// 50 分鐘會議的逐字稿含時間/語者前綴約 1.7 萬字元 → 整篇單次直出、跳過 map。
    public nonisolated var preferredInputCharacterLimit: Int { 24_000 }

    private let modelRepo: String
    private var container: ModelContainer?

    public init(modelRepo: String = MLXLMSummaryEngine.defaultRepo) {
        self.modelRepo = modelRepo
        self.engineName = "mlx:\(modelRepo)"
    }

    /// 批次用（map 濃縮、逐段格式化）：關閉 thinking 求快。
    public func generate(instructions: String, input: String) async throws -> String {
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
                    let stream = try await self.makeStream(
                        instructions: instructions, input: input, thinking: thinking)
                    for try await chunk in stream {
                        continuation.yield(chunk)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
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

    public func preload() async throws {
        _ = try await loadedContainer()
    }

    public var isLoaded: Bool { container != nil }

    private func loadedContainer() async throws -> ModelContainer {
        if let container { return container }
        let loaded = try await #huggingFaceLoadModelContainer(
            configuration: ModelConfiguration(id: modelRepo))
        container = loaded
        return loaded
    }
}
