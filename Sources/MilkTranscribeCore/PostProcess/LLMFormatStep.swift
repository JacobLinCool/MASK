import Foundation

/// 用注入的文字引擎（本地 MLX LLM）逐段整理文字：補標點、修辨識雜訊。
/// 與 FoundationModelStep 同一個 step id（fm_format），既存 chain 設定不受影響。
/// 不可用、空輸出或生成失敗一律向上拋出，讓 processing run 誠實標成失敗。
public struct LLMFormatStep: PostProcessStep {
    public let id = "fm_format"
    public let displayName = "智慧格式化（標點／斷句）"
    public let isStreamable = false
    public let processorRevision = "prompt@1"
    public var modelId: String? { engine.engineName }

    static let instructions = """
        你是多語言逐字稿的格式整理員。使用者會給你一段任意語言的口語轉錄文字，你輸出整理後的同一段文字：
        - 補上合適的標點符號
        - 嚴格保留輸入使用的語言，不得翻譯或轉換中文簡繁字體
        - 保留所有原始內容與口語詞（呃、嗯等一律保留），不得增刪、改寫或翻譯
        - 不要加任何說明或前後綴
        """

    private let engine: any SummaryEngine

    public init(engine: any SummaryEngine) {
        self.engine = engine
    }

    public func process(_ text: String) async throws -> String {
        guard engine.isAvailable else {
            throw MilkTranscribeError.engineReturnedNoResult
        }
        let output = try await engine.generate(instructions: Self.instructions, input: text)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !output.isEmpty else { throw MilkTranscribeError.engineReturnedNoResult }
        return output
    }
}
