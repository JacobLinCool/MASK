import Foundation

/// 用註冊的文字引擎（本地 MLX LLM）逐段整理文字：補標點、修辨識雜訊。
/// 與 FoundationModelStep 同一個 step id（fm_format），既存 chain 設定不受影響。
/// 失敗回退原文——後處理永遠不能弄丟內容。
public struct LLMFormatStep: PostProcessStep {
    public let id = "fm_format"
    public let displayName = "智慧格式化（標點／斷句）"
    public let isStreamable = false

    static let instructions = """
        你是逐字稿的格式整理員。使用者給你一段口語轉錄文字，你輸出整理後的同一段文字：
        - 補上合適的標點符號
        - 保留所有原始內容與口語詞（呃、嗯等一律保留），不得增刪、改寫或翻譯
        - 不要加任何說明或前後綴
        """

    private let engine: any SummaryEngine

    public init(engine: any SummaryEngine) {
        self.engine = engine
    }

    public func process(_ text: String) async throws -> String {
        guard engine.isAvailable else { return text }
        do {
            let output = try await engine.generate(instructions: Self.instructions, input: text)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return output.isEmpty ? text : output
        } catch {
            return text
        }
    }
}
