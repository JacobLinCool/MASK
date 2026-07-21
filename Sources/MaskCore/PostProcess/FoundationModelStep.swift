import Foundation

#if canImport(FoundationModels)
    import FoundationModels
#endif

/// 用 Apple on-device Foundation Model 逐段整理文字：補標點、修正明顯辨識雜訊。
/// 模型不可用（未開啟 Apple Intelligence、模型下載中）時原文通過；
/// 單段失敗（rate limit、超長）也回退原文——後處理永遠不能弄丟內容。
public struct FoundationModelStep: PostProcessStep {
    public let id = "fm_format"
    public let displayName = "Apple 智慧格式化（標點／斷句）"
    /// LLM 逐段約 1 秒，不適合即時顯示路徑。
    public let isStreamable = false

    public init() {}

    public static var isAvailable: Bool {
        #if canImport(FoundationModels)
            return SystemLanguageModel.default.availability == .available
        #else
            return false
        #endif
    }

    public func process(_ text: String) async throws -> String {
        #if canImport(FoundationModels)
            guard Self.isAvailable else { return text }
            // 逐字稿單段通常 <100 字，遠低於 4096 token context
            let session = LanguageModelSession(
                instructions: """
                    你是逐字稿的格式整理員。使用者給你一段口語轉錄文字，你輸出整理後的同一段文字：
                    - 補上合適的標點符號
                    - 保留所有原始內容與口語詞（呃、嗯等一律保留），不得增刪、改寫或翻譯
                    - 不要加任何說明或前後綴
                    """)
            do {
                let response = try await session.respond(
                    to: text, generating: FormattedSegment.self)
                let formatted = response.content.formattedText
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                return formatted.isEmpty ? text : formatted
            } catch {
                return text
            }
        #else
            return text
        #endif
    }
}

#if canImport(FoundationModels)
    @Generable
    struct FormattedSegment {
        @Guide(description: "整理後的同一段文字，內容不變只調整標點與格式")
        var formattedText: String
    }
#endif
