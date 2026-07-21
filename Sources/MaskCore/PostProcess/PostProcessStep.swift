import Foundation
import Synchronization

/// 逐段文字後處理步驟。chain 中依序套用：out = stepN(...step1(textRaw))。
public protocol PostProcessStep: Sendable {
    /// 存進 transcript.postprocessChain 的識別字串。
    var id: String { get }
    var displayName: String { get }
    /// 夠快（µs–ms 級）可以在轉錄串流中逐段即時套用；LLM 類步驟為 false。
    var isStreamable: Bool { get }
    func process(_ text: String) async throws -> String
}

extension PostProcessStep {
    public var isStreamable: Bool { true }
}

public struct PostProcessStepInfo: Sendable, Codable, Equatable {
    public var id: String
    public var name: String
    public var available: Bool
}

public enum PostProcessRegistry {
    /// 預設 chain：MOSS 輸出簡體 → 轉正體台灣用語 → 中英之間加空格。
    public static let defaultChain = ["opencc_s2twp", "pangu"]

    /// 智慧格式化的文字引擎（app／CLI 啟動時註冊本地 MLX LLM）。
    /// 未註冊時 fm_format 退回 Apple Foundation Models。
    private static let textEngineBox = Mutex<(any SummaryEngine)?>(nil)

    public static func registerTextEngine(_ engine: any SummaryEngine) {
        textEngineBox.withLock { $0 = engine }
    }

    static var textEngine: (any SummaryEngine)? {
        textEngineBox.withLock { $0 }
    }

    /// 智慧格式化 step 目前是否可用（MLX 引擎已註冊，或 Apple FM 可用）。
    public static var isSmartFormatAvailable: Bool {
        if let engine = textEngine { return engine.isAvailable }
        return FoundationModelStep.isAvailable
    }

    public static func step(id: String) -> (any PostProcessStep)? {
        switch id {
        case "opencc_s2twp": return OpenCCStep()
        case "opencc_t2s": return OpenCCStep(direction: .traditionalToSimplified)
        case "pangu": return PanguStep()
        case "fm_format":
            if let engine = textEngine {
                return LLMFormatStep(engine: engine)
            }
            return FoundationModelStep()
        default: return nil
        }
    }

    public static func steps(for chain: [String]) -> [any PostProcessStep] {
        chain.compactMap { step(id: $0) }
    }

    /// chain 中可即時逐段套用的步驟（轉錄途中顯示用）。
    public static func streamingSteps(for chain: [String]) -> [any PostProcessStep] {
        steps(for: chain).filter(\.isStreamable)
    }

    /// 依序套用 steps；單步失敗保留當前文字（顯示層永遠不丟內容）。
    public static func apply(_ steps: [any PostProcessStep], to text: String) async -> String {
        var result = text
        for step in steps {
            result = (try? await step.process(result)) ?? result
        }
        return result
    }

    public static var available: [PostProcessStepInfo] {
        [
            PostProcessStepInfo(id: "opencc_s2twp", name: "簡轉繁（台灣用語）", available: true),
            PostProcessStepInfo(id: "opencc_t2s", name: "繁轉簡", available: true),
            PostProcessStepInfo(id: "pangu", name: "盤古之白（中英加空格）", available: true),
            PostProcessStepInfo(
                id: "fm_format", name: "智慧格式化（標點／斷句）",
                available: isSmartFormatAvailable),
        ]
    }

    /// chain 字串（逗號分隔）解析；"none" 或空字串＝不做後處理。
    public static func parseChain(_ raw: String?) -> [String] {
        guard let raw, !raw.isEmpty else { return defaultChain }
        if raw == "none" { return [] }
        return raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
    }
}
