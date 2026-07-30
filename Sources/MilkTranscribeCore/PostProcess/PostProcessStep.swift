import Foundation
import MilkTranscribeData

/// 逐段文字後處理步驟。每一步都有足以重現／稽核輸出的 provenance。
public protocol PostProcessStep: Sendable {
    var id: String { get }
    var displayName: String { get }
    var processorRevision: String { get }
    var executionMode: ProcessingExecutionMode { get }
    var processorConfig: String? { get }
    var modelId: String? { get }
    /// 夠快（µs–ms 級）可以在轉錄串流中逐段即時套用；LLM 類步驟為 false。
    var isStreamable: Bool { get }
    func process(_ text: String) async throws -> String
}

extension PostProcessStep {
    public var isStreamable: Bool { true }
    public var executionMode: ProcessingExecutionMode { .local }
    public var processorConfig: String? { nil }
    public var modelId: String? { nil }
}

public struct PostProcessStepInfo: Sendable, Codable, Equatable {
    public var id: String
    public var name: String
    public var available: Bool
}

/// 使用者可理解、可持久化的自動後處理設定。
///
/// pipeline 仍以 step id 陣列運作；這個型別負責把 UI 選項轉成唯一、合法且順序穩定的
/// chain。智慧標點先整理原語言內容，中文轉換與 CJK 間距最後套用，避免生成式步驟改回
/// 使用者指定的字體或空格風格。
public struct PostProcessConfiguration: Sendable, Equatable {
    public enum ChineseConversion: String, CaseIterable, Hashable, Sendable {
        case unchanged
        case simplifiedToTaiwan
        case traditionalToSimplified

        fileprivate var stepID: String? {
            switch self {
            case .unchanged: nil
            case .simplifiedToTaiwan: "opencc_s2twp"
            case .traditionalToSimplified: "opencc_t2s"
            }
        }
    }

    public static let `default` = PostProcessConfiguration(
        smartFormattingEnabled: false,
        chineseConversion: .simplifiedToTaiwan,
        cjkLatinSpacingEnabled: true)

    public var smartFormattingEnabled: Bool
    public var chineseConversion: ChineseConversion
    public var cjkLatinSpacingEnabled: Bool

    public init(
        smartFormattingEnabled: Bool,
        chineseConversion: ChineseConversion,
        cjkLatinSpacingEnabled: Bool
    ) {
        self.smartFormattingEnabled = smartFormattingEnabled
        self.chineseConversion = chineseConversion
        self.cjkLatinSpacingEnabled = cjkLatinSpacingEnabled
    }

    public init(chain: [String]) {
        smartFormattingEnabled = chain.contains("fm_format")
        if chain.contains("opencc_s2twp") {
            chineseConversion = .simplifiedToTaiwan
        } else if chain.contains("opencc_t2s") {
            chineseConversion = .traditionalToSimplified
        } else {
            chineseConversion = .unchanged
        }
        cjkLatinSpacingEnabled = chain.contains("pangu")
    }

    public var chain: [String] {
        var result: [String] = []
        if smartFormattingEnabled { result.append("fm_format") }
        if let conversion = chineseConversion.stepID { result.append(conversion) }
        if cjkLatinSpacingEnabled { result.append("pangu") }
        return result
    }

    /// `none` 與既有 CLI／資料庫格式一致，能區分「明確關閉」與「尚未設定」。
    public var storageValue: String {
        chain.isEmpty ? "none" : chain.joined(separator: ",")
    }
}

/// Immutable post-processing catalog.
///
/// Each `MilkTranscribeServices` instance owns one catalog, so its text engine and availability
/// cannot leak into another app instance or parallel test.
public struct PostProcessRegistry: Sendable {
    /// 預設 chain：MOSS 輸出簡體 → 轉正體台灣用語 → 中英之間加空格。
    public var defaultChain: [String] { PostProcessConfiguration.default.chain }

    private enum SmartFormatter: Sendable {
        case foundationModels
        case textEngine(any SummaryEngine)
    }

    private let smartFormatter: SmartFormatter

    /// 使用 Apple Foundation Models 的明確設定。這是沒有注入文字引擎時的本機預設，
    /// 不是 process-global fallback。
    public init() {
        smartFormatter = .foundationModels
    }

    /// 使用指定文字引擎（App／CLI 注入本地 MLX LLM）。
    public init(textEngine: any SummaryEngine) {
        smartFormatter = .textEngine(textEngine)
    }

    /// 智慧格式化 step 目前是否可用（注入的文字引擎，或明確設定的 Apple FM）。
    public var isSmartFormatAvailable: Bool {
        switch smartFormatter {
        case .foundationModels:
            return FoundationModelStep.isAvailable
        case .textEngine(let engine):
            return engine.isAvailable
        }
    }

    public func step(id: String) -> (any PostProcessStep)? {
        switch id {
        case "opencc_s2twp": return OpenCCStep()
        case "opencc_t2s": return OpenCCStep(direction: .traditionalToSimplified)
        case "pangu": return PanguStep()
        case "fm_format":
            switch smartFormatter {
            case .foundationModels:
                return FoundationModelStep()
            case .textEngine(let engine):
                return LLMFormatStep(engine: engine)
            }
        default: return nil
        }
    }

    public func steps(for chain: [String]) -> [any PostProcessStep] {
        chain.compactMap { step(id: $0) }
    }

    /// chain 中可即時逐段套用的步驟（轉錄途中顯示用）。
    public func streamingSteps(for chain: [String]) -> [any PostProcessStep] {
        steps(for: chain).filter(\.isStreamable)
    }

    /// 依序套用 steps；持久化流程不得把失敗偽裝成成功。
    public func apply(
        _ steps: [any PostProcessStep],
        to text: String
    ) async throws -> String {
        var result = text
        for step in steps {
            result = try await step.process(result)
        }
        return result
    }

    /// Only transient live preview may keep the last renderable text when a
    /// stream-safe display transform fails. No artifact is persisted here.
    public func applyPreview(
        _ steps: [any PostProcessStep],
        to text: String
    ) async -> String {
        (try? await apply(steps, to: text)) ?? text
    }

    public var available: [PostProcessStepInfo] {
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
    public func parseChain(_ raw: String?) -> [String] {
        guard let raw, !raw.isEmpty else { return defaultChain }
        if raw == "none" { return [] }
        return raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
    }
}
