import Foundation

#if canImport(FoundationModels)
    import FoundationModels
#endif

/// Apple on-device Foundation Model 的摘要引擎。
public struct FoundationModelSummaryEngine: SummaryEngine {
    public let engineName = "foundation_models"

    public init() {}

    public var isAvailable: Bool {
        #if canImport(FoundationModels)
            return SystemLanguageModel.default.availability == .available
        #else
            return false
        #endif
    }

    public func generate(instructions: String, input: String) async throws -> String {
        #if canImport(FoundationModels)
            let session = LanguageModelSession(instructions: instructions)
            let response = try await session.respond(to: input)
            return response.content
        #else
            throw MilkTranscribeError.liveSession(String(localized: "此系統不支援 FoundationModels"))
        #endif
    }
}
