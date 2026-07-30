import Foundation

/// 語者聲紋抽取引擎。production attribution 與即時人物提示共用此 WeSpeaker 空間。
public protocol SpeakerEmbeddingEngine: Sendable {
    /// 向量維度（wespeaker_v2 = 256）。
    var dimensions: Int { get }
    /// 產生向量的精確模型版本，格式為 `repository@immutable-revision`。
    var modelId: String { get }
    /// 依輸入順序批次回傳 L2-normalized embeddings。
    ///
    /// 每個 window 都是 16kHz mono、單一語者、最長 10 秒。實作者必須
    /// 回傳相同數量且順序一致的向量，任何一筆失敗都讓整批明確失敗。
    func embeddings(for windows: [[Float]]) async throws -> [[Float]]
}
