import Foundation

/// 語者聲紋抽取引擎。production attribution 與即時人物提示共用此 WeSpeaker 空間。
public protocol SpeakerEmbeddingEngine: Sendable {
    /// 向量維度（wespeaker_v2 = 256）。
    var dimensions: Int { get }
    /// 對一段 16kHz mono 音訊（單一語者、最長 10 秒）回傳 L2-normalized embedding。
    func embedding(for samples: [Float]) async throws -> [Float]
}
