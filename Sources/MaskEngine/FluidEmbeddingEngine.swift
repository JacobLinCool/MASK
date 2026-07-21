import FluidAudio
import Foundation
import MaskCore

/// FluidAudio（CoreML wespeaker_v2）語者聲紋引擎。
/// 首次使用會下載 diarizer 模型（~100MB）；跑 ANE/CPU，不與 MLX 搶 GPU。
/// 模型授權 CC-BY-4.0（pyannote/WeSpeaker），app 的「關於」頁需標註出處。
public actor FluidEmbeddingEngine: SpeakerEmbeddingEngine {
    public nonisolated let dimensions = 256

    private var manager: DiarizerManager?

    public init() {}

    public func preload() async throws {
        _ = try await loadedManager()
    }

    public func unload() {
        manager?.cleanup()
        manager = nil
    }

    public func embedding(for samples: [Float]) async throws -> [Float] {
        let manager = try await loadedManager()
        // wespeaker 視窗上限 10 秒（160k samples），超過取前 10 秒
        let clipped = samples.count > 160_000 ? Array(samples[0..<160_000]) : samples
        return try manager.extractSpeakerEmbedding(from: clipped)
    }

    private func loadedManager() async throws -> DiarizerManager {
        if let manager { return manager }
        let models = try await DiarizerModels.downloadIfNeeded()
        let created = DiarizerManager()
        created.initialize(models: models)
        manager = created
        return created
    }
}
