@preconcurrency import FluidAudio
import Foundation
import MaskCore

public struct FluidSpeakerConfiguration: Sendable, Equatable {
    public var clusteringThreshold: Double
    public var segmentationStepRatio: Double
    public var minSegmentDuration: Double
    public var exclusiveSegments: Bool

    public static let production = FluidSpeakerConfiguration(
        clusteringThreshold: 0.7,
        segmentationStepRatio: 0.1,
        minSegmentDuration: 0,
        exclusiveSegments: true)

    public init(
        clusteringThreshold: Double,
        segmentationStepRatio: Double,
        minSegmentDuration: Double,
        exclusiveSegments: Bool
    ) {
        self.clusteringThreshold = clusteringThreshold
        self.segmentationStepRatio = segmentationStepRatio
        self.minSegmentDuration = minSegmentDuration
        self.exclusiveSegments = exclusiveSegments
    }
}

/// FluidAudio 高品質語者引擎。
///
/// - 完整錄音：pyannote Community-1 segmentation + WeSpeaker + PLDA/VBx。
/// - 持久人物：同一個 WeSpeaker embedding space 的 256 維 voiceprint。
public actor FluidSpeakerEngine: SpeakerEmbeddingEngine {
    public nonisolated let dimensions = 256

    private var embeddingManager: DiarizerManager?
    private var offlineManager: OfflineManagerBox?
    private var offlineManagerSpeakerCount: Int?
    private let configuration: FluidSpeakerConfiguration

    public init(configuration: FluidSpeakerConfiguration = .production) {
        self.configuration = configuration
    }

    public func preload() async throws {
        _ = try await loadedEmbeddingManager()
    }

    public func unload() {
        embeddingManager?.cleanup()
        embeddingManager = nil
        offlineManager = nil
        offlineManagerSpeakerCount = nil
    }

    public func embedding(for samples: [Float]) async throws -> [Float] {
        let manager = try await loadedEmbeddingManager()
        // WeSpeaker 視窗上限 10 秒（160k samples）。
        let clipped = samples.count > 160_000 ? Array(samples[0..<160_000]) : samples
        return try manager.extractSpeakerEmbedding(from: clipped)
    }

    public func diarize(
        audioURL: URL,
        inferredSpeakerCount: Int?,
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> SpeakerDiarizationResult {
        if let inferredSpeakerCount, inferredSpeakerCount <= 0 {
            throw MaskError.speakerAnalysisFailed(String(localized: "推定 speaker count 無效"))
        }
        let manager = try await loadedOfflineManager(inferredSpeakerCount: inferredSpeakerCount)
        let result = try await manager.process(audioURL, progress: progress)

        let turns = result.segments
            .map {
                DiarizedSpeakerTurn(
                    speakerId: $0.speakerId,
                    start: Double($0.startTimeSeconds),
                    end: Double($0.endTimeSeconds))
            }
            .filter { $0.end > $0.start }
            .sorted { ($0.start, $0.end, $0.speakerId) < ($1.start, $1.end, $1.speakerId) }

        let centroids = result.speakerDatabase ?? [:]
        let missingCentroids = Set(turns.map(\.speakerId)).subtracting(centroids.keys)
        guard !turns.isEmpty, missingCentroids.isEmpty else {
            throw MaskError.speakerAnalysisFailed(
                missingCentroids.isEmpty
                    ? String(localized: "離線 diarizer 未偵測到有效語音")
                    : String(localized: "離線 diarizer 缺少 speaker centroid"))
        }
        return SpeakerDiarizationResult(
            turns: turns,
            speakerCentroids: centroids)
    }

    private func loadedEmbeddingManager() async throws -> DiarizerManager {
        if let embeddingManager { return embeddingManager }
        let models = try await DiarizerModels.downloadIfNeeded()
        let created = DiarizerManager()
        created.initialize(models: models)
        embeddingManager = created
        return created
    }

    private func loadedOfflineManager(inferredSpeakerCount: Int?) async throws -> OfflineManagerBox {
        if let offlineManager, offlineManagerSpeakerCount == inferredSpeakerCount {
            return offlineManager
        }

        // FluidAudio 0.15.5 的完整 VoxConverse benchmark 顯示：stepRatio 0.1、
        // minSegmentDuration 0 比速度預設再降低約 1.2pp DER。AMI-SDM benchmark
        // 則顯示 threshold 0.7 比 0.6 更能保住正確 speaker count。
        var config = OfflineDiarizerConfig(
            clusteringThreshold: configuration.clusteringThreshold,
            segmentationStepRatio: configuration.segmentationStepRatio,
            minSegmentDuration: configuration.minSegmentDuration,
            exclusiveSegments: configuration.exclusiveSegments)
        if let inferredSpeakerCount {
            config = config.withSpeakers(exactly: inferredSpeakerCount)
        }
        let created = OfflineManagerBox(config: config)
        try await created.prepareModels()
        offlineManager = created
        offlineManagerSpeakerCount = inferredSpeakerCount
        return created
    }
}

/// FluidAudio 0.15.5 的 manager 尚未宣告 Sendable，但其 models 初始化後唯讀，且
/// `process` 本身以結構化 concurrency 管理內部工作。Box 只暴露不可變 manager，外層
/// `FluidSpeakerEngine` actor 仍保證每次只執行一份錄音。
private final class OfflineManagerBox: @unchecked Sendable {
    private let manager: OfflineDiarizerManager

    init(config: OfflineDiarizerConfig) {
        manager = OfflineDiarizerManager(config: config)
    }

    func prepareModels() async throws {
        try await manager.prepareModels()
    }

    func process(
        _ audioURL: URL,
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> DiarizationResult {
        try await manager.process(audioURL, progressCallback: progress)
    }
}
