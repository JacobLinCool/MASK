@preconcurrency import FluidAudio
import Foundation
import MilkTranscribeCore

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
    public static let embeddingModelRepository = ModelCatalog.fluidRepo
    public static let embeddingModelRevision = ModelCatalog.fluidRevision
    public static let defaultModelId = ModelCatalog.fluidModelId

    public nonisolated let dimensions = 256
    public nonisolated let modelId = FluidSpeakerEngine.defaultModelId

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

    public func embeddings(for windows: [[Float]]) async throws -> [[Float]] {
        guard !windows.isEmpty else { return [] }
        let manager = try await loadedEmbeddingManager()
        return try windows.enumerated().map { index, samples in
            guard !samples.isEmpty else {
                throw MilkTranscribeError.invalidInput("第 \(index) 個聲紋視窗不可為空")
            }
            // WeSpeaker 視窗上限 10 秒（160k samples）。
            let clipped =
                samples.count > 160_000
                ? Array(samples[0..<160_000])
                : samples
            let vector = try manager.extractSpeakerEmbedding(from: clipped)
            guard vector.count == dimensions else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "第 \(index) 個聲紋維度錯誤：\(vector.count)")
            }
            // 非有限值必須當場失敗：NaN 一旦進到 person centroid，該人物的所有
            // cosine 都會回 0——永遠比不中，而且完全沉默。
            guard vector.allSatisfy(\.isFinite) else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "第 \(index) 個聲紋含非有限值")
            }
            return vector
        }
    }

    public func diarize(
        audioURL: URL,
        inferredSpeakerCount: Int?,
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> SpeakerDiarizationResult {
        if let inferredSpeakerCount, inferredSpeakerCount <= 0 {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "推定 speaker count 無效"))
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
            throw MilkTranscribeError.speakerAnalysisFailed(
                missingCentroids.isEmpty
                    ? String(localized: "離線 diarizer 未偵測到有效語音")
                    : String(localized: "離線 diarizer 缺少 speaker centroid"))
        }
        // centroid 一旦帶 NaN 就會靜默污染整個 embedding space，必須在源頭擋掉。
        for (speakerId, centroid) in centroids {
            guard centroid.count == dimensions, centroid.allSatisfy(\.isFinite) else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "speaker \(speakerId) 的 centroid 無效：維度 \(centroid.count)")
            }
        }
        return SpeakerDiarizationResult(
            turns: turns,
            speakerCentroids: centroids)
    }

    private func loadedEmbeddingManager() async throws -> DiarizerManager {
        if let embeddingManager { return embeddingManager }
        try await FluidSpeakerModelSnapshot.prepare()
        let models = try FluidSpeakerModelSnapshot.loadEmbeddingModels()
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
        try await FluidSpeakerModelSnapshot.prepare()
        let models = try FluidSpeakerModelSnapshot.loadOfflineModels()
        let created = OfflineManagerBox(config: config)
        created.initialize(models: models)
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

    func initialize(models: OfflineDiarizerModels) {
        manager.initialize(models: models)
    }

    func process(
        _ audioURL: URL,
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> DiarizationResult {
        try await manager.process(audioURL, progressCallback: progress)
    }
}
