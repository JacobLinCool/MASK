import Foundation
import MaskData

/// UI（SwiftUI）與 HTTP server 的共同入口——前後分離的真正邊界。
/// 兩邊都打這個 facade，共用同一個 orchestrator／event bus／資料庫。
public struct MaskServices: Sendable {
    public let database: AppDatabase
    public let recordings: RecordingRepository
    public let transcripts: TranscriptRepository
    public let jobs: JobRepository
    public let stats: StatsRepository
    public let settings: SettingsRepository
    public let persons: PersonRepository
    public let speakers: SpeakerRepository
    public let collections: CollectionRepository
    public let vocabulary: VocabularyRepository
    public let summaries: SummaryRepository
    public let codexSummaries: CodexSummaryBridge
    /// 摘要引擎是否可用（init 時評估；drawer 顯示用）
    public let summaryEngineAvailable: Bool
    public let identity: IdentityService
    public let events: JobEventBus
    public let orchestrator: JobOrchestrator
    public let dataDirectory: URL

    public init(
        database: AppDatabase,
        engine: any TranscriptionEngine,
        speakerEngine: (any SpeakerAttributionEngine)? = nil,
        summaryEngine: any SummaryEngine = FoundationModelSummaryEngine(),
        dataDirectory: URL
    ) {
        self.database = database
        self.recordings = RecordingRepository(database)
        self.transcripts = TranscriptRepository(database)
        self.jobs = JobRepository(database)
        self.stats = StatsRepository(database)
        self.settings = SettingsRepository(database)
        self.persons = PersonRepository(database)
        self.speakers = SpeakerRepository(database)
        self.collections = CollectionRepository(database)
        self.vocabulary = VocabularyRepository(database)
        self.summaries = SummaryRepository(database)
        self.summaryEngineAvailable = summaryEngine.isAvailable
        self.identity = IdentityService(database)
        self.dataDirectory = dataDirectory
        let bus = JobEventBus()
        self.events = bus
        self.codexSummaries = CodexSummaryBridge(database: database, bus: bus)
        self.orchestrator = JobOrchestrator(
            database: database,
            engine: engine,
            speakerEngine: speakerEngine,
            summaryEngine: summaryEngine,
            dataDirectory: dataDirectory,
            bus: bus
        )
    }

    // MARK: - 人工編修（UI 與 API 共用同一條路）
    //
    // 不變式：人工結果永遠贏過自動結果。每個寫入點都把該筆標成 manual，
    // 而重跑辨識的自動寫入一律帶 `WHERE clusterAssignedBy = 'auto'`，因此不會回頭覆寫。

    /// 把單一句子改指派給另一個 cluster（clusterId 傳 nil＝解除指派）。
    public func setSegmentSpeaker(segmentId: String, clusterId: String?) async throws {
        guard try await transcripts.fetchSegment(id: segmentId) != nil else {
            throw MaskError.notFound("segment \(segmentId)")
        }
        if let clusterId, try await speakers.fetchCluster(id: clusterId) == nil {
            throw MaskError.notFound("cluster \(clusterId)")
        }
        try await speakers.assignSegment(segmentId: segmentId, clusterId: clusterId)
    }

    /// 接受／駁回系統對某句語者的提案，兩者都會把該句鎖成人工結果。
    public func resolveSegmentSuggestion(segmentId: String, accept: Bool) async throws {
        guard try await transcripts.fetchSegment(id: segmentId) != nil else {
            throw MaskError.notFound("segment \(segmentId)")
        }
        if accept {
            try await speakers.acceptSuggestion(segmentId: segmentId)
        } else {
            try await speakers.rejectSuggestion(segmentId: segmentId)
        }
    }

    /// 人工修正片段時間邊界。
    public func setSegmentTiming(
        segmentId: String, startTime: Double, endTime: Double
    ) async throws {
        guard try await transcripts.fetchSegment(id: segmentId) != nil else {
            throw MaskError.notFound("segment \(segmentId)")
        }
        try await transcripts.updateSegmentTiming(
            id: segmentId, startTime: startTime, endTime: endTime)
    }

    /// 人工替語者改名（傳 nil 還原成自動標籤）。
    public func renameSpeaker(clusterId: String, label: String?) async throws {
        guard try await speakers.fetchCluster(id: clusterId) != nil else {
            throw MaskError.notFound("cluster \(clusterId)")
        }
        try await speakers.renameCluster(clusterId: clusterId, label: label)
    }

    /// 模型漏掉某位語者時，人工新增一個空的語者，之後可把句子搬進來。
    public func addSpeaker(
        recordingId: String, label: String
    ) async throws -> SpeakerClusterRecord {
        guard try await recordings.fetch(id: recordingId) != nil else {
            throw MaskError.notFound("錄音 \(recordingId)")
        }
        let trimmed = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw MaskError.invalidInput("語者名稱不可為空") }
        return try await speakers.createCluster(recordingId: recordingId, label: trimmed)
    }

    // MARK: - 錄音刪除與檔案清掃（UI 與 API 共用同一條路）

    /// 刪除錄音：DB cascade（逐字稿／segments／clusters／摘要）＋磁碟上的音訊副本與 peaks。
    /// 人物與聲紋樣本刻意保留（跨錄音身分不受影響）。
    public func deleteRecording(id: String) async throws {
        guard let recording = try await recordings.fetch(id: id) else {
            throw MaskError.jobNotFound("錄音 \(id)")
        }
        try await recordings.delete(id: id)
        for path in [recording.storedAudioPath, recording.peaksPath].compactMap({ $0 }) {
            try? FileManager.default.removeItem(atPath: path)
        }
    }

    /// 清掉 audio/、peaks/ 下沒有對應 DB row 的孤兒檔。回傳清除數量。
    @discardableResult
    public func cleanupOrphanFiles() async throws -> Int {
        let validIds = Set(try await recordings.allIds())
        var removed = 0
        for (folder, ext) in [("audio", "wav"), ("peaks", "peaks")] {
            let directory = dataDirectory.appendingPathComponent(folder)
            guard
                let files = try? FileManager.default.contentsOfDirectory(
                    at: directory, includingPropertiesForKeys: nil,
                    options: [.skipsHiddenFiles])
            else { continue }
            for file in files where file.pathExtension == ext {
                let stem = file.deletingPathExtension().lastPathComponent
                if !validIds.contains(stem) {
                    try? FileManager.default.removeItem(at: file)
                    removed += 1
                }
            }
        }
        return removed
    }
}
