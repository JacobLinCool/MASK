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
