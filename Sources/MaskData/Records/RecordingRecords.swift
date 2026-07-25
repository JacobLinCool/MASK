import Foundation
import GRDB

public struct RecordingRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "recordings"

    public var id: String
    public var title: String
    public var sourceType: SourceType
    public var originalFilePath: String?
    public var storedAudioPath: String?
    public var peaksPath: String?
    public var durationSeconds: Double
    public var language: String?
    public var collectionId: String?
    public var activeTranscriptId: String?
    public var createdAt: Date
    public var updatedAt: Date

    public enum SourceType: String, Codable, Sendable {
        case file
        case live
    }

    public init(
        id: String = UUID().uuidString,
        title: String,
        sourceType: SourceType,
        originalFilePath: String? = nil,
        storedAudioPath: String? = nil,
        peaksPath: String? = nil,
        durationSeconds: Double = 0,
        language: String? = nil,
        collectionId: String? = nil,
        activeTranscriptId: String? = nil,
        createdAt: Date = Date(),
        updatedAt: Date = Date()
    ) {
        self.id = id
        self.title = title
        self.sourceType = sourceType
        self.originalFilePath = originalFilePath
        self.storedAudioPath = storedAudioPath
        self.peaksPath = peaksPath
        self.durationSeconds = durationSeconds
        self.language = language
        self.collectionId = collectionId
        self.activeTranscriptId = activeTranscriptId
        self.createdAt = createdAt
        self.updatedAt = updatedAt
    }
}

public struct TranscriptRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "transcripts"

    public var id: String
    public var recordingId: String
    public var engine: String
    public var modelRevision: String?
    public var postprocessChain: String?
    /// 這份 transcript 的原始切塊方式；界定 MOSS local speaker label 的 scope。
    /// nil＝欄位加入前的舊資料。
    public var chunking: Chunking?
    public var createdAt: Date

    public enum Chunking: String, Codable, Sendable {
        /// 檔案切塊（低能量點下刀）：S0x 只在各塊內有意義
        case file
        /// live 逐 turn（chunkIndex＝turnId）：S0x 只在各 turn 內有意義
        case turn
    }

    public init(
        id: String = UUID().uuidString,
        recordingId: String,
        engine: String,
        modelRevision: String? = nil,
        postprocessChain: String? = nil,
        chunking: Chunking? = nil,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.recordingId = recordingId
        self.engine = engine
        self.modelRevision = modelRevision
        self.postprocessChain = postprocessChain
        self.chunking = chunking
        self.createdAt = createdAt
    }
}

public struct SegmentRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "segments"

    public var id: String
    public var transcriptId: String
    public var idx: Int
    public var startTime: Double
    public var endTime: Double
    public var textRaw: String
    public var textProcessed: String?
    public var textEdited: String?
    public var charCount: Int
    public var chunkIndex: Int
    public var localSpeakerLabel: String?
    public var clusterId: String?
    public var clusterAssignedBy: AssignedBy
    /// 系統認為這句可能其實屬於另一個 cluster。與 `clusterId` 分開存：提案不動現行指派，
    /// 接受後才寫入 `clusterId` 並轉為 `.manual`。nil＝無提案。
    public var suggestedClusterId: String?
    /// 提案的把握度（0–1），供 UI 分級呈現。
    public var suggestionConfidence: Double?

    public enum AssignedBy: String, Codable, Sendable {
        case auto
        case manual
    }

    /// 顯示優先序：edited > processed > raw
    public var displayText: String {
        textEdited ?? textProcessed ?? textRaw
    }

    /// 有未處理的語者提案（且與現行指派不同）。
    public var hasOpenSuggestion: Bool {
        guard let suggestedClusterId else { return false }
        return suggestedClusterId != clusterId && clusterAssignedBy != .manual
    }

    public init(
        id: String = UUID().uuidString,
        transcriptId: String,
        idx: Int,
        startTime: Double,
        endTime: Double,
        textRaw: String,
        textProcessed: String? = nil,
        textEdited: String? = nil,
        charCount: Int = 0,
        chunkIndex: Int = 0,
        localSpeakerLabel: String? = nil,
        clusterId: String? = nil,
        clusterAssignedBy: AssignedBy = .auto,
        suggestedClusterId: String? = nil,
        suggestionConfidence: Double? = nil
    ) {
        self.id = id
        self.transcriptId = transcriptId
        self.idx = idx
        self.startTime = startTime
        self.endTime = endTime
        self.textRaw = textRaw
        self.textProcessed = textProcessed
        self.textEdited = textEdited
        self.charCount = charCount
        self.chunkIndex = chunkIndex
        self.localSpeakerLabel = localSpeakerLabel
        self.clusterId = clusterId
        self.clusterAssignedBy = clusterAssignedBy
        self.suggestedClusterId = suggestedClusterId
        self.suggestionConfidence = suggestionConfidence
    }
}
