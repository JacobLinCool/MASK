import Foundation
import MaskCore
import MaskData

// MARK: - 請求

struct TranscriptionRequestDTO: Codable {
    var path: String
    var title: String?
    var collectionId: String?
    /// nil＝預設 chain；[]＝跳過後處理
    var chain: [String]?
}

struct RecordingPatchDTO: Codable {
    var title: String?
    var collectionId: String?
}

// MARK: - 回應

struct JobDTO: Codable {
    var id: String
    var kind: String
    var state: String
    var stage: String?
    var progress: Double
    var recordingId: String?
    var error: String?
    var createdAt: Date
    var startedAt: Date?
    var finishedAt: Date?

    init(_ record: JobRecord) {
        id = record.id
        kind = record.kind.rawValue
        state = record.state.rawValue
        stage = record.stage
        progress = record.progress
        recordingId = record.recordingId
        error = record.error
        createdAt = record.createdAt
        startedAt = record.startedAt
        finishedAt = record.finishedAt
    }
}

struct RecordingDTO: Codable {
    var id: String
    var title: String
    var sourceType: String
    var durationSeconds: Double
    var language: String?
    var collectionId: String?
    var activeTranscriptId: String?
    var createdAt: Date
    var updatedAt: Date

    init(_ record: RecordingRecord) {
        id = record.id
        title = record.title
        sourceType = record.sourceType.rawValue
        durationSeconds = record.durationSeconds
        language = record.language
        collectionId = record.collectionId
        activeTranscriptId = record.activeTranscriptId
        createdAt = record.createdAt
        updatedAt = record.updatedAt
    }
}

struct SegmentDTO: Codable {
    var id: String
    var idx: Int
    var start: Double
    var end: Double
    var speaker: String?
    var text: String
    var textRaw: String
    var textProcessed: String?
    var textEdited: String?
    var chunkIndex: Int
    var clusterId: String?
    /// 語者是人工指派的（不會被自動重算覆寫）
    var speakerManual: Bool
    /// 系統建議把這句改指派給這個 cluster（nil＝無提案）
    var suggestedClusterId: String?
    var suggestionConfidence: Double?

    init(_ record: SegmentRecord) {
        id = record.id
        idx = record.idx
        start = record.startTime
        end = record.endTime
        speaker = record.localSpeakerLabel
        text = record.displayText
        textRaw = record.textRaw
        textProcessed = record.textProcessed
        textEdited = record.textEdited
        chunkIndex = record.chunkIndex
        clusterId = record.clusterId
        speakerManual = record.clusterAssignedBy == .manual
        suggestedClusterId = record.hasOpenSuggestion ? record.suggestedClusterId : nil
        suggestionConfidence = record.hasOpenSuggestion ? record.suggestionConfidence : nil
    }
}

struct EnqueuedDTO: Codable {
    var jobId: String
    var recordingId: String
}

struct HealthDTO: Codable {
    var name: String
    var version: String
    var port: Int
    var recordings: Int
}

struct ErrorDTO: Codable {
    var error: String
}

// MARK: - 錯誤

enum APIError: Error {
    case notFound(String)
    case badRequest(String)
    case unauthorized

    var statusCodeAndMessage: (Int, String) {
        switch self {
        case .notFound(let what): return (404, "找不到 \(what)")
        case .badRequest(let message): return (400, message)
        case .unauthorized: return (401, "未授權")
        }
    }
}
