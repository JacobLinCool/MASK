import Foundation
import MilkTranscribeCore
import MilkTranscribeData

// MARK: - 請求

struct TranscriptionRequestDTO: Codable {
    var path: String
    var title: String?
    var collectionId: String?
    /// nil＝預設 chain；[]＝跳過後處理
    var chain: [String]?
}

/// `PATCH /v1/recordings/:id`：兩個欄位都是三態。
/// 省略 = 不動；`collectionId: null`（或空字串）= 移出場景。
struct RecordingPatchDTO: Decodable {
    var title: Patchable<String> = .absent
    var collectionId: Patchable<String> = .absent

    private enum CodingKeys: String, CodingKey {
        case title
        case collectionId
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        title = try container.decodePatchable(String.self, forKey: .title)
        collectionId = try container.decodePatchable(String.self, forKey: .collectionId)
    }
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
    var collectionId: String?
    var activeTranscriptId: String?
    var createdAt: Date
    var updatedAt: Date

    init(_ record: RecordingRecord) {
        id = record.id
        title = record.title
        sourceType = record.sourceType.rawValue
        durationSeconds = record.durationSeconds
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
    var isHumanEdited: Bool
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
        isHumanEdited = record.textCurrentIsEdited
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

/// 路由層自己產生的錯誤。狀態碼與訊息的對映在 `ErrorResponder`——
/// 這裡刻意不再提供 `(Int, String)`，那個形狀正是逼出
/// `HTTPStatusCode(code, phrase: 中文訊息)` 這個 RFC 9110 違規的元凶。
enum APIError: Error {
    case notFound(String)
    case badRequest(String)
    case unauthorized
    /// 請求本身合法，但與資源目前的狀態衝突（例：對沒有提案的句子做「駁回提案」）。
    case conflict(String)
}

// MARK: - 三態欄位（缺欄位 / 顯式 null / 有值）

/// JSON 物件裡「沒有這個 key」與「這個 key 是 null」在語義上必須可區分。
///
/// 用 `String?` 搭配合成的 `Decodable` 兩者都會解成 `nil`，於是 `PATCH {}` 會被當成
/// 「把這個欄位清成 null」——對 `textEdited` 而言就是靜默毀掉使用者的人工編修。
/// 這個型別強制呼叫端自己決定「缺欄位」要怎麼處理。
enum Patchable<Value: Decodable & Sendable>: Sendable {
    /// 請求裡根本沒有這個 key ⇒ 一律 no-op。
    case absent
    /// 顯式 `null` ⇒ 清除／還原。
    case null
    case value(Value)

    /// 顯式給值時的值；`.absent` 與 `.null` 都回 nil。
    var provided: Value? {
        if case .value(let value) = self { return value }
        return nil
    }

    var isAbsent: Bool {
        if case .absent = self { return true }
        return false
    }
}

extension KeyedDecodingContainer {
    /// 三態解碼：`contains` 區分缺欄位，`decodeNil` 區分顯式 null。
    func decodePatchable<Value: Decodable & Sendable>(
        _ type: Value.Type, forKey key: Key
    ) throws -> Patchable<Value> {
        guard contains(key) else { return .absent }
        if try decodeNil(forKey: key) { return .null }
        return .value(try decode(Value.self, forKey: key))
    }
}
