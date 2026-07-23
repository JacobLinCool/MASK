import Foundation
import GRDB

public struct CollectionRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "collections"

    public var id: String
    public var name: String
    public var note: String?
    public var createdAt: Date

    public init(
        id: String = UUID().uuidString,
        name: String,
        note: String? = nil,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.name = name
        self.note = note
        self.createdAt = createdAt
    }
}

public struct CollectionMemberRecord: Codable, Sendable, Equatable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "collection_members"

    public var collectionId: String
    public var personId: String
    public var addedAt: Date

    public init(collectionId: String, personId: String, addedAt: Date = Date()) {
        self.collectionId = collectionId
        self.personId = personId
        self.addedAt = addedAt
    }
}

public struct JobRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "jobs"

    public var id: String
    public var kind: Kind
    public var recordingId: String?
    public var state: State
    public var stage: String?
    public var progress: Double
    public var payload: String?
    public var error: String?
    public var createdAt: Date
    public var startedAt: Date?
    public var finishedAt: Date?

    public enum Kind: String, Codable, Sendable {
        case transcribeFile = "transcribe_file"
        case retranscribe
        case identify
        case postprocess
        case export
        case summarize
    }

    public enum State: String, Codable, Sendable {
        case queued
        case decoding
        case transcribing
        case embedding
        case identifying
        case postprocessing
        case done
        case failed
        case canceled

        public var isTerminal: Bool {
            switch self {
            case .done, .failed, .canceled: return true
            default: return false
            }
        }
    }

    public init(
        id: String = UUID().uuidString,
        kind: Kind,
        recordingId: String? = nil,
        state: State = .queued,
        stage: String? = nil,
        progress: Double = 0,
        payload: String? = nil,
        error: String? = nil,
        createdAt: Date = Date(),
        startedAt: Date? = nil,
        finishedAt: Date? = nil
    ) {
        self.id = id
        self.kind = kind
        self.recordingId = recordingId
        self.state = state
        self.stage = stage
        self.progress = progress
        self.payload = payload
        self.error = error
        self.createdAt = createdAt
        self.startedAt = startedAt
        self.finishedAt = finishedAt
    }
}

public struct SettingRecord: Codable, Sendable, Equatable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "settings"

    public var key: String
    public var value: String

    public init(key: String, value: String) {
        self.key = key
        self.value = value
    }
}
