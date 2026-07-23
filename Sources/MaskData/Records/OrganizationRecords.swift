import Foundation
import GRDB

public struct CollectionRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "collections"

    /// Well-known id of the always-present default scene. Every recording without an
    /// explicit scene is treated as belonging to this one (hotword source of last resort).
    public static let defaultId = "default"

    public var id: String
    public var name: String
    public var note: String?
    public var createdAt: Date
    /// The default scene — non-deletable, and the fallback for recordings with a null collectionId.
    public var isDefault: Bool

    public init(
        id: String = UUID().uuidString,
        name: String,
        note: String? = nil,
        createdAt: Date = Date(),
        isDefault: Bool = false
    ) {
        self.id = id
        self.name = name
        self.note = note
        self.createdAt = createdAt
        self.isDefault = isDefault
    }
}

/// One term in a scene's hotword vocabulary. A scene may hold unlimited terms; only a
/// bounded "active" subset is fed to the transcription model as hotwords (see
/// `VocabularyRepository.activeTerms`). `pinned` terms are always active; the rest fill
/// remaining slots newest-first. `useCount` is reserved for future frequency-based ordering.
public struct CollectionVocabularyRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "collection_vocabulary"

    public var id: String
    public var collectionId: String
    public var term: String
    public var pinned: Bool
    public var addedAt: Date
    public var useCount: Int

    public init(
        id: String = UUID().uuidString,
        collectionId: String,
        term: String,
        pinned: Bool = false,
        addedAt: Date = Date(),
        useCount: Int = 0
    ) {
        self.id = id
        self.collectionId = collectionId
        self.term = term
        self.pinned = pinned
        self.addedAt = addedAt
        self.useCount = useCount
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
