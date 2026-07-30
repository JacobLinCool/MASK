import Foundation
import GRDB

public struct SpeakerClusterRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "speaker_clusters"

    public var id: String
    public var recordingId: String
    /// 自動推導的標籤（沿用時長最長成員的 MOSS 標籤，如 "S01"／"S01·2"）。重跑辨識會更新。
    public var displayLabel: String
    /// 人工改名。設了就永遠優先於 `displayLabel`，且重跑辨識不覆寫。
    public var displayLabelOverride: String?
    public var centroid: Data?
    public var dims: Int?
    public var centroidModelId: String?
    public var totalSeconds: Double
    public var personId: String?
    public var assignmentMethod: AssignmentMethod?
    public var assignmentConfidence: Double?

    public enum AssignmentMethod: String, Codable, Sendable {
        case auto
        case suggested
        case manual
    }

    /// 顯示優先序：人工改名 > 自動標籤。
    public var effectiveLabel: String {
        displayLabelOverride ?? displayLabel
    }

    public init(
        id: String = UUID().uuidString,
        recordingId: String,
        displayLabel: String,
        displayLabelOverride: String? = nil,
        centroid: Data? = nil,
        dims: Int? = nil,
        centroidModelId: String?,
        totalSeconds: Double = 0,
        personId: String? = nil,
        assignmentMethod: AssignmentMethod? = nil,
        assignmentConfidence: Double? = nil
    ) {
        self.id = id
        self.recordingId = recordingId
        self.displayLabel = displayLabel
        self.displayLabelOverride = displayLabelOverride
        self.centroid = centroid
        self.dims = dims
        self.centroidModelId = centroidModelId
        self.totalSeconds = totalSeconds
        self.personId = personId
        self.assignmentMethod = assignmentMethod
        self.assignmentConfidence = assignmentConfidence
    }
}

public struct SegmentEmbeddingRecord: Codable, Sendable, Equatable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "segment_embeddings"

    public var segmentId: String
    public var embedding: Data
    public var dims: Int
    public var windowSeconds: Double
    public var modelId: String

    public init(
        segmentId: String, embedding: Data, dims: Int, windowSeconds: Double,
        modelId: String
    ) {
        self.segmentId = segmentId
        self.embedding = embedding
        self.dims = dims
        self.windowSeconds = windowSeconds
        self.modelId = modelId
    }
}

public struct PersonRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "persons"

    public var id: String
    public var name: String
    public var note: String?
    /// Alternative names / nicknames this person is called by. Stored as JSON. Fed as
    /// hotwords (alongside `name`) so the model spells them correctly in transcripts.
    public var aliases: [String]
    /// Marks the app user themselves ("me"). At most one person has this set; seeded by
    /// first-run onboarding and used as the default scene's sole hotword-contributing member.
    public var isSelf: Bool
    public var colorHex: String?
    public var centroid: Data?
    public var dims: Int?
    public var centroidModelId: String?
    public var voiceprintCount: Int
    public var createdAt: Date
    public var archivedAt: Date?

    public init(
        id: String = UUID().uuidString,
        name: String,
        note: String? = nil,
        aliases: [String] = [],
        isSelf: Bool = false,
        colorHex: String? = nil,
        centroid: Data? = nil,
        dims: Int? = nil,
        centroidModelId: String? = nil,
        voiceprintCount: Int = 0,
        createdAt: Date = Date(),
        archivedAt: Date? = nil
    ) {
        self.id = id
        self.name = name
        self.note = note
        self.aliases = aliases
        self.isSelf = isSelf
        self.colorHex = colorHex
        self.centroid = centroid
        self.dims = dims
        self.centroidModelId = centroidModelId
        self.voiceprintCount = voiceprintCount
        self.createdAt = createdAt
        self.archivedAt = archivedAt
    }
}

public struct VoiceprintRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "voiceprints"

    public var id: String
    public var personId: String
    public var embedding: Data
    public var dims: Int
    public var modelId: String
    public var sourceSegmentId: String?
    public var sourceRecordingId: String?
    public var quality: Double
    public var createdAt: Date

    public init(
        id: String = UUID().uuidString,
        personId: String,
        embedding: Data,
        dims: Int,
        modelId: String,
        sourceSegmentId: String? = nil,
        sourceRecordingId: String? = nil,
        quality: Double,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.personId = personId
        self.embedding = embedding
        self.dims = dims
        self.modelId = modelId
        self.sourceSegmentId = sourceSegmentId
        self.sourceRecordingId = sourceRecordingId
        self.quality = quality
        self.createdAt = createdAt
    }
}

/// embedding BLOB ↔ [Float] 的標準轉換（256×Float32 little-endian）。
public enum EmbeddingCodec {
    public static func encode(_ vector: [Float]) -> Data {
        vector.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    public static func decode(_ data: Data, dims: Int) -> [Float]? {
        guard data.count == dims * MemoryLayout<Float>.size else { return nil }
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
    }
}
