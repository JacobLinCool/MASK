import Foundation
import GRDB

public enum TextArtifactScope: String, Codable, Sendable, CaseIterable {
    case segmentSet = "segment_set"
    case document
}

public enum TextArtifactKind: String, Codable, Sendable, CaseIterable {
    case transcript
    case processed
    case humanEdit = "human_edit"
    case translation
    case summary
    case external
}

public enum ProcessingExecutionMode: String, Codable, Sendable {
    case local
    case codex
    case remote
}

public enum ProcessingRunState: String, Codable, Sendable {
    case running
    case done
    case failed
    case canceled
}

public struct TextArtifactRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "text_artifacts"

    public var id: String
    public var transcriptId: String
    public var parentArtifactId: String?
    public var scope: TextArtifactScope
    public var kind: TextArtifactKind
    public var label: String
    public var language: String?
    public var mediaType: String
    public var processorId: String
    public var processorRevision: String
    public var processorConfig: String?
    public var modelId: String?
    public var contentHash: String?
    public var createdAt: Date

    public init(
        id: String = UUID().uuidString,
        transcriptId: String,
        parentArtifactId: String? = nil,
        scope: TextArtifactScope,
        kind: TextArtifactKind,
        label: String,
        language: String? = nil,
        mediaType: String,
        processorId: String,
        processorRevision: String,
        processorConfig: String? = nil,
        modelId: String? = nil,
        contentHash: String? = nil,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.transcriptId = transcriptId
        self.parentArtifactId = parentArtifactId
        self.scope = scope
        self.kind = kind
        self.label = label
        self.language = language
        self.mediaType = mediaType
        self.processorId = processorId
        self.processorRevision = processorRevision
        self.processorConfig = processorConfig
        self.modelId = modelId
        self.contentHash = contentHash
        self.createdAt = createdAt
    }
}

public struct ArtifactSegmentRecord: Codable, Sendable, Equatable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "artifact_segments"

    public var artifactId: String
    public var segmentId: String
    public var text: String
    public var isHumanEdited: Bool

    public init(
        artifactId: String,
        segmentId: String,
        text: String,
        isHumanEdited: Bool = false
    ) {
        self.artifactId = artifactId
        self.segmentId = segmentId
        self.text = text
        self.isHumanEdited = isHumanEdited
    }
}

/// Processor 的輸出。
///
/// `isHumanEdited` 刻意不在這裡——人工旗標只能由 repository 從 lineage 推導，
/// 不接受呼叫端指定。（曾經可以，結果 DB 裡長出「旗標人工、內容機器」的列，
/// 污染了 `nearestUneditedText` 的還原路徑。）
public struct ProcessedSegmentText: Sendable, Equatable {
    public var segmentId: String
    public var text: String

    public init(segmentId: String, text: String) {
        self.segmentId = segmentId
        self.text = text
    }
}

public struct ArtifactDocumentRecord: Codable, Sendable, Equatable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "artifact_documents"

    public var artifactId: String
    public var content: String

    public init(artifactId: String, content: String) {
        self.artifactId = artifactId
        self.content = content
    }
}

public struct ProcessingRunRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "processing_runs"

    public var id: String
    public var transcriptId: String
    public var jobId: String?
    public var sourceArtifactId: String
    public var outputArtifactId: String?
    public var recipe: String
    /// 這次 run 對人工編修的態度。`.preserve` 是隱含／自動流程的預設；
    /// `.overwrite` 只能來自使用者明示且已確認的動作。
    public var manualOverride: ManualOverridePolicy
    /// `beginRun` 當下 `transcripts.activeArtifactId` 的快照，同時是
    /// 「要保留哪些人工列」的來源與 `completeRun` 的 staleness token。
    /// nil＝v10 之前建立的 run（跳過 overlay 與 staleness check）。
    public var baseActiveArtifactId: String?
    public var state: ProcessingRunState
    public var error: String?
    public var createdAt: Date
    public var finishedAt: Date?

    public init(
        id: String = UUID().uuidString,
        transcriptId: String,
        jobId: String? = nil,
        sourceArtifactId: String,
        outputArtifactId: String? = nil,
        recipe: String,
        manualOverride: ManualOverridePolicy = .preserve,
        baseActiveArtifactId: String? = nil,
        state: ProcessingRunState = .running,
        error: String? = nil,
        createdAt: Date = Date(),
        finishedAt: Date? = nil
    ) {
        self.id = id
        self.transcriptId = transcriptId
        self.jobId = jobId
        self.sourceArtifactId = sourceArtifactId
        self.outputArtifactId = outputArtifactId
        self.recipe = recipe
        self.manualOverride = manualOverride
        self.baseActiveArtifactId = baseActiveArtifactId
        self.state = state
        self.error = error
        self.createdAt = createdAt
        self.finishedAt = finishedAt
    }
}

public struct ProcessingStepRunRecord: Codable, Sendable, Equatable, Identifiable,
    FetchableRecord, PersistableRecord
{
    public static let databaseTableName = "processing_step_runs"

    public var id: String
    public var runId: String
    public var ordinal: Int
    public var processorId: String
    public var processorRevision: String
    public var executionMode: ProcessingExecutionMode
    public var config: String?
    public var inputArtifactId: String
    public var outputArtifactId: String?
    public var state: ProcessingRunState
    public var error: String?
    public var startedAt: Date
    public var finishedAt: Date?

    public init(
        id: String = UUID().uuidString,
        runId: String,
        ordinal: Int,
        processorId: String,
        processorRevision: String,
        executionMode: ProcessingExecutionMode,
        config: String? = nil,
        inputArtifactId: String,
        outputArtifactId: String? = nil,
        state: ProcessingRunState = .running,
        error: String? = nil,
        startedAt: Date = Date(),
        finishedAt: Date? = nil
    ) {
        self.id = id
        self.runId = runId
        self.ordinal = ordinal
        self.processorId = processorId
        self.processorRevision = processorRevision
        self.executionMode = executionMode
        self.config = config
        self.inputArtifactId = inputArtifactId
        self.outputArtifactId = outputArtifactId
        self.state = state
        self.error = error
        self.startedAt = startedAt
        self.finishedAt = finishedAt
    }
}
