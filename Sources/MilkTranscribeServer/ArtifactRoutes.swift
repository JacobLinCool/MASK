import FlyingFox
import Foundation
import MilkTranscribeCore
import MilkTranscribeData

// MARK: - DTOs

/// 逐字稿的一個文字版本。`kind == "human_edit"` 的版本永遠不會被刪除——
/// 這是「人工結果永遠救得回來」的實作基礎：即使某次重跑用了
/// `manualOverride: "overwrite"`，舊版本仍列在這裡，可以切回去。
struct TextArtifactDTO: Codable {
    var id: String
    var parentArtifactId: String?
    /// `segment_set`（逐句）或 `document`（整份文件，例如摘要）
    var scope: String
    /// `transcript` / `processed` / `human_edit` / `translation` / `summary` / `external`
    var kind: String
    var label: String
    var language: String?
    var mediaType: String
    var processorId: String
    var processorRevision: String
    var modelId: String?
    var createdAt: Date
    /// 目前顯示中的版本
    var active: Bool
    /// 可以被設為目前版本（只有逐句版本可以）
    var selectable: Bool

    init(_ record: TextArtifactRecord, activeArtifactId: String?) {
        id = record.id
        parentArtifactId = record.parentArtifactId
        scope = record.scope.rawValue
        kind = record.kind.rawValue
        label = record.label
        language = record.language
        mediaType = record.mediaType
        processorId = record.processorId
        processorRevision = record.processorRevision
        modelId = record.modelId
        createdAt = record.createdAt
        active = record.id == activeArtifactId
        selectable = record.scope == .segmentSet
    }
}

/// 一次處理 run 的 provenance。`manualOverride` 看得出這次是保留還是捨棄人工編修。
struct ProcessingRunDTO: Codable {
    var id: String
    var jobId: String?
    var sourceArtifactId: String
    var outputArtifactId: String?
    var recipe: String
    /// `preserve`（保留人工編修）或 `overwrite`（捨棄）
    var manualOverride: String
    var state: String
    var error: String?
    var createdAt: Date
    var finishedAt: Date?

    init(_ record: ProcessingRunRecord) {
        id = record.id
        jobId = record.jobId
        sourceArtifactId = record.sourceArtifactId
        outputArtifactId = record.outputArtifactId
        recipe = record.recipe
        manualOverride = record.manualOverride.rawValue
        state = record.state.rawValue
        error = record.error
        createdAt = record.createdAt
        finishedAt = record.finishedAt
    }
}

struct TextArtifactHistoryDTO: Codable {
    var transcriptId: String?
    var activeArtifactId: String?
    var artifacts: [TextArtifactDTO]
    var runs: [ProcessingRunDTO]
}

// MARK: - Routes

extension MilkTranscribeHTTPServer {

    /// 逐字稿處理歷程：app 早就有這個畫面，API 卻沒有——那會讓「API 與 app 行為必然
    /// 一致」的前提破功，外部 agent 也就沒有辦法還原被覆寫掉的人工編修。
    func registerArtifactRoutes(on server: HTTPServer) async {
        await add(server, "GET /v1/recordings/:id/text-artifacts") { [services] request in
            let id = try Self.param(request, "id")
            return Self.json(try await Self.history(services, recordingId: id))
        }

        /// 切換目前顯示的版本。這是 `manualOverride: "overwrite"` 之後救回人工編修的
        /// 唯一路徑：切回去之後文字與人工旗標會完全復原，下一次 `preserve` 的重跑
        /// 也會以它為基準保留人工列。
        await add(server, "PUT /v1/recordings/:id/text-artifacts/active") { [services] request in
            let id = try Self.param(request, "id")
            struct SelectDTO: Codable { var artifactId: String }
            let body = try await Self.decode(SelectDTO.self, from: request)
            let artifact = try await Self.requireSegmentSetArtifact(
                services, recordingId: id, artifactId: body.artifactId)
            try await services.selectTextArtifact(
                transcriptId: artifact.transcriptId, artifactId: artifact.id)
            return Self.json(try await Self.history(services, recordingId: id))
        }
    }

    private static func history(
        _ services: MilkTranscribeServices, recordingId: String
    ) async throws -> TextArtifactHistoryDTO {
        guard let recording = try await services.recordings.fetch(id: recordingId) else {
            throw APIError.notFound("錄音 \(recordingId)")
        }
        guard let transcriptId = recording.activeTranscriptId else {
            // 尚未轉錄不是錯誤，只是還沒有任何版本。
            return TextArtifactHistoryDTO(
                transcriptId: nil, activeArtifactId: nil, artifacts: [], runs: [])
        }
        let activeArtifactId = try await services.activeArtifactId(transcriptId: transcriptId)
        let artifacts = try await services.textArtifacts(transcriptId: transcriptId)
        let runs = try await services.processingRuns(transcriptId: transcriptId)
        return TextArtifactHistoryDTO(
            transcriptId: transcriptId,
            activeArtifactId: activeArtifactId,
            artifacts: artifacts.map { TextArtifactDTO($0, activeArtifactId: activeArtifactId) },
            runs: runs.map(ProcessingRunDTO.init))
    }
}
