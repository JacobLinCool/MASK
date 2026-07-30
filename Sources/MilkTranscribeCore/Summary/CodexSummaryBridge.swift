import Foundation
import MilkTranscribeData

/// 摘要生成路徑。`local` 完全在本機跑 MLX；`codex` 把逐字稿交給 Codex 任務處理。
public enum SummaryProvider: String, Sendable, Codable, CaseIterable, Identifiable {
    case local
    case codex

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .local: return String(localized: "內建 MLX 模型")
        case .codex: return "Codex"
        }
    }
}

/// Codex 讀取的不可變摘要工作快照。逐字稿在建立工作時凍結，避免生成途中編修造成誤判。
public struct CodexSummaryContext: Codable, Sendable, Equatable {
    public var jobId: String
    public var recordingTitle: String
    public var template: String
    public var templateName: String
    public var instructions: String
    public var sourceArtifactId: String
    public var transcript: [String]
}

public struct CodexSummaryLaunch: Sendable, Equatable {
    public let jobId: String
    public let capabilityToken: String

    public init(jobId: String, capabilityToken: String) {
        self.jobId = jobId
        self.capabilityToken = capabilityToken
    }

    /// 官方 Codex deep link：開新任務並預填 prompt；Codex 會讓使用者確認後送出。
    public func deepLink(baseURL: URL) -> URL? {
        let root = baseURL.appendingPathComponent("v1/codex/summary-jobs/\(jobId)")
        let contextURL = root.appendingPathComponent("context").absoluteString
        let progressURL = root.appendingPathComponent("progress").absoluteString
        let completeURL = root.appendingPathComponent("complete").absoluteString
        let failURL = root.appendingPathComponent("fail").absoluteString
        let prompt = """
            你正在替 MILK Transcribe 完成一個本機會議摘要工作。不要修改 repository，也不要讀取工作以外的檔案。

            所有資料與 callback 都只在 localhost。每個請求都必須帶：
            Authorization: Bearer \(capabilityToken)

            1. GET \(contextURL) 取得錄音標題、摘要格式要求，以及已包含人物名稱的逐字稿。
            2. 工作過程中 POST \(progressURL)，JSON 格式：
               {"fraction": 0.15 到 0.90, "detail": "簡短、可顯示給使用者的目前步驟"}
               至少回報：讀取逐字稿、整理大綱、比較不同發言者、撰寫最終內容。不要回傳隱藏推理或 chain-of-thought。
            3. 嚴格依 context.instructions 產生正體中文 Markdown；只能根據逐字稿，不得虛構。
            4. POST \(completeURL)，JSON 格式：{"content": "完整 Markdown"}。
            5. 若無法完成，POST \(failURL)，JSON 格式：{"message": "可採取行動的失敗原因"}。

            請直接使用終端工具呼叫這些 HTTP endpoints，完成 callback 後再簡短告知使用者已回傳 MILK Transcribe。
            """

        var components = URLComponents()
        components.scheme = "codex"
        components.host = "threads"
        components.path = "/new"
        components.queryItems = [URLQueryItem(name: "prompt", value: prompt)]
        return components.url
    }
}

public struct CodexSummaryProgress: Codable, Sendable, Equatable {
    public var fraction: Double
    public var detail: String

    public init(fraction: Double, detail: String) {
        self.fraction = fraction
        self.detail = detail
    }
}

public struct CodexSummaryCompletion: Codable, Sendable, Equatable {
    public var content: String

    public init(content: String) {
        self.content = content
    }
}

public struct CodexSummaryFailure: Codable, Sendable, Equatable {
    public var message: String

    public init(message: String) {
        self.message = message
    }
}

public enum CodexSummaryBridgeError: Error, LocalizedError, Sendable, Equatable {
    case unauthorized
    case sessionNotFound(String)
    case invalidContent(String)

    public var errorDescription: String? {
        switch self {
        case .unauthorized:
            return "Codex 摘要 capability token 無效"
        case .sessionNotFound(let jobId):
            return "找不到 Codex 摘要工作 \(jobId)"
        case .invalidContent(let message):
            return message
        }
    }
}

/// 外部 Codex 摘要工作的 domain coordinator。
/// UI 與 HTTP handler 共用同一個 instance；一次性 token 只存在記憶體，工作完成後立即失效。
public actor CodexSummaryBridge {
    private struct Session: Sendable {
        var launch: CodexSummaryLaunch
        var recordingId: String
        var template: SummaryTemplate
        var transcriptId: String
        var sourceArtifactId: String
        var processingRunId: String
        var processingStepId: String
        var transcriptFingerprint: String
        var context: CodexSummaryContext
    }

    private let recordings: RecordingRepository
    private let transcripts: TranscriptRepository
    private let artifacts: ArtifactRepository
    private let jobs: JobRepository
    private let speakers: SpeakerRepository
    private let persons: PersonRepository
    private let summaries: SummaryRepository
    private let bus: JobEventBus
    private let postProcess: PostProcessRegistry
    private var sessions: [String: Session] = [:]

    public init(
        database: AppDatabase,
        bus: JobEventBus,
        postProcess: PostProcessRegistry
    ) {
        recordings = RecordingRepository(database)
        transcripts = TranscriptRepository(database)
        artifacts = ArtifactRepository(database)
        jobs = JobRepository(database)
        speakers = SpeakerRepository(database)
        persons = PersonRepository(database)
        summaries = SummaryRepository(database)
        self.bus = bus
        self.postProcess = postProcess
    }

    /// 建立工作與不可變 context。同錄音、同模板的進行中工作會重用，不會重複開任務。
    public func start(
        recordingId: String, template: SummaryTemplate
    ) async throws -> CodexSummaryLaunch {
        if let existing = sessions.values.first(where: {
            $0.recordingId == recordingId && $0.template == template
        }) {
            return existing.launch
        }

        guard let recording = try await recordings.fetch(id: recordingId),
            let transcriptId = recording.activeTranscriptId,
            let snapshot = try await transcripts.activeSnapshot(
                transcriptId: transcriptId),
            let sourceArtifactId = snapshot.transcript.activeArtifactId
        else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId) 或其轉錄")
        }
        let segments = snapshot.segments
        guard !segments.isEmpty else { throw MilkTranscribeError.engineReturnedNoResult }

        var speakerNames: [String: String] = [:]
        for cluster in try await speakers.clusters(recordingId: recordingId) {
            if let personId = cluster.personId,
                cluster.assignmentMethod != .suggested,
                let person = try await persons.fetch(id: personId)
            {
                speakerNames[cluster.id] = person.name
            } else {
                speakerNames[cluster.id] = cluster.effectiveLabel
            }
        }

        let job = JobRecord(
            kind: .summarize,
            recordingId: recordingId,
            state: .postprocessing,
            stage: String(localized: "等待你在 Codex 按下送出…"),
            progress: 0.05,
            payload: template.rawValue,
            startedAt: Date())
        let launch = CodexSummaryLaunch(
            jobId: job.id, capabilityToken: UUID().uuidString)
        let context = CodexSummaryContext(
            jobId: job.id,
            recordingTitle: recording.title,
            template: template.rawValue,
            templateName: template.displayName,
            instructions: template.reduceInstructions,
            sourceArtifactId: sourceArtifactId,
            transcript: Summarizer.transcriptLines(
                segments: segments, speakerNames: speakerNames))

        try await jobs.insert(job)
        let run: ProcessingRunRecord
        do {
            run = try await artifacts.beginRun(
                transcriptId: transcriptId,
                jobId: job.id,
                sourceArtifactId: sourceArtifactId,
                recipe: #"{"operation":"summary","provider":"codex","template":"\#(template.rawValue)"}"#)
        } catch {
            try await jobs.updateState(
                id: job.id, state: .failed, error: error.localizedDescription)
            await bus.publish(
                .failed(jobId: job.id, message: error.localizedDescription))
            throw error
        }
        let step: ProcessingStepRunRecord
        do {
            step = try await artifacts.beginStep(
                runId: run.id,
                ordinal: 0,
                processorId: "codex.summary",
                processorRevision: "1",
                executionMode: .codex,
                config: template.rawValue,
                inputArtifactId: sourceArtifactId)
        } catch {
            try await artifacts.failRun(
                id: run.id, error: error.localizedDescription)
            try await jobs.updateState(
                id: job.id, state: .failed, error: error.localizedDescription)
            await bus.publish(
                .failed(jobId: job.id, message: error.localizedDescription))
            throw error
        }
        let session = Session(
            launch: launch,
            recordingId: recordingId,
            template: template,
            transcriptId: transcriptId,
            sourceArtifactId: sourceArtifactId,
            processingRunId: run.id,
            processingStepId: step.id,
            transcriptFingerprint: Summarizer.fingerprint(
                transcriptId: transcriptId, segments: segments),
            context: context)
        sessions[job.id] = session
        await bus.publish(
            .stateChanged(jobId: job.id, state: .postprocessing, stage: job.stage))
        await bus.publish(
            .progress(jobId: job.id, fraction: job.progress, detail: job.stage))
        return launch
    }

    public func context(jobId: String, token: String) throws -> CodexSummaryContext {
        try authorizedSession(jobId: jobId, token: token).context
    }

    public func reportProgress(
        jobId: String, token: String, update: CodexSummaryProgress
    ) async throws {
        _ = try authorizedSession(jobId: jobId, token: token)
        let fraction = min(max(update.fraction, 0.05), 0.95)
        let detail = String(update.detail.prefix(240))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !detail.isEmpty else {
            throw CodexSummaryBridgeError.invalidContent("progress detail 不可為空")
        }
        try await jobs.updateState(
            id: jobId, state: .postprocessing, stage: detail, progress: fraction)
        await bus.publish(.progress(jobId: jobId, fraction: fraction, detail: detail))
    }

    public func complete(
        jobId: String, token: String, completion: CodexSummaryCompletion
    ) async throws {
        let session = try authorizedSession(jobId: jobId, token: token)
        let content = completion.content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty else {
            throw CodexSummaryBridgeError.invalidContent("摘要內容不可為空")
        }

        do {
            let normalized = try await postProcess.apply(
                postProcess.steps(for: ["opencc_s2twp"]), to: content)
            let artifact = try await artifacts.completeDocumentStep(
                stepId: session.processingStepId,
                kind: .summary,
                label: "\(session.template.displayName)（Codex）",
                language: "zh-Hant-TW",
                content: normalized)
            try await summaries.upsert(
                SummaryRecord(
                    recordingId: session.recordingId,
                    template: session.template.rawValue,
                    content: normalized,
                    engine: "Codex",
                    transcriptFingerprint: session.transcriptFingerprint))
            try await artifacts.completeRun(
                id: session.processingRunId,
                outputArtifactId: artifact.id,
                activate: false)
            try await jobs.updateState(id: jobId, state: .done, progress: 1.0)
        } catch {
            let processingError = error
            sessions[jobId] = nil
            try await artifacts.failStep(
                id: session.processingStepId,
                error: processingError.localizedDescription)
            try await artifacts.failRun(
                id: session.processingRunId,
                error: processingError.localizedDescription)
            try await jobs.updateState(
                id: jobId,
                state: .failed,
                error: processingError.localizedDescription)
            await bus.publish(
                .failed(
                    jobId: jobId,
                    message: processingError.localizedDescription))
            throw processingError
        }
        sessions[jobId] = nil
        await bus.publish(.stateChanged(jobId: jobId, state: .done, stage: nil))
        await bus.publish(
            .completed(
                jobId: jobId,
                recordingId: session.recordingId,
                transcriptId: session.transcriptId))
    }

    public func fail(
        jobId: String, token: String, failure: CodexSummaryFailure
    ) async throws {
        let session = try authorizedSession(jobId: jobId, token: token)
        let message = String(failure.message.prefix(500))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !message.isEmpty else {
            throw CodexSummaryBridgeError.invalidContent("失敗原因不可為空")
        }
        try await jobs.updateState(id: jobId, state: .failed, error: message)
        try await artifacts.failStep(id: session.processingStepId, error: message)
        try await artifacts.failRun(id: session.processingRunId, error: message)
        sessions[jobId] = nil
        await bus.publish(.failed(jobId: jobId, message: message))
    }

    private func authorizedSession(jobId: String, token: String) throws -> Session {
        guard let session = sessions[jobId] else {
            throw CodexSummaryBridgeError.sessionNotFound(jobId)
        }
        guard session.launch.capabilityToken.utf8.elementsEqual(token.utf8) else {
            throw CodexSummaryBridgeError.unauthorized
        }
        return session
    }
}
