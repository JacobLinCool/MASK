import Foundation
import MilkTranscribeData

public struct PostprocessJobPayload: Codable, Sendable, Equatable {
    public var chain: [String]
    public var sourceArtifactId: String?
    public var manualOverride: ManualOverridePolicy

    public init(
        chain: [String],
        sourceArtifactId: String?,
        manualOverride: ManualOverridePolicy = .preserve
    ) {
        self.chain = chain
        self.sourceArtifactId = sourceArtifactId
        self.manualOverride = manualOverride
    }

    private enum CodingKeys: String, CodingKey {
        case chain
        case sourceArtifactId
        case manualOverride
    }

    /// **必須自訂**：jobs 表會跨版本存活，升級前建立的 payload 沒有 `manualOverride` key。
    /// 用自動合成的 decoder 會直接解碼失敗，讓 `AppModel.retryAction` 從此回傳 nil，
    /// 重試按鈕靜默消失。
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.chain = try container.decode([String].self, forKey: .chain)
        self.sourceArtifactId = try container.decodeIfPresent(
            String.self, forKey: .sourceArtifactId)
        self.manualOverride =
            try container.decodeIfPresent(
                ManualOverridePolicy.self, forKey: .manualOverride) ?? .preserve
    }
}

public struct IdentifyJobPayload: Codable, Sendable, Equatable {
    public var manualOverride: ManualOverridePolicy

    public init(manualOverride: ManualOverridePolicy = .preserve) {
        self.manualOverride = manualOverride
    }

    private enum CodingKeys: String, CodingKey {
        case manualOverride
    }

    /// 同 `PostprocessJobPayload`：舊 payload（甚至是完全沒有 payload 的 job）
    /// 必須能解成 `.preserve`。
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.manualOverride =
            try container.decodeIfPresent(
                ManualOverridePolicy.self, forKey: .manualOverride) ?? .preserve
    }
}

/// 取消請求的處置結果。
///
/// 刻意不是 `Bool`：「已取消」與「已送出取消請求、還在收斂」對呼叫端的後續行為
/// 完全不同——前者可以立刻重新排程，後者不行。
public enum JobCancellationOutcome: String, Sendable, Codable, Equatable {
    /// 還在排隊 → 已從佇列移除，終態已經寫入 DB 且事件已發出。
    case canceled
    /// 正在執行 → 取消已送達執行中的 task；終態由該 task 自己收斂後寫入。
    case cancellationRequested
    /// 這個 job 已經在終態（done / failed / canceled），沒有東西可取消。
    case alreadyFinished
    /// 沒有這個 job。
    case notFound
}

/// Accepts jobs, assigns compute resources, and dispatches them to focused
/// pipeline collaborators. Pipeline implementation and persistence do not live
/// in this actor.
public actor JobOrchestrator {
    private struct PendingJob: Sendable {
        var jobId: String
        var recordingId: String
        var sourceURL: URL
        var options: TranscriptionOptions
        var chain: [String]
    }

    private struct RetranscribeJob: Sendable {
        var jobId: String
        var recordingId: String
        var options: TranscriptionOptions
        var chain: [String]
    }

    private struct PostprocessJob: Sendable {
        var jobId: String
        var recordingId: String
        var chain: [String]
        var sourceArtifactId: String?
        var manualOverride: ManualOverridePolicy
    }

    private struct IdentifyJob: Sendable {
        var jobId: String
        var recordingId: String
        var manualOverride: ManualOverridePolicy
    }

    private struct SummarizeJob: Sendable {
        var jobId: String
        var recordingId: String
        var template: SummaryTemplate
    }

    private enum WorkItem: Sendable {
        case transcribe(PendingJob)
        case retranscribe(RetranscribeJob)
        case postprocess(PostprocessJob)
        case identify(IdentifyJob)
        case summarize(SummarizeJob)

        var jobId: String {
            switch self {
            case .transcribe(let job): job.jobId
            case .retranscribe(let job): job.jobId
            case .postprocess(let job): job.jobId
            case .identify(let job): job.jobId
            case .summarize(let job): job.jobId
            }
        }
    }

    private let scheduler: JobScheduler<WorkItem>
    private let jobs: JobRepository
    private let recordings: RecordingRepository
    private let settings: SettingsRepository
    private let postProcess: PostProcessRegistry
    private let managedAudio: ManagedAudioStore
    private let lifecycle: JobLifecycle
    private let transcriptionJobs: TranscriptionJobPipeline
    private let identification: IdentificationPipeline
    private let postProcessing: PostProcessingPipeline
    private let summaryJobs: SummaryJobPipeline

    /// 執行中 job 的 task handle。key 與 scheduler 的 active 集合一一對應，
    /// 由 `releaseActive(id:)` 這唯一出口同步移除。
    ///
    /// 存在 orchestrator 而不是 `JobScheduler` 的關鍵理由：`Task { }` 在 actor 方法裡
    /// 建立時會繼承該 actor 的 isolation，所以「建立 Task」與「記錄 handle」之間
    /// **沒有任何 await**——不存在「已 active、但還沒有 handle」的可取消空窗。
    private var activeTasks: [String: Task<Void, Never>] = [:]
    /// 已經送出取消、但 task 還沒收斂完的 job。
    /// 用途有二：(a) UI 顯示「停止中」；(b) enqueue 去重時不得把垂死的 job 當成現行 job 回傳。
    private var cancellationRequested: Set<String> = []

    public init(
        database: AppDatabase,
        transcriptionBackend: any TranscriptionBackend,
        chunkPlanner: any ChunkPlanning = EnergyAwareChunkPlanner(),
        speakerEngine: (any SpeakerAttributionEngine)? = nil,
        summaryEngine: any SummaryEngine = FoundationModelSummaryEngine(),
        postProcess: PostProcessRegistry,
        dataDirectory: URL,
        bus: JobEventBus
    ) {
        let jobs = JobRepository(database)
        let recordings = RecordingRepository(database)
        let transcripts = TranscriptRepository(database)
        let artifacts = ArtifactRepository(database)
        let speakers = SpeakerRepository(database)
        let persons = PersonRepository(database)
        let summaries = SummaryRepository(database)
        let pipelineWrites = PipelineWriteRepository(database)
        let identity = IdentityService(database)
        let managedAudio = ManagedAudioStore(dataDirectory: dataDirectory)
        let lifecycle = JobLifecycle(jobs: jobs, bus: bus)
        let postProcessing = PostProcessingPipeline(
            registry: postProcess,
            recordings: recordings,
            transcripts: transcripts,
            artifacts: artifacts,
            summaryEngine: summaryEngine,
            lifecycle: lifecycle)
        let identification = IdentificationPipeline(
            engine: speakerEngine,
            managedAudio: managedAudio,
            recordings: recordings,
            transcripts: transcripts,
            speakers: speakers,
            pipelineWrites: pipelineWrites,
            identity: identity,
            lifecycle: lifecycle)

        self.scheduler = JobScheduler()
        self.jobs = jobs
        self.recordings = recordings
        self.settings = SettingsRepository(database)
        self.postProcess = postProcess
        self.managedAudio = managedAudio
        self.lifecycle = lifecycle
        self.identification = identification
        self.postProcessing = postProcessing
        self.summaryJobs = SummaryJobPipeline(
            recordings: recordings,
            transcripts: transcripts,
            artifacts: artifacts,
            speakers: speakers,
            persons: persons,
            summaries: summaries,
            summaryEngine: summaryEngine,
            postProcess: postProcess,
            lifecycle: lifecycle)
        self.transcriptionJobs = TranscriptionJobPipeline(
            backend: transcriptionBackend,
            chunkPlanner: chunkPlanner,
            managedAudio: managedAudio,
            preparer: AudioPreparer(dataDirectory: dataDirectory),
            recordings: recordings,
            transcripts: transcripts,
            pipelineWrites: pipelineWrites,
            hotwordBuilder: HotwordPromptBuilder(database: database),
            postProcessing: postProcessing,
            identification: identification,
            lifecycle: lifecycle)
    }

    /// Creates a recording and schedules file transcription.
    ///
    /// `chain == nil` resolves the configured default; an empty chain means no
    /// post-processing.
    public func enqueueTranscription(
        fileURL: URL,
        title: String? = nil,
        collectionId: String? = nil,
        options: TranscriptionOptions = TranscriptionOptions(),
        chain: [String]? = nil
    ) async throws -> (jobId: String, recordingId: String) {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            throw MilkTranscribeError.fileNotFound(fileURL.path)
        }
        let recording = RecordingRecord(
            title:
                title
                ?? fileURL.deletingPathExtension().lastPathComponent,
            sourceType: .file,
            originalFilePath: fileURL.path,
            collectionId: collectionId)
        try await recordings.insert(recording)

        let job = JobRecord(
            kind: .transcribeFile,
            recordingId: recording.id)
        try await jobs.insert(job)
        let resolvedChain = await resolveChain(chain)
        await scheduler.enqueue(
            id: job.id,
            value: .transcribe(
                PendingJob(
                    jobId: job.id,
                    recordingId: recording.id,
                    sourceURL: fileURL,
                    options: options,
                    chain: resolvedChain)),
            lane: transcriptionJobs.schedulingLane(
                chain: resolvedChain),
            serializationKey: recording.id)
        await dispatchReady()
        return (job.id, recording.id)
    }

    /// Re-runs the full transcription pipeline. Existing downstream state is
    /// reset only when the new transcript is ready to persist.
    ///
    /// - Important: 這條路徑**等同文字與語者兩層同時 overwrite，而且文字 lineage
    ///   一併銷毀**：`replaceTranscriptAndResetDownstream` 會刪掉整份 transcript，
    ///   cascade 掉整棵 `text_artifacts` 樹與全部 cluster，segment id 也全部重生。
    ///   因此這裡刻意**不接受** `manualOverride`——`.preserve` 在語義上無法定義，
    ///   加了參數只會做出一個永遠無效的承諾。
    public func enqueueRetranscribe(
        recordingId: String,
        options: TranscriptionOptions = TranscriptionOptions(),
        chain: [String]? = nil
    ) async throws -> String {
        let scheduled = await scheduler.snapshot()
        // 已送出取消、還在收斂的 job 仍然在 snapshot 裡；把它當成現行 job 回傳，
        // 使用者「取消後立刻重跑」會拿回那個垂死 job 的 id，然後看它變成 canceled。
        if let existing = scheduled.active.lazy.filter({
            !self.cancellationRequested.contains($0.id)
        }).compactMap({
            self.retranscriptionJobId(
                for: $0.value,
                recordingId: recordingId)
        }).first {
            return existing
        }
        if let existing = scheduled.queued.lazy.compactMap({
            self.retranscriptionJobId(
                for: $0.value,
                recordingId: recordingId)
        }).first {
            return existing
        }

        guard let recording = try await recordings.fetch(id: recordingId)
        else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId)")
        }
        let managedURL = managedAudio.audioURL(for: recordingId)
        let hasManagedAudio =
            FileManager.default.fileExists(atPath: managedURL.path)
        let hasOriginalAudio =
            recording.originalFilePath.map {
                FileManager.default.fileExists(atPath: $0)
            } ?? false
        guard hasManagedAudio || hasOriginalAudio else {
            throw MilkTranscribeError.fileNotFound(managedURL.path)
        }

        let job = JobRecord(
            kind: .retranscribe,
            recordingId: recordingId)
        try await jobs.insert(job)
        let resolvedChain = await resolveChain(chain)
        await scheduler.enqueue(
            id: job.id,
            value: .retranscribe(
                RetranscribeJob(
                    jobId: job.id,
                    recordingId: recordingId,
                    options: options,
                    chain: resolvedChain)),
            lane: transcriptionJobs.schedulingLane(
                chain: resolvedChain),
            serializationKey: recordingId)
        await dispatchReady()
        return job.id
    }

    /// `manualOverride` 預設 `.preserve` 是刻意的安全支點：所有既有呼叫端不改一行
    /// 就仍然正確，而未來忘記傳參數的呼叫端永遠倒向安全側。
    /// policy 會寫進 `JobRecord.payload`，重試才能重建同樣的意圖。
    public func enqueuePostprocess(
        recordingId: String,
        chain: [String],
        sourceArtifactId: String? = nil,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws -> String {
        guard let recording = try await recordings.fetch(id: recordingId)
        else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId)")
        }
        // 「還沒轉錄」是呼叫端改請求就能修好的前置條件（先去轉錄），不是引擎故障。
        // 用 engineReturnedNoResult 會被 ErrorResponder 映成 500 並記成伺服器錯誤。
        guard recording.activeTranscriptId != nil else {
            throw MilkTranscribeError.invalidInput("此錄音尚無轉錄結果")
        }

        let payload = PostprocessJobPayload(
            chain: chain,
            sourceArtifactId: sourceArtifactId,
            manualOverride: manualOverride)
        let payloadData = try JSONEncoder().encode(payload)
        let job = JobRecord(
            kind: .postprocess,
            recordingId: recordingId,
            payload: String(decoding: payloadData, as: UTF8.self))
        try await jobs.insert(job)
        await scheduler.enqueue(
            id: job.id,
            value: .postprocess(
                PostprocessJob(
                    jobId: job.id,
                    recordingId: recordingId,
                    chain: chain,
                    sourceArtifactId: sourceArtifactId,
                    manualOverride: manualOverride)),
            lane: .localCompute,
            serializationKey: recordingId)
        await dispatchReady()
        return job.id
    }

    /// `manualOverride: .overwrite` 會清掉這份錄音全部的人工語者結果，**不可還原**
    /// （語者層沒有版本歷程）。只能來自使用者明示且已在 UI 確認過的動作。
    public func enqueueIdentify(
        recordingId: String,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws -> String {
        guard identification.isAvailable else {
            throw MilkTranscribeError.engineReturnedNoResult
        }
        // 兩種前置條件的狀態碼不同，不可合併：「id 打錯」是 404、
        // 「錄音在但還沒轉錄」是 400。合併成 jobNotFound 會讓呼叫端分不出這兩件事。
        guard let recording = try await recordings.fetch(id: recordingId) else {
            throw MilkTranscribeError.notFound("錄音 \(recordingId)")
        }
        guard recording.activeTranscriptId != nil else {
            throw MilkTranscribeError.invalidInput("此錄音尚無轉錄結果")
        }
        let payloadData = try JSONEncoder().encode(
            IdentifyJobPayload(manualOverride: manualOverride))
        let job = JobRecord(
            kind: .identify,
            recordingId: recordingId,
            payload: String(decoding: payloadData, as: UTF8.self))
        try await jobs.insert(job)
        await scheduler.enqueue(
            id: job.id,
            value: .identify(
                IdentifyJob(
                    jobId: job.id,
                    recordingId: recordingId,
                    manualOverride: manualOverride)),
            lane: .localCompute,
            serializationKey: recordingId)
        await dispatchReady()
        return job.id
    }

    /// Duplicate requests for the same recording and template share one job.
    public func enqueueSummarize(
        recordingId: String,
        template: SummaryTemplate
    ) async throws -> String {
        let scheduled = await scheduler.snapshot()
        if let existing = scheduled.active.lazy.filter({
            !self.cancellationRequested.contains($0.id)
        }).compactMap({
            self.summaryJobId(
                for: $0.value,
                recordingId: recordingId,
                template: template)
        }).first {
            return existing
        }
        if let existing = scheduled.queued.lazy.compactMap({
            self.summaryJobId(
                for: $0.value,
                recordingId: recordingId,
                template: template)
        }).first {
            return existing
        }

        guard let recording = try await recordings.fetch(id: recordingId) else {
            throw MilkTranscribeError.notFound("錄音 \(recordingId)")
        }
        guard recording.activeTranscriptId != nil else {
            throw MilkTranscribeError.invalidInput("此錄音尚無可摘要的轉錄結果")
        }
        let job = JobRecord(
            kind: .summarize,
            recordingId: recordingId,
            payload: template.rawValue)
        try await jobs.insert(job)
        await scheduler.enqueue(
            id: job.id,
            value: .summarize(
                SummarizeJob(
                    jobId: job.id,
                    recordingId: recordingId,
                    template: template)),
            lane: .localCompute,
            serializationKey: recordingId)
        await dispatchReady()
        return job.id
    }

    /// Marks jobs left unfinished before this host session started as failed.
    ///
    /// The cutoff prevents a delayed startup task from killing work that was
    /// enqueued by the current App/UI or HTTP server.
    public func recoverInterruptedJobs(
        createdBefore sessionStartedAt: Date = Date()
    ) async {
        guard
            let stale = try? await jobs.unfinished(
                createdBefore: sessionStartedAt)
        else { return }
        let interruptionMessage = String(
            localized: "App 重新啟動時中斷，請重新執行")
        for job in stale {
            await lifecycle.terminate(
                jobId: job.id, .failed(message: interruptionMessage))
        }
    }

    /// 取消任務——排隊中與執行中都吃。
    ///
    /// 排隊中：先離開佇列（保證永遠不會被 dispatch），再寫終態。順序反過來會出現
    /// 「DB 說 canceled、scheduler 還是把它 dispatch 出去」，那是最糟的狀態；
    /// 照這個順序，最壞只是「已離開佇列、DB 還寫著 queued」的幽靈 row，
    /// 它永遠不會執行，下次開機由 `recoverInterruptedJobs` 收斂。
    ///
    /// 執行中：只送出 `Task.cancel()`；**終態一律由執行中的 task 自己寫**，
    /// 避免兩個寫入者打架造成 canceled → failed 的狀態跳動與重複的終態事件。
    @discardableResult
    public func cancel(jobId: String) async throws -> JobCancellationOutcome {
        if let task = activeTasks[jobId] {
            cancellationRequested.insert(jobId)
            task.cancel()
            return .cancellationRequested
        }
        if await scheduler.cancelQueued(id: jobId) {
            await lifecycle.terminate(jobId: jobId, .canceled)
            return .canceled
        }
        // 補救：上一步的 await 期間這個 job 可能剛好被 dispatch 出去。
        if let task = activeTasks[jobId] {
            cancellationRequested.insert(jobId)
            task.cancel()
            return .cancellationRequested
        }
        guard try await jobs.fetch(id: jobId) != nil else { return .notFound }
        // 非終態卻既不在佇列也不在 active＝上一輪 session 留下的孤兒 row。
        // 這裡刻意不改狀態——那是 recoverInterruptedJobs 的責任，在這裡改會與
        // 正在啟動的恢復流程打架。
        return .alreadyFinished
    }

    /// - Important: 不變式——回傳的 record 一定 `state.isTerminal == true`。
    ///   任何持久化故障下都不會 hang，也不會回傳一筆非終態的 record 騙呼叫端。
    public func waitUntilFinished(
        jobId: String
    ) async throws -> JobRecord {
        let stream = await lifecycle.bus.subscribe()
        if let job = try await jobs.fetch(id: jobId),
            job.state.isTerminal
        {
            return job
        }
        for await event in stream {
            guard event.concerns(jobId: jobId) else { continue }
            switch event {
            case .resync:
                if let job = try await jobs.fetch(id: jobId),
                    job.state.isTerminal
                {
                    return job
                }
            case .completed:
                return await reconcile(
                    jobId: jobId, expected: .done, message: nil)
            case .failed(_, let message):
                return await reconcile(
                    jobId: jobId, expected: .failed, message: message)
            case .stateChanged(_, let state, _) where state.isTerminal:
                return await reconcile(
                    jobId: jobId, expected: state, message: nil)
            case .stateChanged, .progress, .partialSegmentsReset,
                .partialSegments, .summaryToken:
                continue
            }
        }
        guard let job = try await jobs.fetch(id: jobId) else {
            throw MilkTranscribeError.jobNotFound(jobId)
        }
        return job
    }

    /// bus 說終態、DB 說 running 的分歧一律往 bus 的版本修：bus 是低延遲事實，
    /// DB 是持久事實，而 executor 的實際結果只有 bus 那一份。
    private func reconcile(
        jobId: String,
        expected: JobRecord.State,
        message: String?
    ) async -> JobRecord {
        if let job = try? await jobs.fetch(id: jobId), job.state.isTerminal {
            return job
        }
        try? await jobs.updateState(
            id: jobId, state: expected, error: message)
        if let job = try? await jobs.fetch(id: jobId), job.state.isTerminal {
            return job
        }
        var synthesized =
            (try? await jobs.fetch(id: jobId))
            ?? JobRecord(id: jobId, kind: .postprocess)
        synthesized.state = expected
        synthesized.error =
            message ?? String(localized: "任務狀態寫入失敗")
        synthesized.finishedAt = Date()
        return synthesized
    }

    // MARK: - Dispatch

    private func dispatchReady() async {
        let ready = await scheduler.dequeueReady()
        for scheduled in ready {
            let task = Task { [weak self] in
                await self?.execute(scheduled)
                await self?.releaseActive(id: scheduled.id)
                await self?.dispatchReady()
            }
            // ⚠️ 這一行與上面的 Task{} 之間不得插入任何 await：只要有 suspension，
            // 就會出現「已 active 但沒有 handle」的空窗，此時的 cancel 會靜默失效。
            activeTasks[scheduled.id] = task
        }
    }

    /// active 狀態的唯一出口：handle、取消旗標、scheduler 佔用一起放掉。
    ///
    /// **取消路徑絕對不可以呼叫 `finishActive`**——lane 必須一路佔用到 task 真的
    /// 收斂完，否則新 job 會在舊 job 還握著 GPU 狀態、還可能寫 DB 時搶進同一條 lane。
    private func releaseActive(id: String) async {
        activeTasks[id] = nil
        cancellationRequested.remove(id)
        await scheduler.finishActive(id: id)
    }

    /// 內部保證寫入終態，不再往外 throw。
    private func execute(_ scheduled: ScheduledJob<WorkItem>) async {
        let lifecycle = self.lifecycle
        let transcriptionJobs = self.transcriptionJobs
        let identification = self.identification
        let postProcessing = self.postProcessing
        let summaryJobs = self.summaryJobs

        do {
            switch scheduled.value {
            case .transcribe(let job):
                try await transcriptionJobs.executeNew(
                    jobId: job.jobId,
                    recordingId: job.recordingId,
                    sourceURL: job.sourceURL,
                    options: job.options,
                    chain: job.chain)
            case .retranscribe(let job):
                try await transcriptionJobs
                    .executeRetranscription(
                        jobId: job.jobId,
                        recordingId: job.recordingId,
                        options: job.options,
                        chain: job.chain)
            case .postprocess(let job):
                try await postProcessing.execute(
                    jobId: job.jobId,
                    recordingId: job.recordingId,
                    chain: job.chain,
                    sourceArtifactId: job.sourceArtifactId,
                    manualOverride: job.manualOverride)
            case .identify(let job):
                try await identification.executeStandalone(
                    jobId: job.jobId,
                    recordingId: job.recordingId,
                    manualOverride: job.manualOverride)
            case .summarize(let job):
                // 本地大模型不能留在記憶體：成功與失敗兩條路徑都要釋放。
                // 這裡刻意不自己吞掉錯誤——錯誤要交給下面的統一分類，否則取消
                // summarize 會被記成 failed 且訊息是字面的 CancellationError()。
                do {
                    try await summaryJobs.execute(
                        jobId: job.jobId,
                        recordingId: job.recordingId,
                        template: job.template)
                } catch {
                    await summaryJobs.releaseResources()
                    throw error
                }
                await summaryJobs.releaseResources()
            }
        } catch {
            // 分類一律用 Task.isCancelled，**禁止**用 `catch is CancellationError`：
            // ChunkTranscriptionPipeline 會把 URLError.cancelled 也翻成 CancellationError，
            // 用型別分類會把「伺服器切斷連線」誤報成「使用者取消」。
            // `Task {}` 不繼承外層 cancellation，所以這裡的 isCancelled 只可能來自
            // 我們自己的 task.cancel()。
            if Task.isCancelled {
                await lifecycle.terminate(
                    jobId: scheduled.value.jobId, .canceled)
            } else {
                await lifecycle.terminate(
                    jobId: scheduled.value.jobId,
                    .failed(message: JobLifecycle.describe(error)))
            }
        }
        // 成功路徑不分類：body 沒 throw 就代表 pipeline 已經自己呼叫過
        // lifecycle.complete，即使此時 Task.isCancelled 為真（取消晚了一步）
        // 也不得把 .done 覆寫成 .canceled。
    }

    private func resolveChain(_ chain: [String]?) async -> [String] {
        guard let chain else {
            let raw = try? await settings.get(
                SettingsRepository.Key.postprocessDefaultChain)
            return postProcess.parseChain(raw ?? nil)
        }
        return chain
    }

    private func retranscriptionJobId(
        for item: WorkItem,
        recordingId: String
    ) -> String? {
        guard case .retranscribe(let job) = item,
            job.recordingId == recordingId
        else {
            return nil
        }
        return job.jobId
    }

    private func summaryJobId(
        for item: WorkItem,
        recordingId: String,
        template: SummaryTemplate
    ) -> String? {
        guard case .summarize(let job) = item,
            job.recordingId == recordingId,
            job.template == template
        else {
            return nil
        }
        return job.jobId
    }
}
