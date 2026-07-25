import Foundation
import MaskData

/// 任務協調器：序列化執行轉錄 pipeline（GPU 記憶體只夠一件事）。
/// 狀態機（M1）：queued → decoding → transcribing → done / failed
public actor JobOrchestrator {
    private let engine: any TranscriptionEngine
    private let speakerEngine: (any SpeakerAttributionEngine)?
    private let preparer: AudioPreparer
    private let bus: JobEventBus
    private let jobs: JobRepository
    private let recordings: RecordingRepository
    private let transcripts: TranscriptRepository
    private let speakers: SpeakerRepository
    private let identity: IdentityService
    private let persons: PersonRepository
    private let summaries: SummaryRepository
    private let summaryEngine: any SummaryEngine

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
    }

    private struct IdentifyJob: Sendable {
        var jobId: String
        var recordingId: String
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
            case .transcribe(let job): return job.jobId
            case .retranscribe(let job): return job.jobId
            case .postprocess(let job): return job.jobId
            case .identify(let job): return job.jobId
            case .summarize(let job): return job.jobId
            }
        }
    }

    private var queue: [WorkItem] = []
    private var isProcessing = false
    private var activeItem: WorkItem?
    private let settings: SettingsRepository
    private let hotwordBuilder: HotwordPromptBuilder

    /// 重跑辨識時，新分群併回人工 cluster 的最低 cosine（同錄音同語者 ~0.99、
    /// 同麥克風不同人 ~0.48——兩側 margin 都很大）。
    static let manualAbsorbThreshold = 0.8

    public init(
        database: AppDatabase,
        engine: any TranscriptionEngine,
        speakerEngine: (any SpeakerAttributionEngine)? = nil,
        summaryEngine: any SummaryEngine = FoundationModelSummaryEngine(),
        dataDirectory: URL,
        bus: JobEventBus
    ) {
        self.engine = engine
        self.speakerEngine = speakerEngine
        self.summaryEngine = summaryEngine
        self.persons = PersonRepository(database)
        self.summaries = SummaryRepository(database)
        self.preparer = AudioPreparer(dataDirectory: dataDirectory)
        self.bus = bus
        self.jobs = JobRepository(database)
        self.recordings = RecordingRepository(database)
        self.transcripts = TranscriptRepository(database)
        self.speakers = SpeakerRepository(database)
        self.identity = IdentityService(database)
        self.settings = SettingsRepository(database)
        self.hotwordBuilder = HotwordPromptBuilder(database: database)
    }

    /// 建立錄音與任務並排入佇列。回傳後任務即在背景執行。
    /// - Parameter chain: 後處理 chain。nil＝settings 的預設（未設則 registry 預設）；[]＝跳過。
    public func enqueueTranscription(
        fileURL: URL,
        title: String? = nil,
        collectionId: String? = nil,
        options: TranscriptionOptions = TranscriptionOptions(),
        chain: [String]? = nil
    ) async throws -> (jobId: String, recordingId: String) {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            throw MaskError.fileNotFound(fileURL.path)
        }
        let recording = RecordingRecord(
            title: title ?? fileURL.deletingPathExtension().lastPathComponent,
            sourceType: .file,
            originalFilePath: fileURL.path,
            collectionId: collectionId
        )
        try await recordings.insert(recording)

        let job = JobRecord(kind: .transcribeFile, recordingId: recording.id)
        try await jobs.insert(job)

        let resolvedChain: [String]
        if let chain {
            resolvedChain = chain
        } else {
            let raw = try? await settings.get(SettingsRepository.Key.postprocessDefaultChain)
            resolvedChain = PostProcessRegistry.parseChain(raw ?? nil)
        }

        queue.append(
            .transcribe(
                PendingJob(
                    jobId: job.id, recordingId: recording.id,
                    sourceURL: fileURL, options: options, chain: resolvedChain
                )))
        processNextIfIdle()
        return (job.id, recording.id)
    }

    /// 重新轉錄既有錄音——pipeline 從頭重跑。
    /// 新逐字稿產出時會重置全部下游：舊 transcripts（含人工編修文字、cascade 連帶
    /// segments 與 embeddings）與全部語者 cluster（含人工指派）都會清掉重建；
    /// 人物與 voiceprints 是跨錄音知識，保留——新 cluster 會自動再比對回來。
    /// 同錄音已有排隊／執行中的重新轉錄時回傳既有任務。
    public func enqueueRetranscribe(
        recordingId: String,
        options: TranscriptionOptions = TranscriptionOptions(),
        chain: [String]? = nil
    ) async throws -> String {
        func matches(_ item: WorkItem?) -> String? {
            if case .retranscribe(let job) = item, job.recordingId == recordingId {
                return job.jobId
            }
            return nil
        }
        if let existing = matches(activeItem) { return existing }
        for item in queue {
            if let existing = matches(item) { return existing }
        }

        guard let recording = try await recordings.fetch(id: recordingId) else {
            throw MaskError.jobNotFound("錄音 \(recordingId)")
        }
        let hasAudio = [recording.storedAudioPath, recording.originalFilePath]
            .compactMap { $0 }
            .contains { FileManager.default.fileExists(atPath: $0) }
        guard hasAudio else {
            throw MaskError.fileNotFound(
                recording.storedAudioPath ?? recording.originalFilePath ?? recordingId)
        }

        let resolvedChain: [String]
        if let chain {
            resolvedChain = chain
        } else {
            let raw = try? await settings.get(SettingsRepository.Key.postprocessDefaultChain)
            resolvedChain = PostProcessRegistry.parseChain(raw ?? nil)
        }

        let job = JobRecord(kind: .retranscribe, recordingId: recordingId)
        try await jobs.insert(job)
        queue.append(
            .retranscribe(
                RetranscribeJob(
                    jobId: job.id, recordingId: recordingId,
                    options: options, chain: resolvedChain)))
        processNextIfIdle()
        return job.id
    }

    /// 對既有錄音的 active transcript 重跑後處理 chain。
    public func enqueuePostprocess(
        recordingId: String,
        chain: [String]
    ) async throws -> String {
        guard let recording = try await recordings.fetch(id: recordingId) else {
            throw MaskError.jobNotFound("錄音 \(recordingId)")
        }
        guard recording.activeTranscriptId != nil else {
            throw MaskError.engineReturnedNoResult
        }
        let job = JobRecord(kind: .postprocess, recordingId: recordingId)
        try await jobs.insert(job)
        queue.append(
            .postprocess(
                PostprocessJob(jobId: job.id, recordingId: recordingId, chain: chain)))
        processNextIfIdle()
        return job.id
    }

    /// 重跑完整離線 diarization 與 voiceprint 抽取；人工修正保留。
    public func enqueueIdentify(recordingId: String) async throws -> String {
        guard speakerEngine != nil else {
            throw MaskError.engineReturnedNoResult
        }
        guard let recording = try await recordings.fetch(id: recordingId),
            recording.activeTranscriptId != nil
        else {
            throw MaskError.jobNotFound("錄音 \(recordingId) 或其轉錄")
        }
        let job = JobRecord(kind: .identify, recordingId: recordingId)
        try await jobs.insert(job)
        queue.append(.identify(IdentifyJob(jobId: job.id, recordingId: recordingId)))
        processNextIfIdle()
        return job.id
    }

    /// 生成摘要（按需；重新生成即覆蓋）。
    /// 同（錄音, 模板）已在排隊或執行中就回傳既有任務——重複按「生成」不疊加。
    public func enqueueSummarize(
        recordingId: String, template: SummaryTemplate
    ) async throws -> String {
        func matches(_ item: WorkItem?) -> String? {
            if case .summarize(let job) = item,
                job.recordingId == recordingId, job.template == template
            {
                return job.jobId
            }
            return nil
        }
        if let existing = matches(activeItem) { return existing }
        for item in queue {
            if let existing = matches(item) { return existing }
        }

        guard let recording = try await recordings.fetch(id: recordingId),
            recording.activeTranscriptId != nil
        else {
            throw MaskError.jobNotFound("錄音 \(recordingId) 或其轉錄")
        }
        let job = JobRecord(
            kind: .summarize, recordingId: recordingId, payload: template.rawValue)
        try await jobs.insert(job)
        queue.append(
            .summarize(
                SummarizeJob(jobId: job.id, recordingId: recordingId, template: template)))
        processNextIfIdle()
        return job.id
    }

    /// 啟動時收拾上一個 session 留下的未完成任務（否則永遠顯示進行中）。
    /// 只在長駐 host（App／serve）啟動時呼叫；一次性 CLI 不呼叫，
    /// 避免與同一個 DB 上正在跑的 App 互相誤殺。
    public func recoverInterruptedJobs() async {
        guard let stale = try? await jobs.unfinished() else { return }
        let interruptionMessage = String(localized: "App 重新啟動時中斷，請重新執行")
        for job in stale {
            try? await jobs.updateState(
                id: job.id, state: .failed, error: interruptionMessage)
            await bus.publish(
                .failed(jobId: job.id, message: interruptionMessage))
        }
    }

    /// 取消排隊中的任務（執行中的任務 M2 尚不支援中斷）。
    /// - Returns: true 表示成功從佇列移除。
    public func cancelQueued(jobId: String) async throws -> Bool {
        guard let index = queue.firstIndex(where: { $0.jobId == jobId }) else {
            return false
        }
        queue.remove(at: index)
        // fallthrough 到下方共用處理
        try await jobs.updateState(id: jobId, state: .canceled)
        await bus.publish(.stateChanged(jobId: jobId, state: .canceled, stage: nil))
        return true
    }

    /// 等待指定 job 結束（CLI 用）。回傳最終 JobRecord。
    public func waitUntilFinished(jobId: String) async throws -> JobRecord {
        let stream = await bus.subscribe()
        // 先檢查一次，避免訂閱前已結束
        if let job = try await jobs.fetch(id: jobId), job.state.isTerminal {
            return job
        }
        for await event in stream {
            guard event.jobId == jobId else { continue }
            switch event {
            case .completed, .failed:
                if let job = try await jobs.fetch(id: jobId) { return job }
            default:
                continue
            }
        }
        guard let job = try await jobs.fetch(id: jobId) else {
            throw MaskError.jobNotFound(jobId)
        }
        return job
    }

    // MARK: - 佇列處理

    private func processNextIfIdle() {
        guard !isProcessing, !queue.isEmpty else { return }
        isProcessing = true
        let next = queue.removeFirst()
        activeItem = next
        Task {
            switch next {
            case .transcribe(let pending):
                await self.run(pending)
            case .retranscribe(let job):
                await self.runRetranscribe(job)
            case .postprocess(let job):
                await self.runPostprocess(job)
            case .identify(let job):
                await self.runIdentify(job)
            case .summarize(let job):
                await self.runSummarize(job)
            }
            self.didFinishProcessing()
        }
    }

    private func didFinishProcessing() {
        isProcessing = false
        activeItem = nil
        processNextIfIdle()
    }

    private func run(_ pending: PendingJob) async {
        do {
            // decoding
            try await transition(pending.jobId, to: .decoding, progress: 0)
            let prepared = try await prepareAudio(
                source: pending.sourceURL, recordingId: pending.recordingId)
            let recording = try? await recordings.fetch(id: pending.recordingId)
            let options = await applyingHotwords(
                to: pending.options, collectionId: recording?.collectionId)
            try await transcribeAndFinish(
                jobId: pending.jobId,
                recordingId: pending.recordingId,
                wavURL: prepared.wavURL,
                durationSeconds: prepared.durationSeconds,
                options: options,
                chain: pending.chain,
                resetDownstreamBeforePersist: false
            )
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            try? await jobs.updateState(id: pending.jobId, state: .failed, error: message)
            await bus.publish(.failed(jobId: pending.jobId, message: message))
        }
    }

    /// 重新轉錄：優先用既有音訊副本（已是 16k mono wav）；副本遺失才從原始檔重新解碼。
    private func runRetranscribe(_ job: RetranscribeJob) async {
        do {
            guard let recording = try await recordings.fetch(id: job.recordingId) else {
                throw MaskError.jobNotFound("錄音 \(job.recordingId)")
            }

            let wavURL: URL
            let durationSeconds: Double
            if let stored = recording.storedAudioPath,
                FileManager.default.fileExists(atPath: stored)
            {
                wavURL = URL(fileURLWithPath: stored)
                durationSeconds = recording.durationSeconds
            } else if let original = recording.originalFilePath,
                FileManager.default.fileExists(atPath: original)
            {
                try await transition(job.jobId, to: .decoding, progress: 0)
                let prepared = try await prepareAudio(
                    source: URL(fileURLWithPath: original), recordingId: job.recordingId)
                wavURL = prepared.wavURL
                durationSeconds = prepared.durationSeconds
            } else {
                throw MaskError.fileNotFound(
                    recording.storedAudioPath ?? recording.originalFilePath ?? job.recordingId)
            }

            let options = await applyingHotwords(
                to: job.options, collectionId: recording.collectionId)
            try await transcribeAndFinish(
                jobId: job.jobId,
                recordingId: job.recordingId,
                wavURL: wavURL,
                durationSeconds: durationSeconds,
                options: options,
                chain: job.chain,
                resetDownstreamBeforePersist: true
            )
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            try? await jobs.updateState(id: job.jobId, state: .failed, error: message)
            await bus.publish(.failed(jobId: job.jobId, message: message))
        }
    }

    /// 解碼並落地音訊副本＋peaks，回寫 recording 的路徑與時長。
    private func prepareAudio(source: URL, recordingId: String) async throws -> PreparedAudio {
        let preparer = self.preparer
        let prepared = try await Task.detached(priority: .userInitiated) {
            try preparer.prepare(source: source, recordingId: recordingId)
        }.value
        if var recording = try await recordings.fetch(id: recordingId) {
            recording.storedAudioPath = prepared.wavURL.path
            recording.peaksPath = prepared.peaksURL.path
            recording.durationSeconds = prepared.durationSeconds
            try await recordings.update(recording)
        }
        return prepared
    }

    /// 轉錄共用尾段：引擎串流 → 落地 transcript → 語者辨識 → 後處理 → done。
    /// - Parameter resetDownstreamBeforePersist: 重新轉錄時為 true——新結果落地前
    ///   刪除舊 transcripts（cascade segments＋embeddings）與全部 cluster（含人工）；
    ///   pipeline 上游失效，下游一律重置（人物與 voiceprints 保留）。
    ///   放在轉錄成功「之後」才重置，轉錄中途失敗不會弄丟既有資料。
    /// Fills `options.prompt` with the scene's assembled hotword prompt, unless a prompt was
    /// already set explicitly. Best-effort: any failure leaves options untouched so hotwords
    /// never block transcription. A `nil` collectionId resolves to the default scene.
    private func applyingHotwords(
        to options: TranscriptionOptions, collectionId: String?
    ) async -> TranscriptionOptions {
        guard options.prompt == nil else { return options }
        let assembled = (try? await hotwordBuilder.prompt(forCollection: collectionId)).flatMap { $0 }
        guard let prompt = assembled else { return options }
        var updated = options
        updated.prompt = prompt
        return updated
    }

    private func transcribeAndFinish(
        jobId: String,
        recordingId: String,
        wavURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions,
        chain: [String],
        resetDownstreamBeforePersist: Bool
    ) async throws {
        // transcribing（進度映射 0.05 → 0.95）
        try await transition(jobId, to: .transcribing, progress: 0.05)
        var result: TranscriptionResult?
        var lastDBWrite = ContinuousClock.now
        // chain 中的快速步驟（簡轉繁等）即時套用在逐段顯示上
        let streamingSteps = PostProcessRegistry.streamingSteps(for: chain)

        for try await event in engine.transcribe(
            audioURL: wavURL,
            durationSeconds: durationSeconds,
            options: options
        ) {
            switch event {
            case .progress(let fraction, let detail):
                let overall = 0.05 + fraction * 0.65
                await bus.publish(
                    .progress(jobId: jobId, fraction: overall, detail: detail))
                if ContinuousClock.now - lastDBWrite > .milliseconds(500) {
                    try? await jobs.updateProgress(id: jobId, progress: overall)
                    lastDBWrite = ContinuousClock.now
                }
            case .partial(let segments):
                var display = segments
                if !streamingSteps.isEmpty {
                    for index in display.indices {
                        display[index].text = await PostProcessRegistry.apply(
                            streamingSteps, to: display[index].text)
                    }
                }
                await bus.publish(
                    .partialSegments(jobId: jobId, segments: display))
            case .finished(let final):
                result = final
            }
        }
        guard let result else { throw MaskError.engineReturnedNoResult }

        if resetDownstreamBeforePersist {
            try await transcripts.deleteAll(recordingId: recordingId)
            try await speakers.deleteAllClusters(recordingId: recordingId)
        }

        // 落地 transcript + segments
        let transcript = TranscriptRecord(
            recordingId: recordingId, engine: "moss", chunking: .file)
        let segmentRecords = result.segments.enumerated().map { index, segment in
            SegmentRecord(
                transcriptId: transcript.id,
                idx: index,
                startTime: segment.start,
                endTime: segment.end,
                textRaw: segment.text,
                charCount: TextMetrics.charCount(segment.text),
                chunkIndex: segment.chunkIndex,
                localSpeakerLabel: segment.speakerLabel
            )
        }
        try await transcripts.insertTranscript(transcript, segments: segmentRecords)

        // embedding + identifying（0.70 → 0.85）
        if speakerEngine != nil {
            try await transition(jobId, to: .embedding, progress: 0.70)
            try await runIdentification(
                jobId: jobId,
                recordingId: recordingId,
                transcriptId: transcript.id,
                embeddingRange: 0.70..<0.78,
                identifyRange: 0.78..<0.85
            )
        }

        // postprocessing（0.85 → 1.0）
        if !chain.isEmpty {
            try await transition(jobId, to: .postprocessing, progress: 0.85)
            try await applyChain(
                jobId: jobId, transcriptId: transcript.id,
                chain: chain, progressRange: 0.85..<1.0)
        }

        try await jobs.updateState(id: jobId, state: .done, progress: 1.0)
        await bus.publish(.stateChanged(jobId: jobId, state: .done, stage: nil))
        await bus.publish(
            .completed(
                jobId: jobId,
                recordingId: recordingId,
                transcriptId: transcript.id
            ))
    }

    private func runIdentify(_ job: IdentifyJob) async {
        do {
            guard let recording = try await recordings.fetch(id: job.recordingId),
                let transcriptId = recording.activeTranscriptId
            else { throw MaskError.jobNotFound("錄音 \(job.recordingId)") }

            try await transition(job.jobId, to: .embedding, progress: 0)
            try await runIdentification(
                jobId: job.jobId,
                recordingId: job.recordingId,
                transcriptId: transcriptId,
                embeddingRange: 0.0..<0.5,
                identifyRange: 0.5..<1.0
            )
            try await jobs.updateState(id: job.jobId, state: .done, progress: 1.0)
            await bus.publish(.stateChanged(jobId: job.jobId, state: .done, stage: nil))
            await bus.publish(
                .completed(
                    jobId: job.jobId, recordingId: job.recordingId, transcriptId: transcriptId))
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            try? await jobs.updateState(id: job.jobId, state: .failed, error: message)
            await bus.publish(.failed(jobId: job.jobId, message: message))
        }
    }

    /// 多視角 recording-level attribution → voiceprint → 持久人物比對。
    /// MOSS 原始 label 保留供審計，但任何上游 cluster 都不是最終 identity。
    private func runIdentification(
        jobId: String,
        recordingId: String,
        transcriptId: String,
        embeddingRange: Range<Double>,
        identifyRange: Range<Double>
    ) async throws {
        guard let speakerEngine else { return }
        guard let recording = try await recordings.fetch(id: recordingId),
            let wavPath = recording.storedAudioPath
        else { return }

        let wavURL = URL(fileURLWithPath: wavPath)
        let segments = try await transcripts.segments(transcriptId: transcriptId)
        guard !segments.isEmpty else { return }

        let embeddingSpan = embeddingRange.upperBound - embeddingRange.lowerBound
        let attributionUpperBound = embeddingRange.lowerBound + embeddingSpan * 0.75
        let eventBus = bus
        let jobRepository = jobs
        let evidenceSegments = segments.map {
            SpeakerEvidenceSegment(
                id: $0.id,
                start: $0.startTime,
                end: $0.endTime,
                chunkIndex: $0.chunkIndex,
                localSpeakerLabel: $0.localSpeakerLabel)
        }
        let attribution = try await speakerEngine.attribute(
            audioURL: wavURL,
            segments: evidenceSegments,
            progress: { completed, total in
                let fraction = Double(completed) / Double(max(total, 1))
                let overall =
                    embeddingRange.lowerBound
                    + (attributionUpperBound - embeddingRange.lowerBound) * fraction
                Task {
                    await eventBus.publish(
                        .progress(
                            jobId: jobId,
                            fraction: overall,
                            detail: String(
                                localized: "錄音級語者歸屬 \(completed)/\(total)")))
                    try? await jobRepository.updateProgress(id: jobId, progress: overall)
                }
            })

        let assignments = attribution.assignments
        guard Set(assignments.map(\.segmentId)) == Set(segments.map(\.id)) else {
            throw MaskError.speakerAnalysisFailed(String(localized: "無法替每段文字建立 recording identity"))
        }
        let assignedSpeakerIds = Set(assignments.map(\.speakerId))
        guard assignedSpeakerIds.allSatisfy({
            guard let centroid = attribution.speakerCentroids[$0] else { return false }
            return !centroid.isEmpty && centroid.count == speakerEngine.dimensions
        }) else {
            throw MaskError.speakerAnalysisFailed(String(localized: "speaker centroid 不完整"))
        }
        let speakerBySegmentId = Dictionary(
            uniqueKeysWithValues: assignments.map { ($0.segmentId, $0.speakerId) })

        // 人工修正不拿來建立自動 voiceprint 視窗；它們的舊 voiceprint 已是獨立副本。
        let automaticSegments = segments.filter { $0.clusterAssignedBy == .auto }
        let windows = EmbeddingWindowBuilder.build(
            segments: automaticSegments,
            speakerBySegmentId: speakerBySegmentId)

        var records: [SegmentEmbeddingRecord] = []
        records.reserveCapacity(windows.count)

        for (index, window) in windows.enumerated() {
            let start = window.start
            let end = window.end
            let samples = try await Task.detached(priority: .userInitiated) {
                try AudioSliceReader.read(url: wavURL, start: start, end: end)
            }.value
            guard samples.count >= 8000 else { continue }  // <0.5s 不抽
            let vector = try await speakerEngine.embedding(for: samples)
            records.append(
                SegmentEmbeddingRecord(
                    segmentId: window.anchorSegmentId,
                    embedding: EmbeddingCodec.encode(vector),
                    dims: vector.count,
                    windowSeconds: window.seconds
                ))

            if index % 5 == 4 {
                let fraction =
                    attributionUpperBound
                    + (embeddingRange.upperBound - attributionUpperBound)
                    * Double(index + 1) / Double(max(windows.count, 1))
                await bus.publish(
                    .progress(
                        jobId: jobId, fraction: fraction,
                        detail: String(localized: "聲紋 \(index + 1)/\(windows.count)")))
                try? await jobs.updateProgress(id: jobId, progress: fraction)
            }
        }
        try await speakers.replaceEmbeddings(transcriptId: transcriptId, with: records)

        // recording-level clusters ＋ 持久人物比對
        try await transition(jobId, to: .identifying, progress: identifyRange.lowerBound)
        let manuallyReferencedClusterIds = Set(
            segments.compactMap {
                $0.clusterAssignedBy == .manual ? $0.clusterId : nil
            })
        // 任一種人工痕跡都算「人工 cluster」：人物指派、人工搬入的段落、或人工改名。
        // 這些會被保留並在下方吸收（absorb）比對得上的新自動結果，避免重跑後分裂。
        let manualClusters = try await speakers.clusters(recordingId: recordingId)
            .filter {
                $0.assignmentMethod == .manual
                    || manuallyReferencedClusterIds.contains($0.id)
                    || $0.displayLabelOverride != nil
            }
        try await speakers.deleteNonManualClusters(recordingId: recordingId)

        let candidates = try await identity.matchCandidates(collectionId: recording.collectionId)
        let thresholds = await identity.thresholds()

        struct RefinedSpeaker {
            var id: String
            var displayLabel: String
            var segmentIds: [String]
            var totalSeconds: Double
            var centroid: [Float]
        }

        let segmentById = Dictionary(uniqueKeysWithValues: segments.map { ($0.id, $0) })
        var orderedSpeakerIds: [String] = []
        var seenSpeakerIds = Set<String>()
        for segment in segments.sorted(by: { $0.idx < $1.idx }) {
            if let speakerId = speakerBySegmentId[segment.id],
                seenSpeakerIds.insert(speakerId).inserted
            {
                orderedSpeakerIds.append(speakerId)
            }
        }
        let displayLabelBySpeaker = Dictionary(
            uniqueKeysWithValues: orderedSpeakerIds.enumerated().map {
                ($0.element, String(format: "S%02d", $0.offset + 1))
            })
        let refinedSpeakers: [RefinedSpeaker] = orderedSpeakerIds.compactMap { speakerId in
            let segmentIds = assignments
                .filter {
                    $0.speakerId == speakerId
                        && segmentById[$0.segmentId]?.clusterAssignedBy == .auto
                }
                .map(\.segmentId)
            guard !segmentIds.isEmpty,
                let centroid = attribution.speakerCentroids[speakerId],
                let displayLabel = displayLabelBySpeaker[speakerId]
            else { return nil }
            let seconds = segmentIds.reduce(0.0) { partial, segmentId in
                guard let segment = segmentById[segmentId] else { return partial }
                return partial + max(0, segment.endTime - segment.startTime)
            }
            return RefinedSpeaker(
                id: speakerId,
                displayLabel: displayLabel,
                segmentIds: segmentIds,
                totalSeconds: seconds,
                centroid: centroid)
        }

        let manualCentroids: [(record: SpeakerClusterRecord, vector: [Float])] =
            manualClusters.compactMap { record in
            guard let data = record.centroid,
                let vector = EmbeddingCodec.decode(data, dims: record.dims ?? 256)
            else { return nil }
            return (record, vector)
        }

        // 一對一 greedy matching：高相似 speaker 併回人工 cluster，避免重跑後 chip 分裂。
        let absorptionCandidates = refinedSpeakers.flatMap { speaker in
            manualCentroids.map { manual in
                (
                    speakerId: speaker.id,
                    manualId: manual.record.id,
                    score: VectorMath.cosine(speaker.centroid, manual.vector)
                )
            }
        }.filter { $0.score >= Self.manualAbsorbThreshold }
            .sorted {
                if $0.score != $1.score { return $0.score > $1.score }
                if $0.speakerId != $1.speakerId { return $0.speakerId < $1.speakerId }
                return $0.manualId < $1.manualId
            }
        var manualIdBySpeakerId: [String: String] = [:]
        var usedManualIds = Set<String>()
        for candidate in absorptionCandidates
        where manualIdBySpeakerId[candidate.speakerId] == nil
            && !usedManualIds.contains(candidate.manualId)
        {
            manualIdBySpeakerId[candidate.speakerId] = candidate.manualId
            usedManualIds.insert(candidate.manualId)
        }

        for speaker in refinedSpeakers {
            if let manualId = manualIdBySpeakerId[speaker.id] {
                try await speakers.assignSegmentsAuto(
                    segmentIds: speaker.segmentIds,
                    clusterId: manualId)
                let manualSeconds = segments.reduce(0.0) { partial, segment in
                    guard segment.clusterAssignedBy == .manual, segment.clusterId == manualId else {
                        return partial
                    }
                    return partial + max(0, segment.endTime - segment.startTime)
                }
                try await speakers.updateClusterStats(
                    clusterId: manualId,
                    displayLabel: speaker.displayLabel,
                    totalSeconds: speaker.totalSeconds + manualSeconds,
                    centroid: EmbeddingCodec.encode(speaker.centroid),
                    dims: speaker.centroid.count)
                continue
            }

            let record = SpeakerClusterRecord(
                recordingId: recordingId,
                displayLabel: speaker.displayLabel,
                centroid: EmbeddingCodec.encode(speaker.centroid),
                dims: speaker.centroid.count,
                totalSeconds: speaker.totalSeconds
            )
            try await speakers.insert(record)
            try await speakers.assignSegmentsAuto(
                segmentIds: speaker.segmentIds,
                clusterId: record.id)
            switch PersonMatcher.match(
                centroid: speaker.centroid, candidates: candidates, thresholds: thresholds)
            {
            case .auto(let personId, let score):
                try await speakers.updateAssignment(
                    clusterId: record.id, personId: personId, method: .auto, confidence: score)
            case .suggested(let personId, let score):
                try await speakers.updateAssignment(
                    clusterId: record.id, personId: personId, method: .suggested,
                    confidence: score)
            case .none:
                break
            }
        }
        let finalClusters = try await speakers.clusters(recordingId: recordingId)
        await bus.publish(
            .progress(
                jobId: jobId, fraction: identifyRange.upperBound,
                detail: String(localized: "高精度辨識出 \(finalClusters.count) 位語者")))
    }

    private func runSummarize(_ job: SummarizeJob) async {
        do {
            guard let recording = try await recordings.fetch(id: job.recordingId),
                let transcriptId = recording.activeTranscriptId
            else { throw MaskError.jobNotFound("錄音 \(job.recordingId)") }

            try await transition(job.jobId, to: .postprocessing, progress: 0)
            let segments = try await transcripts.segments(transcriptId: transcriptId)

            // clusterId → 顯示名稱（人物名優先）
            var speakerNames: [String: String] = [:]
            for cluster in try await speakers.clusters(recordingId: job.recordingId) {
                if let personId = cluster.personId,
                    cluster.assignmentMethod != .suggested,
                    let person = try await persons.fetch(id: personId)
                {
                    speakerNames[cluster.id] = person.name
                } else {
                    speakerNames[cluster.id] = cluster.effectiveLabel
                }
            }

            let summarizer = Summarizer(engine: summaryEngine)
            let bus = self.bus
            let jobs = self.jobs
            let jobId = job.jobId
            let content = try await summarizer.summarize(
                template: job.template,
                segments: segments,
                speakerNames: speakerNames,
                title: recording.title,
                progress: { fraction, detail in
                    await bus.publish(
                        .progress(jobId: jobId, fraction: fraction, detail: detail))
                    try? await jobs.updateProgress(id: jobId, progress: fraction)
                },
                onStream: { chunk in
                    await bus.publish(.summaryToken(jobId: jobId, text: chunk))
                }
            )

            // 量化模型偶爾混入簡體字，輸出補一次 s2twp（Han 字以外不受影響）
            let normalized = await PostProcessRegistry.apply(
                PostProcessRegistry.steps(for: ["opencc_s2twp"]), to: content)

            try await summaries.upsert(
                SummaryRecord(
                    recordingId: job.recordingId,
                    template: job.template.rawValue,
                    content: normalized,
                    engine: summaryEngine.engineName,
                    transcriptFingerprint: Summarizer.fingerprint(
                        transcriptId: transcriptId, segments: segments)
                ))

            try await jobs.updateState(id: job.jobId, state: .done, progress: 1.0)
            await bus.publish(.stateChanged(jobId: job.jobId, state: .done, stage: nil))
            await bus.publish(
                .completed(
                    jobId: job.jobId, recordingId: job.recordingId, transcriptId: transcriptId))
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            try? await jobs.updateState(id: job.jobId, state: .failed, error: message)
            await bus.publish(.failed(jobId: job.jobId, message: message))
        }
        // 大模型工作結束就釋放（Bonsai 8B 常駐 ~2.5GB）
        await summaryEngine.releaseResources()
    }

    private func runPostprocess(_ job: PostprocessJob) async {
        do {
            guard let recording = try await recordings.fetch(id: job.recordingId),
                let transcriptId = recording.activeTranscriptId
            else { throw MaskError.engineReturnedNoResult }

            try await transition(job.jobId, to: .postprocessing, progress: 0)
            try await applyChain(
                jobId: job.jobId, transcriptId: transcriptId,
                chain: job.chain, progressRange: 0.0..<1.0)
            if job.chain.contains("fm_format") {
                await summaryEngine.releaseResources()
            }

            try await jobs.updateState(id: job.jobId, state: .done, progress: 1.0)
            await bus.publish(.stateChanged(jobId: job.jobId, state: .done, stage: nil))
            await bus.publish(
                .completed(
                    jobId: job.jobId, recordingId: job.recordingId, transcriptId: transcriptId))
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            try? await jobs.updateState(id: job.jobId, state: .failed, error: message)
            await bus.publish(.failed(jobId: job.jobId, message: message))
        }
    }

    /// 對 transcript 全部 segments 依序套 chain 寫入 textProcessed。
    /// chain 為空＝清除既有後處理結果。
    private func applyChain(
        jobId: String, transcriptId: String, chain: [String], progressRange: Range<Double>
    ) async throws {
        let steps = PostProcessRegistry.steps(for: chain)
        let segments = try await transcripts.segments(transcriptId: transcriptId)
        guard !segments.isEmpty else { return }

        var updates: [(segmentId: String, processed: String?)] = []
        var lastEmit = ContinuousClock.now
        let span = progressRange.upperBound - progressRange.lowerBound

        for (index, segment) in segments.enumerated() {
            if steps.isEmpty {
                updates.append((segment.id, nil))
                continue
            }
            var text = segment.textRaw
            for step in steps {
                text = try await step.process(text)
            }
            updates.append((segment.id, text))

            if ContinuousClock.now - lastEmit > .milliseconds(300) {
                let fraction =
                    progressRange.lowerBound + span * Double(index + 1) / Double(segments.count)
                await bus.publish(
                    .progress(
                        jobId: jobId, fraction: fraction,
                        detail: String(localized: "後處理 \(index + 1)/\(segments.count)")))
                try? await jobs.updateProgress(id: jobId, progress: fraction)
                lastEmit = ContinuousClock.now
            }
        }
        try await transcripts.updateProcessedTexts(
            transcriptId: transcriptId, chain: chain, updates: updates)
    }

    private func transition(
        _ jobId: String, to state: JobRecord.State, progress: Double
    ) async throws {
        try await jobs.updateState(
            id: jobId, state: state, stage: state.rawValue, progress: progress)
        await bus.publish(.stateChanged(jobId: jobId, state: state, stage: state.rawValue))
    }
}
