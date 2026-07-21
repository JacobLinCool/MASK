import Foundation
import MaskData

/// 任務協調器：序列化執行轉錄 pipeline（GPU 記憶體只夠一件事）。
/// 狀態機（M1）：queued → decoding → transcribing → done / failed
public actor JobOrchestrator {
    private let engine: any TranscriptionEngine
    private let embedder: (any SpeakerEmbeddingEngine)?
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
        case postprocess(PostprocessJob)
        case identify(IdentifyJob)
        case summarize(SummarizeJob)

        var jobId: String {
            switch self {
            case .transcribe(let job): return job.jobId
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

    /// 重跑辨識時，新分群併回人工 cluster 的最低 cosine（同錄音同語者 ~0.99、
    /// 同麥克風不同人 ~0.48——兩側 margin 都很大）。
    static let manualAbsorbThreshold = 0.8

    public init(
        database: AppDatabase,
        engine: any TranscriptionEngine,
        embedder: (any SpeakerEmbeddingEngine)? = nil,
        summaryEngine: any SummaryEngine = FoundationModelSummaryEngine(),
        dataDirectory: URL,
        bus: JobEventBus
    ) {
        self.engine = engine
        self.embedder = embedder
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

    /// 重跑語者辨識（embedding 已存在則重用，只重做 clustering＋比對）。
    public func enqueueIdentify(recordingId: String) async throws -> String {
        guard embedder != nil else {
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
            case .postprocess(let job):
                await self.runPostprocess(job)
            case .identify(let job):
                await self.runIdentify(job)
            case .summarize(let job):
                await self.runSummarize(job)
            }
            await self.didFinishProcessing()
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
            let preparer = self.preparer
            let sourceURL = pending.sourceURL
            let recordingId = pending.recordingId
            let prepared = try await Task.detached(priority: .userInitiated) {
                try preparer.prepare(source: sourceURL, recordingId: recordingId)
            }.value

            if var recording = try await recordings.fetch(id: pending.recordingId) {
                recording.storedAudioPath = prepared.wavURL.path
                recording.peaksPath = prepared.peaksURL.path
                recording.durationSeconds = prepared.durationSeconds
                try await recordings.update(recording)
            }

            // transcribing（進度映射 0.05 → 0.95）
            try await transition(pending.jobId, to: .transcribing, progress: 0.05)
            var result: TranscriptionResult?
            var lastDBWrite = ContinuousClock.now
            // chain 中的快速步驟（簡轉繁等）即時套用在逐段顯示上
            let streamingSteps = PostProcessRegistry.streamingSteps(for: pending.chain)

            for try await event in engine.transcribe(
                audioURL: prepared.wavURL,
                durationSeconds: prepared.durationSeconds,
                options: pending.options
            ) {
                switch event {
                case .progress(let fraction, let detail):
                    let overall = 0.05 + fraction * 0.65
                    await bus.publish(
                        .progress(jobId: pending.jobId, fraction: overall, detail: detail))
                    if ContinuousClock.now - lastDBWrite > .milliseconds(500) {
                        try? await jobs.updateProgress(id: pending.jobId, progress: overall)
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
                        .partialSegments(jobId: pending.jobId, segments: display))
                case .finished(let final):
                    result = final
                }
            }
            guard let result else { throw MaskError.engineReturnedNoResult }

            // 落地 transcript + segments
            let transcript = TranscriptRecord(recordingId: pending.recordingId, engine: "moss")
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
            if embedder != nil {
                try await transition(pending.jobId, to: .embedding, progress: 0.70)
                try await runIdentification(
                    jobId: pending.jobId,
                    recordingId: pending.recordingId,
                    transcriptId: transcript.id,
                    embeddingRange: 0.70..<0.78,
                    identifyRange: 0.78..<0.85
                )
            }

            // postprocessing（0.85 → 1.0）
            if !pending.chain.isEmpty {
                try await transition(pending.jobId, to: .postprocessing, progress: 0.85)
                try await applyChain(
                    jobId: pending.jobId, transcriptId: transcript.id,
                    chain: pending.chain, progressRange: 0.85..<1.0)
            }

            try await jobs.updateState(id: pending.jobId, state: .done, progress: 1.0)
            await bus.publish(.stateChanged(jobId: pending.jobId, state: .done, stage: nil))
            await bus.publish(
                .completed(
                    jobId: pending.jobId,
                    recordingId: pending.recordingId,
                    transcriptId: transcript.id
                ))
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            try? await jobs.updateState(id: pending.jobId, state: .failed, error: message)
            await bus.publish(.failed(jobId: pending.jobId, message: message))
        }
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

    /// 聲紋抽取＋clustering＋人物比對。embedding 已存在的視窗直接重用（識別重跑快很多）。
    private func runIdentification(
        jobId: String,
        recordingId: String,
        transcriptId: String,
        embeddingRange: Range<Double>,
        identifyRange: Range<Double>
    ) async throws {
        guard let embedder else { return }
        guard let recording = try await recordings.fetch(id: recordingId),
            let wavPath = recording.storedAudioPath
        else { return }

        let wavURL = URL(fileURLWithPath: wavPath)
        let segments = try await transcripts.segments(transcriptId: transcriptId)
        let windows = EmbeddingWindowBuilder.build(segments: segments)
        guard !windows.isEmpty else { return }

        // 已有的 embeddings（重跑時重用）
        let existing = Dictionary(
            uniqueKeysWithValues: try await speakers.embeddingRows(transcriptId: transcriptId)
                .map { ($0.segmentId, $0) })

        var records: [SegmentEmbeddingRecord] = []
        var windowVectors: [(window: EmbeddingWindow, vector: [Float])] = []
        let embeddingSpan = embeddingRange.upperBound - embeddingRange.lowerBound

        for (index, window) in windows.enumerated() {
            if let cached = existing[window.anchorSegmentId],
                let vector = EmbeddingCodec.decode(cached.embedding, dims: cached.dims)
            {
                windowVectors.append((window, vector))
                continue
            }
            let start = window.start
            let end = window.end
            let samples = try await Task.detached(priority: .userInitiated) {
                try AudioSliceReader.read(url: wavURL, start: start, end: end)
            }.value
            guard samples.count >= 8000 else { continue }  // <0.5s 不抽
            let vector = try await embedder.embedding(for: samples)
            records.append(
                SegmentEmbeddingRecord(
                    segmentId: window.anchorSegmentId,
                    embedding: EmbeddingCodec.encode(vector),
                    dims: vector.count,
                    windowSeconds: window.seconds
                ))
            windowVectors.append((window, vector))

            if index % 5 == 4 {
                let fraction =
                    embeddingRange.lowerBound + embeddingSpan * Double(index + 1)
                    / Double(windows.count)
                await bus.publish(
                    .progress(
                        jobId: jobId, fraction: fraction,
                        detail: String(localized: "聲紋 \(index + 1)/\(windows.count)")))
                try? await jobs.updateProgress(id: jobId, progress: fraction)
            }
        }
        try await speakers.storeEmbeddings(records)
        guard !windowVectors.isEmpty else { return }

        // clustering ＋ 比對
        try await transition(jobId, to: .identifying, progress: identifyRange.lowerBound)
        // 人工指派的 cluster 保留；重跑的新分群若與其聲紋高度相似（同錄音同語者
        // 重算的 centroid 幾乎相同）就「併回」而非另開新 cluster——否則每重跑一次
        // 同一個人就會分裂出一張新 chip
        let manualClusters = try await speakers.clusters(recordingId: recordingId)
            .filter { $0.assignmentMethod == .manual }
        try await speakers.deleteNonManualClusters(recordingId: recordingId)

        // 每（chunkIndex, label）組的 raw 講話秒數（決定代表標籤與 totalSeconds，與逐字稿一致）
        var speechByGroup: [String: Double] = [:]
        for segment in segments {
            guard let label = segment.localSpeakerLabel else { continue }
            speechByGroup["\(segment.chunkIndex)|\(label)", default: 0] +=
                segment.endTime - segment.startTime
        }

        var groupMap: [String: SpeakerClusterer.GroupInput] = [:]
        for (window, vector) in windowVectors {
            let key = "\(window.chunkIndex)|\(window.label)"
            var group =
                groupMap[key]
                ?? SpeakerClusterer.GroupInput(
                    chunkIndex: window.chunkIndex, label: window.label, embeddings: [],
                    speechSeconds: speechByGroup[key] ?? 0)
            group.embeddings.append((vector, window.seconds))
            groupMap[key] = group
        }
        let clusters = SpeakerClusterer.cluster(Array(groupMap.values))
        let candidates = try await identity.matchCandidates(collectionId: recording.collectionId)
        let thresholds = await identity.thresholds()

        // 新分群分流：能併回人工 cluster 的就併回，其餘才是真正的新 cluster。
        // 同塊互斥照樣遵守：一個人工 cluster 不吸收同一 chunk 的兩個分群。
        struct Absorption {
            let record: SpeakerClusterRecord
            let centroid: [Float]
            var absorbed: [SpeakerClusterer.Cluster] = []
            var chunks: Set<Int> = []
        }
        var absorptions: [Absorption] = manualClusters.compactMap { record in
            guard let data = record.centroid,
                let vector = EmbeddingCodec.decode(data, dims: record.dims ?? 256)
            else { return nil }
            return Absorption(record: record, centroid: vector)
        }
        var newClusters: [SpeakerClusterer.Cluster] = []
        for cluster in clusters {
            let clusterChunks = Set(cluster.members.map(\.chunkIndex))
            let best =
                absorptions.indices
                .filter { absorptions[$0].chunks.isDisjoint(with: clusterChunks) }
                .map { ($0, VectorMath.cosine(cluster.centroid, absorptions[$0].centroid)) }
                .filter { $0.1 >= Self.manualAbsorbThreshold }
                .max { $0.1 < $1.1 }
            if let (index, _) = best {
                absorptions[index].absorbed.append(cluster)
                absorptions[index].chunks.formUnion(clusterChunks)
            } else {
                newClusters.append(cluster)
            }
        }

        var usedLabels: [String: Int] = [:]  // 代表標籤去重（多塊跨塊同名時加序號）
        func dedupedLabel(_ base: String) -> String {
            let count = (usedLabels[base] ?? 0) + 1
            usedLabels[base] = count
            return count == 1 ? base : "\(base)·\(count)"
        }

        // 併回：segments 指回人工 cluster、刷新統計與標籤（personId／manual 不動）
        for absorption in absorptions where !absorption.absorbed.isEmpty {
            for cluster in absorption.absorbed {
                for member in cluster.members {
                    try await speakers.assignGroup(
                        transcriptId: transcriptId,
                        chunkIndex: member.chunkIndex,
                        label: member.label,
                        clusterId: absorption.record.id)
                }
            }
            let main = absorption.absorbed.max { $0.totalSeconds < $1.totalSeconds }!
            let centroid = VectorMath.weightedMean(
                absorption.absorbed.map { ($0.centroid, max($0.totalSeconds, 0.1)) })
            try await speakers.updateClusterStats(
                clusterId: absorption.record.id,
                displayLabel: dedupedLabel(main.representativeLabel),
                totalSeconds: absorption.absorbed.reduce(0) { $0 + $1.totalSeconds },
                centroid: EmbeddingCodec.encode(centroid),
                dims: centroid.count)
        }

        for cluster in newClusters {
            let record = SpeakerClusterRecord(
                recordingId: recordingId,
                displayLabel: dedupedLabel(cluster.representativeLabel),
                centroid: EmbeddingCodec.encode(cluster.centroid),
                dims: cluster.centroid.count,
                totalSeconds: cluster.totalSeconds
            )
            try await speakers.insert(record)
            for member in cluster.members {
                try await speakers.assignGroup(
                    transcriptId: transcriptId,
                    chunkIndex: member.chunkIndex,
                    label: member.label,
                    clusterId: record.id)
            }
            switch PersonMatcher.match(
                centroid: cluster.centroid, candidates: candidates, thresholds: thresholds)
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
        await bus.publish(
            .progress(
                jobId: jobId, fraction: identifyRange.upperBound,
                detail: String(localized: "辨識出 \(clusters.count) 位語者")))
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
                    speakerNames[cluster.id] = cluster.displayLabel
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
