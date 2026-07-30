import Foundation
import MilkTranscribeData

/// Executes file transcription jobs from audio preparation through atomic
/// transcript persistence and downstream pipeline steps.
struct TranscriptionJobPipeline: Sendable {
    private let backend: any TranscriptionBackend
    private let chunkPlanner: any ChunkPlanning
    private let transcription: ChunkTranscriptionPipeline
    private let managedAudio: ManagedAudioStore
    private let preparer: AudioPreparer
    private let recordings: RecordingRepository
    private let transcripts: TranscriptRepository
    private let pipelineWrites: PipelineWriteRepository
    private let hotwordBuilder: HotwordPromptBuilder
    private let postProcessing: PostProcessingPipeline
    private let identification: IdentificationPipeline
    private let lifecycle: JobLifecycle

    init(
        backend: any TranscriptionBackend,
        chunkPlanner: any ChunkPlanning,
        managedAudio: ManagedAudioStore,
        preparer: AudioPreparer,
        recordings: RecordingRepository,
        transcripts: TranscriptRepository,
        pipelineWrites: PipelineWriteRepository,
        hotwordBuilder: HotwordPromptBuilder,
        postProcessing: PostProcessingPipeline,
        identification: IdentificationPipeline,
        lifecycle: JobLifecycle
    ) {
        self.backend = backend
        self.chunkPlanner = chunkPlanner
        self.transcription = ChunkTranscriptionPipeline(backend: backend)
        self.managedAudio = managedAudio
        self.preparer = preparer
        self.recordings = recordings
        self.transcripts = transcripts
        self.pipelineWrites = pipelineWrites
        self.hotwordBuilder = hotwordBuilder
        self.postProcessing = postProcessing
        self.identification = identification
        self.lifecycle = lifecycle
    }

    func schedulingLane(chain: [String]) -> JobExecutionLane {
        JobSchedulingPolicy.transcriptionLane(
            for: backend,
            requiresLocalDownstream:
                identification.isAvailable || !chain.isEmpty)
    }

    func executeNew(
        jobId: String,
        recordingId: String,
        sourceURL: URL,
        options: TranscriptionOptions,
        chain: [String]
    ) async throws {
        try await lifecycle.transition(
            jobId: jobId,
            to: .decoding,
            progress: 0)
        let prepared = try await prepareAudio(
            source: sourceURL,
            recordingId: recordingId)
        // 讀不到錄音本來就該讓 job 失敗：吞掉錯誤只會讓 hotword 靜默退回預設場景，
        // 使用者看到的是「這次轉錄怎麼特別不準」而不是一則錯誤。
        guard let recording = try await recordings.fetch(id: recordingId) else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId)")
        }
        let resolvedOptions = await applyingHotwords(
            to: options,
            collectionId: recording.collectionId)
        try await transcribeAndFinish(
            jobId: jobId,
            recordingId: recordingId,
            wavURL: prepared.wavURL,
            durationSeconds: prepared.durationSeconds,
            options: resolvedOptions,
            chain: chain,
            resetDownstreamBeforePersist: false)
    }

    /// Reuses the managed 16 kHz mono copy when present. The original source is
    /// decoded only if the managed copy has been lost.
    func executeRetranscription(
        jobId: String,
        recordingId: String,
        options: TranscriptionOptions,
        chain: [String]
    ) async throws {
        guard let recording = try await recordings.fetch(id: recordingId)
        else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId)")
        }

        let wavURL: URL
        let durationSeconds: Double
        let managedURL = managedAudio.audioURL(for: recordingId)
        if FileManager.default.fileExists(atPath: managedURL.path) {
            wavURL = managedURL
            durationSeconds = recording.durationSeconds
        } else if let original = recording.originalFilePath,
            FileManager.default.fileExists(atPath: original)
        {
            try await lifecycle.transition(
                jobId: jobId,
                to: .decoding,
                progress: 0)
            let prepared = try await prepareAudio(
                source: URL(fileURLWithPath: original),
                recordingId: recordingId)
            wavURL = prepared.wavURL
            durationSeconds = prepared.durationSeconds
        } else {
            throw MilkTranscribeError.fileNotFound(managedURL.path)
        }

        let resolvedOptions = await applyingHotwords(
            to: options,
            collectionId: recording.collectionId)
        try await transcribeAndFinish(
            jobId: jobId,
            recordingId: recordingId,
            wavURL: wavURL,
            durationSeconds: durationSeconds,
            options: resolvedOptions,
            chain: chain,
            resetDownstreamBeforePersist: true)
    }

    private func prepareAudio(
        source: URL,
        recordingId: String
    ) async throws -> PreparedAudio {
        let preparer = self.preparer
        let prepared = try await Task.detached(priority: .userInitiated) {
            try preparer.prepare(
                source: source,
                recordingId: recordingId)
        }.value
        if var recording = try await recordings.fetch(id: recordingId) {
            recording.durationSeconds = prepared.durationSeconds
            try await recordings.update(recording)
        }
        return prepared
    }

    /// Explicit prompts win. Scene hotwords are best-effort and may never block
    /// transcription.
    private func applyingHotwords(
        to options: TranscriptionOptions,
        collectionId: String?
    ) async -> TranscriptionOptions {
        guard options.prompt == nil else { return options }
        let assembled = (
            try? await hotwordBuilder.prompt(
                forCollection: collectionId)
        ).flatMap { $0 }
        guard let prompt = assembled else { return options }
        var updated = options
        updated.prompt = prompt
        return updated
    }

    /// Persists a completed transcript before resetting downstream state. A
    /// failed retranscription therefore cannot destroy the prior transcript.
    private func transcribeAndFinish(
        jobId: String,
        recordingId: String,
        wavURL: URL,
        durationSeconds: Double,
        options: TranscriptionOptions,
        chain: [String],
        resetDownstreamBeforePersist: Bool
    ) async throws {
        try await lifecycle.transition(
            jobId: jobId,
            to: .transcribing,
            progress: 0.05)
        let plan = try await chunkPlanner.plan(
            audioURL: wavURL,
            durationSeconds: durationSeconds,
            options: options)
        let streamingProcessor =
            postProcessing.streamingProcessor(chain: chain)
        let lifecycle = self.lifecycle
        let bus = lifecycle.bus
        let result = try await transcription.transcribe(
            audio: AudioRef(recordingId: recordingId),
            plan: plan,
            durationSeconds: durationSeconds,
            options: options,
            onChunkReset: { chunkIndex in
                await bus.publish(
                    .partialSegmentsReset(
                        jobId: jobId,
                        chunkIndex: chunkIndex))
            }
        ) { event in
            switch event {
            case .progress(let fraction, let detail):
                await lifecycle.reportProgress(
                    jobId: jobId,
                    fraction: 0.05 + fraction * 0.65,
                    detail: detail)
            case .partial(let segments):
                await bus.publish(
                    .partialSegments(
                        jobId: jobId,
                        segments:
                            await streamingProcessor.process(segments)))
            case .finished:
                break
            }
        }

        let transcript = TranscriptRecord(
            recordingId: recordingId,
            engine: "moss",
            modelRevision: result.modelId,
            chunking: .file)
        let segmentRecords = result.segments.enumerated().map {
            index, segment in
            SegmentRecord(
                transcriptId: transcript.id,
                idx: index,
                startTime: segment.start,
                endTime: segment.end,
                textRaw: segment.text,
                charCount: TextMetrics.charCount(segment.text),
                chunkIndex: segment.chunkIndex,
                localSpeakerLabel: segment.speakerLabel)
        }
        if resetDownstreamBeforePersist {
            try await pipelineWrites.replaceTranscriptAndResetDownstream(
                recordingId: recordingId,
                transcript: transcript,
                segments: segmentRecords)
        } else {
            try await transcripts.insertTranscript(
                transcript,
                segments: segmentRecords)
        }

        if identification.isAvailable {
            try await lifecycle.transition(
                jobId: jobId,
                to: .embedding,
                progress: 0.70)
            try await identification.execute(
                jobId: jobId,
                recordingId: recordingId,
                transcriptId: transcript.id,
                embeddingRange: 0.70..<0.78,
                identifyRange: 0.78..<0.85)
        }

        if !chain.isEmpty {
            try await lifecycle.transition(
                jobId: jobId,
                to: .postprocessing,
                progress: 0.85)
            // 轉錄流程內建的後處理是隱含的自動流程 → 吃預設的 `.preserve`。
            // 這裡刻意不傳參數；哪天有人把它改成 overwrite，就是把「自動流程不得
            // 覆寫人工編修」這條原則從最常走的那條路上拿掉。
            try await postProcessing.apply(
                jobId: jobId,
                transcriptId: transcript.id,
                chain: chain,
                progressRange: 0.85..<1.0)
        }

        await lifecycle.complete(
            jobId: jobId,
            recordingId: recordingId,
            transcriptId: transcript.id)
    }
}
