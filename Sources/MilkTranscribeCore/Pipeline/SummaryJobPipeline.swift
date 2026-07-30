import Foundation
import MilkTranscribeData

/// Runs summary generation, speaker-name resolution, normalization, and persistence.
struct SummaryJobPipeline: Sendable {
    private let recordings: RecordingRepository
    private let transcripts: TranscriptRepository
    private let artifacts: ArtifactRepository
    private let speakers: SpeakerRepository
    private let persons: PersonRepository
    private let summaries: SummaryRepository
    private let summaryEngine: any SummaryEngine
    private let postProcess: PostProcessRegistry
    private let lifecycle: JobLifecycle

    init(
        recordings: RecordingRepository,
        transcripts: TranscriptRepository,
        artifacts: ArtifactRepository,
        speakers: SpeakerRepository,
        persons: PersonRepository,
        summaries: SummaryRepository,
        summaryEngine: any SummaryEngine,
        postProcess: PostProcessRegistry,
        lifecycle: JobLifecycle
    ) {
        self.recordings = recordings
        self.transcripts = transcripts
        self.artifacts = artifacts
        self.speakers = speakers
        self.persons = persons
        self.summaries = summaries
        self.summaryEngine = summaryEngine
        self.postProcess = postProcess
        self.lifecycle = lifecycle
    }

    func execute(
        jobId: String,
        recordingId: String,
        template: SummaryTemplate
    ) async throws {
        guard let recording = try await recordings.fetch(id: recordingId),
            let transcriptId = recording.activeTranscriptId,
            let snapshot = try await transcripts.activeSnapshot(
                transcriptId: transcriptId),
            let sourceArtifactId = snapshot.transcript.activeArtifactId
        else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId)")
        }

        try await lifecycle.transition(
            jobId: jobId,
            to: .postprocessing,
            progress: 0)
        let segments = snapshot.segments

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

        let recipe = #"{"operation":"summary","template":"\#(template.rawValue)"}"#
        let run = try await artifacts.beginRun(
            transcriptId: transcriptId,
            jobId: jobId,
            sourceArtifactId: sourceArtifactId,
            recipe: recipe)
        let step = try await artifacts.beginStep(
            runId: run.id,
            ordinal: 0,
            processorId: "milk-transcribe.summary.local",
            processorRevision: "1",
            executionMode: .local,
            config: template.rawValue,
            inputArtifactId: sourceArtifactId)
        do {
            let summarizer = Summarizer(engine: summaryEngine)
            let lifecycle = self.lifecycle
            let bus = lifecycle.bus
            let content = try await summarizer.summarize(
                template: template,
                segments: segments,
                speakerNames: speakerNames,
                title: recording.title,
                progress: { fraction, detail in
                    await lifecycle.reportProgress(
                        jobId: jobId,
                        fraction: fraction,
                        detail: detail)
                },
                onStream: { chunk in
                    await bus.publish(.summaryToken(jobId: jobId, text: chunk))
                })

            // Quantized models occasionally emit simplified Han characters.
            let normalized = try await postProcess.apply(
                postProcess.steps(for: ["opencc_s2twp"]),
                to: content)
            let artifact = try await artifacts.completeDocumentStep(
                stepId: step.id,
                kind: .summary,
                label: template.displayName,
                language: "zh-Hant-TW",
                modelId: summaryEngine.engineName,
                content: normalized)
            try await summaries.upsert(
                SummaryRecord(
                    recordingId: recordingId,
                    template: template.rawValue,
                    content: normalized,
                    engine: summaryEngine.engineName,
                    transcriptFingerprint: Summarizer.fingerprint(
                        transcriptId: transcriptId,
                        segments: segments)))
            try await artifacts.completeRun(
                id: run.id, outputArtifactId: artifact.id, activate: false)

            await lifecycle.complete(
                jobId: jobId,
                recordingId: recordingId,
                transcriptId: transcriptId)
        } catch {
            let processingError = error
            let message = JobLifecycle.describe(processingError)
            // 記帳失敗不得取代真正的失敗原因；但寫入本身不可取消，
            // 否則取消時 run 會永遠停在 `running`（見 `writeIgnoringCancellation`）。
            let artifacts = self.artifacts
            let stepId = step.id
            let runId = run.id
            try? await lifecycle.writeIgnoringCancellation {
                try await artifacts.failStep(id: stepId, error: message)
            }
            try? await lifecycle.writeIgnoringCancellation {
                try await artifacts.failRun(id: runId, error: message)
            }
            throw processingError
        }
    }

    /// Large local models should not remain resident after an on-demand job.
    func releaseResources() async {
        await summaryEngine.releaseResources()
    }
}
