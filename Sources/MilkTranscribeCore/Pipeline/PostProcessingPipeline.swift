import Foundation
import MilkTranscribeData

/// Applies the stream-safe subset of a post-processing chain to preview events.
struct StreamingTextProcessor: Sendable {
    private let registry: PostProcessRegistry
    private let steps: [any PostProcessStep]

    init(registry: PostProcessRegistry, chain: [String]) {
        self.registry = registry
        self.steps = registry.streamingSteps(for: chain)
    }

    func process(_ segments: [MossSegment]) async -> [MossSegment] {
        guard !steps.isEmpty else { return segments }
        var processed = segments
        for index in processed.indices {
            processed[index].text = await registry.applyPreview(
                steps,
                to: processed[index].text)
        }
        return processed
    }
}

/// Owns transcript post-processing and its persistence.
struct PostProcessingPipeline: Sendable {
    private let registry: PostProcessRegistry
    private let recordings: RecordingRepository
    private let transcripts: TranscriptRepository
    private let artifacts: ArtifactRepository
    private let summaryEngine: any SummaryEngine
    private let lifecycle: JobLifecycle

    init(
        registry: PostProcessRegistry,
        recordings: RecordingRepository,
        transcripts: TranscriptRepository,
        artifacts: ArtifactRepository,
        summaryEngine: any SummaryEngine,
        lifecycle: JobLifecycle
    ) {
        self.registry = registry
        self.recordings = recordings
        self.transcripts = transcripts
        self.artifacts = artifacts
        self.summaryEngine = summaryEngine
        self.lifecycle = lifecycle
    }

    func streamingProcessor(chain: [String]) -> StreamingTextProcessor {
        StreamingTextProcessor(registry: registry, chain: chain)
    }

    /// `manualOverride` 預設 `.preserve`：忘記傳參數的呼叫端永遠不會造成資料遺失。
    /// `.overwrite` 只能來自使用者明示且已在 UI 確認過的動作。
    func execute(
        jobId: String,
        recordingId: String,
        chain: [String],
        sourceArtifactId: String? = nil,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws {
        guard let recording = try await recordings.fetch(id: recordingId),
            let transcriptId = recording.activeTranscriptId
        else {
            throw MilkTranscribeError.engineReturnedNoResult
        }

        try await lifecycle.transition(
            jobId: jobId,
            to: .postprocessing,
            progress: 0)
        do {
            try await apply(
                jobId: jobId,
                transcriptId: transcriptId,
                chain: chain,
                sourceArtifactId: sourceArtifactId,
                manualOverride: manualOverride,
                progressRange: 0.0..<1.0)
        } catch {
            if chain.contains("fm_format") {
                await summaryEngine.releaseResources()
            }
            throw error
        }
        if chain.contains("fm_format") {
            await summaryEngine.releaseResources()
        }
        await lifecycle.complete(
            jobId: jobId,
            recordingId: recordingId,
            transcriptId: transcriptId)
    }

    /// Applies each step into a new immutable artifact. Only a fully successful
    /// run switches the transcript's materialized active view.
    ///
    /// `source` 仍是 `sourceArtifactId ?? rootArtifactId`（避免 OpenCC 被套兩次）。
    /// `.preserve` 的人工文字靠兩個互補機制回填，兩者都由 MilkTranscribeData 在 transaction 內強制：
    ///
    /// - **T1（step 級繼承）**：`completeSegmentStep` 從 `step.inputArtifactId` 繼承人工列。
    ///   給「從這版重新處理」用。
    /// - **T2（run 級 overlay）**：所有 processor step 之後多跑一個合成步驟，把
    ///   `run.baseActiveArtifactId` 上的人工列疊回來。**預設路徑（source = root）
    ///   非它不可**——root 上沒有任何人工列，T1 什麼都繼承不到。
    ///
    /// 所以 `.preserve` 的 run 會產出兩份 artifact：M＝這次跑出來的完整機器答案
    /// （「還原」要走回的目標），O＝疊上人工的呈現版本（active）。把 overlay 折進 M 自己
    /// 會讓 `nearestUneditedText` 一路走到 root，使用者按「還原」會拿回未經 OpenCC 的
    /// `textRaw`（簡體字跑回來）。
    func apply(
        jobId: String,
        transcriptId: String,
        chain: [String],
        sourceArtifactId: String? = nil,
        manualOverride: ManualOverridePolicy = .preserve,
        progressRange: Range<Double>
    ) async throws {
        guard let transcript = try await transcripts.fetchTranscript(id: transcriptId),
            let sourceId = sourceArtifactId ?? transcript.rootArtifactId
        else {
            throw MilkTranscribeError.notFound("transcript \(transcriptId) 或原始文字版本")
        }
        let steps = registry.steps(for: chain)
        guard steps.count == chain.count else {
            let known = Set(steps.map(\.id))
            let unknown = chain.filter { !known.contains($0) }
            throw MilkTranscribeError.invalidInput("未知的後處理步驟：\(unknown.joined(separator: ", "))")
        }
        let recipeData = try JSONEncoder().encode(
            PostprocessRecipe(
                chain: chain,
                sourceArtifactId: sourceId,
                manualOverride: manualOverride))
        let run = try await artifacts.beginRun(
            transcriptId: transcriptId,
            jobId: jobId,
            sourceArtifactId: sourceId,
            recipe: String(decoding: recipeData, as: UTF8.self),
            manualOverride: manualOverride)

        var inputArtifactId = sourceId
        var activeStepId: String?
        let span = progressRange.upperBound - progressRange.lowerBound
        do {
            for (stepIndex, step) in steps.enumerated() {
                let stepRun = try await artifacts.beginStep(
                    runId: run.id,
                    ordinal: stepIndex,
                    processorId: step.id,
                    processorRevision: step.processorRevision,
                    executionMode: step.executionMode,
                    config: step.processorConfig,
                    inputArtifactId: inputArtifactId)
                activeStepId = stepRun.id
                let input = try await artifacts.segmentTexts(
                    artifactId: inputArtifactId)
                var output: [ProcessedSegmentText] = []
                output.reserveCapacity(input.count)
                for (segmentIndex, segment) in input.enumerated() {
                    try Task.checkCancellation()
                    // 人工旗標刻意傳不進去：它只能由 repository 從 lineage 推導。
                    output.append(
                        ProcessedSegmentText(
                            segmentId: segment.segmentId,
                            text: try await step.process(segment.text)))
                    let completed =
                        stepIndex * input.count + segmentIndex + 1
                    let total = steps.count * input.count
                    let fraction = progressRange.lowerBound
                        + span * Double(completed) / Double(total)
                    await lifecycle.reportProgress(
                        jobId: jobId,
                        fraction: fraction,
                        detail: "\(step.displayName) \(segmentIndex + 1)/\(input.count)")
                }
                let artifact = try await artifacts.completeSegmentStep(
                    stepId: stepRun.id,
                    label: step.displayName,
                    modelId: step.modelId,
                    segments: output)
                activeStepId = nil
                inputArtifactId = artifact.id
            }

            // 機制 T2。chain 為空（「回到原始轉錄」）時 inputArtifactId 仍是 sourceId，
            // 於是這條路產出「原始轉錄＋保留我的編修」，而不是靜默清掉人工編修。
            // `.overwrite` 與舊 run 的 overlay 為空，這裡自然退化成原本的行為。
            let overlay = try await artifacts.manualOverlay(runId: run.id)
            if !overlay.isEmpty {
                let overlayStep = try await artifacts.beginStep(
                    runId: run.id,
                    ordinal: steps.count,
                    processorId: "milk-transcribe.manual-overlay",
                    processorRevision: "1",
                    executionMode: .local,
                    config: nil,
                    inputArtifactId: inputArtifactId)
                activeStepId = overlayStep.id
                let artifact = try await artifacts.completeManualOverlayStep(
                    stepId: overlayStep.id)
                activeStepId = nil
                inputArtifactId = artifact.id
            }

            try await artifacts.completeRun(
                id: run.id,
                outputArtifactId: inputArtifactId,
                activate: true)
        } catch {
            let processingError = error
            let message = JobLifecycle.describe(processingError)
            // 記帳失敗不得取代真正的失敗原因：使用者要看到的是「為什麼處理失敗」，
            // 不是「寫失敗紀錄時又失敗了」。
            //
            // 但**不可取消**：取消路徑本來就是從已取消的 task 進來的，GRDB 的非同步
            // 寫入遵守 task cancellation，直接寫必然丟 `CancellationError` 並被 `try?`
            // 吞掉，run 就永遠停在 `running`。
            let artifacts = self.artifacts
            if let activeStepId {
                try? await lifecycle.writeIgnoringCancellation {
                    try await artifacts.failStep(id: activeStepId, error: message)
                }
            }
            let runId = run.id
            try? await lifecycle.writeIgnoringCancellation {
                try await artifacts.failRun(id: runId, error: message)
            }
            throw processingError
        }
    }
}

private struct PostprocessRecipe: Codable {
    var chain: [String]
    var sourceArtifactId: String
    /// 讓處理歷程的 provenance 看得出這次是保留還是覆寫人工編修。
    var manualOverride: ManualOverridePolicy
}
