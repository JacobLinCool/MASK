import Foundation
import Testing

@testable import MilkTranscribeCore

@Suite("ChunkTranscriptionPipeline", .timeLimit(.minutes(1)))
struct ChunkTranscriptionPipelineTests {
    @Test("remote fan-out, per-chunk retry, offset and progress aggregation")
    func remoteFanOutAndRetry() async throws {
        let probe = ChunkBackendProbe()
        let backend = PipelineMockBackend(
            location: .remote,
            probe: probe,
            failFirstAttemptFor: [1])
        let progress = ProgressProbe()
        let retries = RetryProbe()
        let plan = ChunkPlan(chunks: [
            .init(index: 0, startSeconds: 0, endSeconds: 1),
            .init(index: 1, startSeconds: 1, endSeconds: 2),
            .init(index: 2, startSeconds: 2, endSeconds: 3),
        ])

        let result = try await ChunkTranscriptionPipeline(
            backend: backend,
            policy: ChunkExecutionPolicy(
                localConcurrency: 1,
                remoteConcurrency: 3,
                maximumAttemptsPerChunk: 2)
        ).transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: plan,
            durationSeconds: 3,
            options: TranscriptionOptions(),
            onChunkReset: { chunkIndex in
                await retries.append(chunkIndex)
            }
        ) { event in
            if case .progress(let fraction, _) = event {
                await progress.append(fraction)
            }
        }

        #expect(await probe.maximumActive >= 2)
        #expect(await probe.attempts(for: 1) == 2)
        #expect(await retries.values == [1])
        #expect(result.segments.map(\.chunkIndex) == [0, 1, 2])
        #expect(result.segments.map(\.start) == [0.1, 1.1, 2.1])
        #expect(result.modelId == PipelineMockBackend.modelId)
        let fractions = await progress.values
        #expect(fractions == fractions.sorted())
        #expect(fractions.last == 1)
    }

    @Test("local policy never overlaps inference")
    func localIsSerial() async throws {
        let probe = ChunkBackendProbe()
        let backend = PipelineMockBackend(
            location: .local,
            probe: probe,
            failFirstAttemptFor: [])
        let plan = ChunkPlan(chunks: [
            .init(index: 0, startSeconds: 0, endSeconds: 1),
            .init(index: 1, startSeconds: 1, endSeconds: 2),
        ])

        _ = try await ChunkTranscriptionPipeline(
            backend: backend,
            policy: ChunkExecutionPolicy(
                localConcurrency: 1,
                remoteConcurrency: 4,
                maximumAttemptsPerChunk: 1)
        ).transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: plan,
            durationSeconds: 2,
            options: TranscriptionOptions(),
            onEvent: { _ in })

        #expect(await probe.maximumActive == 1)
    }

    @Test("backend selection falls back before fan-out and uses one model space")
    func backendSelection() async throws {
        let preferredProbe = SelectionProbe()
        let fallbackProbe = SelectionProbe()
        let executionProbe = ChunkBackendProbe()
        let preferred = SelectableBackend(
            location: .remote,
            available: false,
            modelId: "remote/model@abc123",
            probe: preferredProbe)
        let fallback = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: fallbackProbe,
            executionProbe: executionProbe)
        let backend = PreferredTranscriptionBackend(
            preferred: preferred,
            fallback: fallback)

        let plan = ChunkPlan(chunks: [
            .init(index: 0, startSeconds: 0, endSeconds: 1),
            .init(index: 1, startSeconds: 1, endSeconds: 2),
            .init(index: 2, startSeconds: 2, endSeconds: 3),
        ])
        let result = try await ChunkTranscriptionPipeline(
            backend: backend,
            policy: ChunkExecutionPolicy(
                localConcurrency: 1,
                remoteConcurrency: 3,
                maximumAttemptsPerChunk: 1)
        ).transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: plan,
            durationSeconds: 3,
            options: TranscriptionOptions(),
            onEvent: { _ in })

        #expect(await backend.state().location == .local)
        #expect(result.modelId == "local/model@def456")
        #expect(await executionProbe.maximumActive == 1)
        #expect(await preferredProbe.prepareCount == 0)
        #expect(await fallbackProbe.prepareCount == 1)
        await backend.release()
    }

    @Test("prepare reuses a healthy selected backend")
    func repeatedPrepareReusesBackend() async throws {
        let fallbackProbe = SelectionProbe()
        let fallback = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: fallbackProbe)
        let backend = PreferredTranscriptionBackend(fallback: fallback)

        try await backend.prepare()
        try await backend.prepare()

        #expect(await fallbackProbe.prepareCount == 1)
        await backend.release()
    }

    @Test("preferred prepare failure falls back before any chunk starts")
    func prepareFailureFallsBackBeforeFanOut() async throws {
        let preferredProbe = SelectionProbe()
        let fallbackProbe = SelectionProbe()
        let preferredExecution = ChunkBackendProbe()
        let fallbackExecution = ChunkBackendProbe()
        let preferred = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/model@abc123",
            probe: preferredProbe,
            executionProbe: preferredExecution,
            failPrepare: true)
        let fallback = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: fallbackProbe,
            executionProbe: fallbackExecution)
        let backend = PreferredTranscriptionBackend(
            preferred: preferred,
            fallback: fallback)

        let result = try await ChunkTranscriptionPipeline(
            backend: backend,
            policy: ChunkExecutionPolicy(
                localConcurrency: 1,
                remoteConcurrency: 3,
                maximumAttemptsPerChunk: 1)
        ).transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: ChunkPlan(chunks: [
                .init(index: 0, startSeconds: 0, endSeconds: 1),
                .init(index: 1, startSeconds: 1, endSeconds: 2),
            ]),
            durationSeconds: 2,
            options: TranscriptionOptions(),
            onEvent: { _ in })

        #expect(result.modelId == "local/model@def456")
        #expect(await preferredProbe.prepareCount == 1)
        #expect(await fallbackProbe.prepareCount == 1)
        #expect(await preferredExecution.currentActive == 0)
        #expect(await preferredExecution.attempts(for: 0) == 0)
        #expect(await fallbackExecution.maximumActive == 1)
        await backend.release()
    }

    @Test("prepared remote health is frozen without a post-prepare race")
    func preparedStateIsFrozen() async throws {
        let health = FlakyStateProbe()
        let remote = FlakyStateBackend(probe: health)
        let fallback = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: SelectionProbe())
        let backend = PreferredTranscriptionBackend(
            preferred: remote,
            fallback: fallback)

        let result = try await ChunkTranscriptionPipeline(
            backend: backend,
            policy: ChunkExecutionPolicy(maximumAttemptsPerChunk: 1)
        ).transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: ChunkPlan(chunks: [
                .init(index: 0, startSeconds: 0, endSeconds: 1)
            ]),
            durationSeconds: 1,
            options: TranscriptionOptions(),
            onEvent: { _ in })

        #expect(result.modelId == FlakyStateBackend.modelId)
        #expect(await health.stateCalls == 1)
        await backend.release()
    }

    @Test("runtime preference change during a stream applies to the next prepare")
    func runtimeReconfigurationIsRunScoped() async throws {
        let localProbe = SelectionProbe()
        let remoteProbe = SelectionProbe()
        let executionProbe = ChunkBackendProbe()
        let local = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: localProbe,
            executionProbe: executionProbe)
        let remote = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/model@abc123",
            probe: remoteProbe)
        let backend = PreferredTranscriptionBackend(fallback: local)
        try await backend.prepare()

        let streamTask = Task {
            for try await _ in backend.transcribeChunk(
                audio: AudioRef(recordingId: "recording"),
                chunk: .init(index: 0, startSeconds: 0, endSeconds: 1),
                options: TranscriptionOptions())
            {}
        }
        while await executionProbe.currentActive == 0 {
            await Task.yield()
        }
        await backend.setPreferred(remote)
        try await streamTask.value
        try await backend.prepare()

        let state = await backend.state()
        #expect(state.location == .remote)
        #expect(state.modelId == "remote/model@abc123")
        #expect(await localProbe.prepareCount == 1)
        #expect(await remoteProbe.prepareCount == 1)
        await backend.release()
    }

    @Test("preference change after prepare cannot replace the frozen run")
    func preferenceChangeBetweenPrepareAndFirstChunk() async throws {
        let local = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: SelectionProbe())
        let remote = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/model@abc123",
            probe: SelectionProbe())
        let backend = PreferredTranscriptionBackend(fallback: local)

        _ = try await backend.beginTranscriptionRun()
        await backend.setPreferred(remote)
        await backend.release()
        let modelId = try await finishedModelId(
            backend.transcribeChunk(
                audio: AudioRef(recordingId: "recording"),
                chunk: .init(index: 0, startSeconds: 0, endSeconds: 1),
                options: TranscriptionOptions()))

        #expect(modelId == "local/model@def456")
        await backend.endTranscriptionRun()
        _ = try await backend.beginTranscriptionRun()
        #expect(await backend.state().modelId == "remote/model@abc123")
        await backend.endTranscriptionRun()
        await backend.release()
    }

    @Test("preference change in a chunk gap waits for the next prepare")
    func preferenceChangeBetweenChunkBatches() async throws {
        let localProbe = SelectionProbe()
        let local = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: localProbe)
        let remote = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/model@abc123",
            probe: SelectionProbe())
        let backend = PreferredTranscriptionBackend(fallback: local)
        _ = try await backend.beginTranscriptionRun()

        let first = try await finishedModelId(
            backend.transcribeChunk(
                audio: AudioRef(recordingId: "recording"),
                chunk: .init(index: 0, startSeconds: 0, endSeconds: 1),
                options: TranscriptionOptions()))
        await backend.setPreferred(remote)
        await backend.release()
        await #expect(throws: MilkTranscribeError.self) {
            try await backend.prepare()
        }
        #expect(await localProbe.releaseCount == 0)
        let second = try await finishedModelId(
            backend.transcribeChunk(
                audio: AudioRef(recordingId: "recording"),
                chunk: .init(index: 1, startSeconds: 1, endSeconds: 2),
                options: TranscriptionOptions()))

        #expect(first == "local/model@def456")
        #expect(second == "local/model@def456")
        await backend.endTranscriptionRun()
        #expect(await localProbe.releaseCount == 1)
        _ = try await backend.beginTranscriptionRun()
        #expect(await backend.state().modelId == "remote/model@abc123")
        await backend.endTranscriptionRun()
        await backend.release()
    }

    @Test("release targets the backend frozen by the run, not a new preference")
    func releaseUsesCapturedSelection() async throws {
        let fallbackProbe = SelectionProbe()
        let firstRemoteProbe = SelectionProbe()
        let secondRemoteProbe = SelectionProbe()
        let fallback = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: fallbackProbe)
        let firstRemote = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/first@abc123",
            probe: firstRemoteProbe)
        let secondRemote = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/second@def456",
            probe: secondRemoteProbe)
        let backend = PreferredTranscriptionBackend(
            preferred: firstRemote,
            fallback: fallback)

        _ = try await backend.beginTranscriptionRun()
        await backend.setPreferred(secondRemote)
        await backend.release()
        #expect(await firstRemoteProbe.releaseCount == 0)
        #expect(await secondRemoteProbe.releaseCount == 0)
        await backend.endTranscriptionRun()

        #expect(await firstRemoteProbe.releaseCount == 1)
        #expect(await secondRemoteProbe.releaseCount == 0)
    }

    @Test("idle preference changes release and clear the prepared backend immediately")
    func idlePreferenceChangeClearsPreparedBackend() async throws {
        let fallback = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: SelectionProbe())
        let firstProbe = SelectionProbe()
        let secondProbe = SelectionProbe()
        let first = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/first@abc123",
            probe: firstProbe)
        let second = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/second@def456",
            probe: secondProbe)
        let backend = PreferredTranscriptionBackend(
            preferred: first,
            fallback: fallback)

        try await backend.prepare()
        let firstStateCalls = await firstProbe.stateCount
        await backend.setPreferred(second)
        #expect(await firstProbe.releaseCount == 1)
        #expect(await backend.state().modelId == "remote/second@def456")
        #expect(await firstProbe.stateCount == firstStateCalls)

        try await backend.prepare()
        await backend.setPreferred(nil)
        #expect(await secondProbe.releaseCount == 1)
        #expect(await backend.state().modelId == "local/model@def456")
    }

    @Test("preference change cannot race an awaiting prepare and reinstall stale backend")
    func preferenceChangeSerializesWithPrepare() async throws {
        let old = BlockingSelectionBackend(
            modelId: "remote/old@abc123")
        let next = SelectableBackend(
            location: .remote,
            available: true,
            modelId: "remote/new@def456",
            probe: SelectionProbe())
        let fallback = SelectableBackend(
            location: .local,
            available: true,
            modelId: "local/model@def456",
            probe: SelectionProbe())
        let backend = PreferredTranscriptionBackend(
            preferred: old,
            fallback: fallback)
        let preparing = Task { try await backend.prepare() }
        await old.waitUntilStateIsBlocked()

        let unblock = Task {
            try await Task.sleep(for: .milliseconds(20))
            await old.unblockState()
        }
        await backend.setPreferred(next)
        try await unblock.value
        try await preparing.value

        #expect(await old.releaseCount == 1)
        #expect(await backend.state().modelId == "remote/new@def456")
    }

    @Test(
        "runtime remote failure quiesces, resets all partials, then reruns the complete plan locally"
    )
    func runtimeFailureRestartsCompletePlanLocally() async throws {
        let probe = RuntimeFallbackProbe()
        let remote = RuntimeFallbackTestBackend(
            location: .remote,
            modelId: "remote/runtime@abc123",
            behavior: .failChunk(index: 1, delayedCancellationCleanup: true),
            probe: probe)
        let local = RuntimeFallbackTestBackend(
            location: .local,
            modelId: "local/runtime@def456",
            behavior: .succeed,
            probe: probe)
        let router = PreferredTranscriptionBackend(
            preferred: remote,
            fallback: local)
        let resets = RetryProbe()
        let progress = ProgressProbe()
        let plan = ChunkPlan(chunks: [
            .init(index: 0, startSeconds: 0, endSeconds: 1),
            .init(index: 1, startSeconds: 1, endSeconds: 2),
            .init(index: 2, startSeconds: 2, endSeconds: 3),
        ])

        let result = try await ChunkTranscriptionPipeline(
            backend: router,
            policy: ChunkExecutionPolicy(
                localConcurrency: 1,
                remoteConcurrency: 3,
                maximumAttemptsPerChunk: 2)
        ).transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: plan,
            durationSeconds: 3,
            options: TranscriptionOptions(),
            onChunkReset: { await resets.append($0) }
        ) { event in
            if case .progress(let fraction, _) = event {
                await progress.append(fraction)
            }
        }

        // Chunk 1 is reset before its retry, then every currently visible
        // remote chunk is reset after all remote producers have quiesced.
        #expect(await resets.values == [1, 0, 1, 2])
        #expect(await probe.remoteAttempts(for: 1) == 2)
        #expect(await probe.localAttemptedChunks == [0, 1, 2])
        #expect(await probe.localPrepareObservedRemoteActive == false)
        #expect(await probe.activeRemote == 0)
        #expect(result.modelId == "local/runtime@def456")
        #expect(result.segments.map(\.text) == [
            "local 0", "local 1", "local 2",
        ])
        #expect(result.segments.map(\.chunkIndex) == [0, 1, 2])
        let fractions = await progress.values
        #expect(fractions == fractions.sorted())
        #expect(fractions.last == 1)
        await router.release()
    }

    @Test("task cancellation never starts local fallback")
    func taskCancellationDoesNotFallback() async throws {
        let probe = RuntimeFallbackProbe()
        let remote = RuntimeFallbackTestBackend(
            location: .remote,
            modelId: "remote/cancel@abc123",
            behavior: .holdUntilCancelled(delayedCancellationCleanup: true),
            probe: probe)
        let local = RuntimeFallbackTestBackend(
            location: .local,
            modelId: "local/cancel@def456",
            behavior: .succeed,
            probe: probe)
        let router = PreferredTranscriptionBackend(
            preferred: remote,
            fallback: local)
        let task = Task {
            try await ChunkTranscriptionPipeline(
                backend: router,
                policy: ChunkExecutionPolicy(
                    remoteConcurrency: 2,
                    maximumAttemptsPerChunk: 2)
            ).transcribe(
                audio: AudioRef(recordingId: "recording"),
                plan: ChunkPlan(chunks: [
                    .init(index: 0, startSeconds: 0, endSeconds: 1),
                    .init(index: 1, startSeconds: 1, endSeconds: 2),
                ]),
                durationSeconds: 2,
                options: TranscriptionOptions(),
                onEvent: { _ in })
        }
        await probe.waitUntilRemoteIsActive()

        task.cancel()
        await #expect(throws: CancellationError.self) {
            try await task.value
        }

        #expect(await probe.localPrepareCount == 0)
        #expect(await probe.localAttemptedChunks.isEmpty)
        await router.release()
    }

    @Test("URL cancellation never starts local fallback")
    func urlCancellationDoesNotFallback() async throws {
        let probe = RuntimeFallbackProbe()
        let remote = RuntimeFallbackTestBackend(
            location: .remote,
            modelId: "remote/url-cancel@abc123",
            behavior: .urlCancelled,
            probe: probe)
        let local = RuntimeFallbackTestBackend(
            location: .local,
            modelId: "local/url-cancel@def456",
            behavior: .succeed,
            probe: probe)
        let router = PreferredTranscriptionBackend(
            preferred: remote,
            fallback: local)

        await #expect(throws: CancellationError.self) {
            try await ChunkTranscriptionPipeline(
                backend: router,
                policy: ChunkExecutionPolicy(maximumAttemptsPerChunk: 2)
            ).transcribe(
                audio: AudioRef(recordingId: "recording"),
                plan: ChunkPlan(chunks: [
                    .init(index: 0, startSeconds: 0, endSeconds: 1)
                ]),
                durationSeconds: 1,
                options: TranscriptionOptions(),
                onEvent: { _ in })
        }

        #expect(await probe.remoteAttempts(for: 0) == 1)
        #expect(await probe.localPrepareCount == 0)
        await router.release()
    }

    @Test("local fallback failure is propagated after remote output is discarded")
    func localFallbackFailurePropagates() async throws {
        let probe = RuntimeFallbackProbe()
        let remote = RuntimeFallbackTestBackend(
            location: .remote,
            modelId: "remote/failure@abc123",
            behavior: .failChunk(
                index: 0,
                delayedCancellationCleanup: false),
            probe: probe)
        let local = RuntimeFallbackTestBackend(
            location: .local,
            modelId: "local/failure@def456",
            behavior: .failEveryChunk,
            probe: probe)
        let router = PreferredTranscriptionBackend(
            preferred: remote,
            fallback: local)

        await #expect(throws: RuntimeFallbackError.localFailure) {
            try await ChunkTranscriptionPipeline(
                backend: router,
                policy: ChunkExecutionPolicy(maximumAttemptsPerChunk: 1)
            ).transcribe(
                audio: AudioRef(recordingId: "recording"),
                plan: ChunkPlan(chunks: [
                    .init(index: 0, startSeconds: 0, endSeconds: 1)
                ]),
                durationSeconds: 1,
                options: TranscriptionOptions(),
                onEvent: { _ in })
        }

        #expect(await probe.localAttemptedChunks == [0])
        await router.release()
    }

    @Test("preflight fallback is run-scoped and retries a recovered remote next run")
    func preflightFallbackRetriesRemoteNextRun() async throws {
        let probe = RuntimeFallbackProbe(remoteAvailable: false)
        let remote = RuntimeFallbackTestBackend(
            location: .remote,
            modelId: "remote/recovered@abc123",
            behavior: .succeed,
            probe: probe)
        let local = RuntimeFallbackTestBackend(
            location: .local,
            modelId: "local/preflight@def456",
            behavior: .succeed,
            probe: probe)
        let router = PreferredTranscriptionBackend(
            preferred: remote,
            fallback: local)
        let pipeline = ChunkTranscriptionPipeline(
            backend: router,
            policy: ChunkExecutionPolicy(maximumAttemptsPerChunk: 1))
        let plan = ChunkPlan(chunks: [
            .init(index: 0, startSeconds: 0, endSeconds: 1)
        ])

        let first = try await pipeline.transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: plan,
            durationSeconds: 1,
            options: TranscriptionOptions(),
            onEvent: { _ in })
        await probe.setRemoteAvailable(true)
        let second = try await pipeline.transcribe(
            audio: AudioRef(recordingId: "recording"),
            plan: plan,
            durationSeconds: 1,
            options: TranscriptionOptions(),
            onEvent: { _ in })

        #expect(first.modelId == "local/preflight@def456")
        #expect(second.modelId == "remote/recovered@abc123")
        #expect(await probe.localPrepareCount == 1)
        #expect(await probe.remotePrepareCount == 1)
        await router.release()
    }

    @Test("partial preview is chunk-ordered and retry reset removes stale output")
    func partialPreviewOrderingAndReset() {
        var preview = PartialSegmentPreview()
        preview.append([
            MossSegment(
                start: 0.2, end: 0.4, speakerLabel: "S01",
                text: "later", chunkIndex: 2),
            MossSegment(
                start: 0.3, end: 0.5, speakerLabel: "S01",
                text: "middle", chunkIndex: 1),
        ])
        preview.append([
            MossSegment(
                start: 0.1, end: 0.2, speakerLabel: "S01",
                text: "first", chunkIndex: 0)
        ])

        #expect(preview.segments.map(\.text) == ["first", "middle", "later"])
        preview.reset(chunkIndex: 1)
        #expect(preview.segments.map(\.text) == ["first", "later"])
    }

    private func finishedModelId(
        _ stream: AsyncThrowingStream<EngineEvent, Error>
    ) async throws -> String? {
        var modelId: String?
        for try await event in stream {
            if case .finished(let result) = event {
                modelId = result.modelId
            }
        }
        return modelId
    }
}

private enum RuntimeFallbackError: Error, Equatable {
    case remoteFailure
    case localFailure
}

private enum RuntimeFallbackBehavior: Sendable {
    case succeed
    case failChunk(index: Int, delayedCancellationCleanup: Bool)
    case failEveryChunk
    case holdUntilCancelled(delayedCancellationCleanup: Bool)
    case urlCancelled
}

private struct RuntimeFallbackTestBackend: TranscriptionBackend,
    TranscriptionRunQuiescing
{
    let location: ComputeLocation
    let modelId: String
    let behavior: RuntimeFallbackBehavior
    let probe: RuntimeFallbackProbe
    private let operations = TestOperationRegistry()

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable:
                location == .remote
                ? await probe.remoteAvailable
                : true,
            modelId: modelId,
            needsDownload: false)
    }

    func prepare() async throws {
        await probe.recordPrepare(location: location)
    }

    func release() async {
        await probe.recordRelease(location: location)
    }

    func awaitTranscriptionQuiescence() async {
        await operations.waitForQuiescence()
    }

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            operations.begin()
            let task = Task {
                defer { operations.end() }
                let attempt = await probe.begin(
                    location: location,
                    chunkIndex: chunk.index)
                let segment = MossSegment(
                    start: 0.1,
                    end: 0.8,
                    speakerLabel: "S01",
                    text:
                        location == .remote
                        ? "remote \(chunk.index)"
                        : "local \(chunk.index)")
                do {
                    continuation.yield(.partial(segments: [segment]))
                    switch behavior {
                    case .succeed:
                        try await Task.sleep(for: .milliseconds(5))
                    case .failChunk(
                        let failingIndex,
                        _
                    ):
                        if chunk.index == failingIndex {
                            try await Task.sleep(for: .milliseconds(20))
                            throw RuntimeFallbackError.remoteFailure
                        }
                        try await Task.sleep(for: .milliseconds(5))
                    case .failEveryChunk:
                        try await Task.sleep(for: .milliseconds(5))
                        throw RuntimeFallbackError.localFailure
                    case .holdUntilCancelled:
                        while true {
                            try await Task.sleep(for: .seconds(60))
                        }
                    case .urlCancelled:
                        throw URLError(.cancelled)
                    }
                    continuation.yield(
                        .progress(
                            fraction: min(Double(attempt) * 0.25, 0.75),
                            detail: nil))
                    continuation.yield(
                        .finished(
                            TranscriptionResult(
                                segments: [segment],
                                fullText: segment.text,
                                modelId: modelId)))
                    await probe.end(location: location)
                    continuation.finish()
                } catch {
                    if case .failChunk(_, let delayed) = behavior,
                        delayed,
                        error is CancellationError
                    {
                        await noncancellableDelay(milliseconds: 50)
                    }
                    if case .holdUntilCancelled(let delayed) = behavior,
                        delayed
                    {
                        await noncancellableDelay(milliseconds: 50)
                    }
                    await probe.end(location: location)
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

private actor RuntimeFallbackProbe {
    private var remoteIsAvailable: Bool
    private(set) var remotePrepareCount = 0
    private(set) var localPrepareCount = 0
    private(set) var remoteReleaseCount = 0
    private(set) var localReleaseCount = 0
    private(set) var activeRemote = 0
    private(set) var localPrepareObservedRemoteActive = false
    private var remoteAttemptCounts: [Int: Int] = [:]
    private(set) var localAttemptedChunks: [Int] = []

    init(remoteAvailable: Bool = true) {
        self.remoteIsAvailable = remoteAvailable
    }

    var remoteAvailable: Bool {
        remoteIsAvailable
    }

    func setRemoteAvailable(_ available: Bool) {
        remoteIsAvailable = available
    }

    func recordPrepare(location: ComputeLocation) {
        switch location {
        case .remote:
            remotePrepareCount += 1
        case .local:
            localPrepareCount += 1
            localPrepareObservedRemoteActive = activeRemote > 0
        }
    }

    func recordRelease(location: ComputeLocation) {
        switch location {
        case .remote:
            remoteReleaseCount += 1
        case .local:
            localReleaseCount += 1
        }
    }

    func begin(location: ComputeLocation, chunkIndex: Int) -> Int {
        switch location {
        case .remote:
            activeRemote += 1
            remoteAttemptCounts[chunkIndex, default: 0] += 1
            return remoteAttemptCounts[chunkIndex, default: 0]
        case .local:
            localAttemptedChunks.append(chunkIndex)
            return localAttemptedChunks.filter { $0 == chunkIndex }.count
        }
    }

    func end(location: ComputeLocation) {
        if location == .remote {
            activeRemote -= 1
        }
    }

    func remoteAttempts(for chunkIndex: Int) -> Int {
        remoteAttemptCounts[chunkIndex, default: 0]
    }

    func waitUntilRemoteIsActive() async {
        while activeRemote == 0 {
            await Task.yield()
        }
    }
}

private final class TestOperationRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var activeCount = 0
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func begin() {
        lock.lock()
        activeCount += 1
        lock.unlock()
    }

    func end() {
        let pending: [CheckedContinuation<Void, Never>]
        lock.lock()
        activeCount -= 1
        if activeCount == 0 {
            pending = waiters
            waiters.removeAll()
        } else {
            pending = []
        }
        lock.unlock()
        for waiter in pending {
            waiter.resume()
        }
    }

    func waitForQuiescence() async {
        await withCheckedContinuation { continuation in
            lock.lock()
            if activeCount == 0 {
                lock.unlock()
                continuation.resume()
            } else {
                waiters.append(continuation)
                lock.unlock()
            }
        }
    }
}

private func noncancellableDelay(milliseconds: Int) async {
    await withCheckedContinuation { continuation in
        DispatchQueue.global().asyncAfter(
            deadline: .now() + .milliseconds(milliseconds)
        ) {
            continuation.resume()
        }
    }
}

private struct PipelineMockBackend: TranscriptionBackend {
    static let modelId = "test/transcription@abc123"

    let location: ComputeLocation
    let probe: ChunkBackendProbe
    let failFirstAttemptFor: Set<Int>

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: true,
            modelId: Self.modelId,
            needsDownload: false)
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                let attempt = await probe.begin(chunkIndex: chunk.index)
                do {
                    try await Task.sleep(for: .milliseconds(20))
                    let segment = MossSegment(
                        start: 0.1,
                        end: 0.8,
                        speakerLabel: "S01",
                        text: "chunk \(chunk.index)")
                    continuation.yield(.partial(segments: [segment]))
                    if attempt == 1, failFirstAttemptFor.contains(chunk.index) {
                        throw PipelineMockError.firstAttempt
                    }
                    continuation.yield(.progress(fraction: 0.5, detail: nil))
                    continuation.yield(
                        .finished(
                            TranscriptionResult(
                                segments: [segment],
                                fullText: segment.text,
                                modelId: Self.modelId)))
                    await probe.end()
                    continuation.finish()
                } catch {
                    await probe.end()
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

private enum PipelineMockError: Error {
    case firstAttempt
    case prepareFailed
}

private actor ChunkBackendProbe {
    private var active = 0
    private(set) var maximumActive = 0
    private var attemptCount: [Int: Int] = [:]
    var currentActive: Int { active }

    func begin(chunkIndex: Int) -> Int {
        active += 1
        maximumActive = max(maximumActive, active)
        attemptCount[chunkIndex, default: 0] += 1
        return attemptCount[chunkIndex, default: 0]
    }

    func end() {
        active -= 1
    }

    func attempts(for chunkIndex: Int) -> Int {
        attemptCount[chunkIndex, default: 0]
    }
}

private actor ProgressProbe {
    private(set) var values: [Double] = []

    func append(_ value: Double) {
        values.append(value)
    }
}

private actor RetryProbe {
    private(set) var values: [Int] = []

    func append(_ value: Int) {
        values.append(value)
    }
}

private actor SelectionProbe {
    private(set) var prepareCount = 0
    private(set) var releaseCount = 0
    private(set) var stateCount = 0

    func checkedState() {
        stateCount += 1
    }

    func prepared() {
        prepareCount += 1
    }

    func released() {
        releaseCount += 1
    }
}

private struct SelectableBackend: TranscriptionBackend {
    let location: ComputeLocation
    let available: Bool
    let modelId: String
    let probe: SelectionProbe
    var executionProbe: ChunkBackendProbe?
    var failPrepare = false

    func state() async -> BackendState {
        await probe.checkedState()
        return BackendState(
            location: location,
            isAvailable: available,
            modelId: modelId,
            needsDownload: false)
    }

    func prepare() async throws {
        await probe.prepared()
        if failPrepare {
            throw PipelineMockError.prepareFailed
        }
    }

    func release() async {
        await probe.released()
    }

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                if let executionProbe {
                    _ = await executionProbe.begin(chunkIndex: chunk.index)
                }
                do {
                    try await Task.sleep(for: .milliseconds(20))
                    continuation.yield(
                        .finished(
                            TranscriptionResult(
                                segments: [
                                    MossSegment(
                                        start: 0,
                                        end: 0.5,
                                        speakerLabel: "S01",
                                        text: "selected")
                                ],
                                fullText: "selected",
                                modelId: modelId)))
                    if let executionProbe {
                        await executionProbe.end()
                    }
                    continuation.finish()
                } catch {
                    if let executionProbe {
                        await executionProbe.end()
                    }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

private actor BlockingSelectionBackend: TranscriptionBackend {
    nonisolated let location = ComputeLocation.remote
    nonisolated let modelId: String
    private var stateBlocked = false
    private var stateBlockContinuation: CheckedContinuation<Void, Never>?
    private(set) var releaseCount = 0

    init(modelId: String) {
        self.modelId = modelId
    }

    func state() async -> BackendState {
        if !stateBlocked {
            stateBlocked = true
            await withCheckedContinuation { continuation in
                stateBlockContinuation = continuation
            }
        }
        return BackendState(
            location: .remote,
            isAvailable: true,
            modelId: modelId,
            needsDownload: false)
    }

    func waitUntilStateIsBlocked() async {
        while !stateBlocked || stateBlockContinuation == nil {
            await Task.yield()
        }
    }

    func unblockState() {
        let continuation = stateBlockContinuation
        stateBlockContinuation = nil
        continuation?.resume()
    }

    func prepare() async throws {}

    func release() async {
        releaseCount += 1
    }

    nonisolated func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
}

private actor FlakyStateProbe {
    private(set) var stateCalls = 0

    func nextAvailability() -> Bool {
        stateCalls += 1
        return stateCalls == 1
    }
}

private struct FlakyStateBackend: TranscriptionBackend {
    static let modelId = "remote/flaky@abc123"

    let location = ComputeLocation.remote
    let probe: FlakyStateProbe

    func state() async -> BackendState {
        BackendState(
            location: .remote,
            isAvailable: await probe.nextAvailability(),
            modelId: Self.modelId,
            needsDownload: false,
            unavailableReason: "transient health failure")
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: [
                            MossSegment(
                                start: 0,
                                end: 0.5,
                                speakerLabel: "S01",
                                text: "remote")
                        ],
                        fullText: "remote",
                        modelId: Self.modelId)))
            continuation.finish()
        }
    }
}
