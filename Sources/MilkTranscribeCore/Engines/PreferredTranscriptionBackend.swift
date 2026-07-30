import Foundation

/// Selects one backend for an entire transcription run.
///
/// Preparation failures select local before fan-out. A remote runtime failure
/// can transition the run to local only after the orchestrator has quiesced all
/// remote chunks and discarded their partial output.
public actor PreferredTranscriptionBackend: TranscriptionBackend {
    /// Reserve the local scheduler lane because every run can fall back to it.
    /// `state().location` remains the authority for chunk fan-out after prepare.
    public nonisolated let location = ComputeLocation.local

    private var preferred: (any TranscriptionBackend)?
    private let fallback: any TranscriptionBackend
    private var preparedBackend: (any TranscriptionBackend)?
    private var frozenPreparedState: BackendState?
    private var activeStreams = 0
    private var preferenceVersion = 0
    private var preparedPreferenceVersion: Int?
    private var runActive = false
    private var releasePending = false
    private var streamDrainWaiters: [CheckedContinuation<Void, Never>] = []
    private var lifecycleOperationActive = false
    private var lifecycleWaiters: [CheckedContinuation<Void, Never>] = []

    public init(
        preferred: any TranscriptionBackend,
        fallback: any TranscriptionBackend
    ) {
        precondition(
            fallback.location == .local,
            "PreferredTranscriptionBackend requires a local fallback")
        self.preferred = preferred
        self.fallback = fallback
    }

    /// Creates a local-only router that can receive a preferred backend at
    /// runtime. Configuration changes are applied by the next `prepare()`;
    /// streams already in flight keep the backend selected for their run.
    public init(fallback: any TranscriptionBackend) {
        precondition(
            fallback.location == .local,
            "PreferredTranscriptionBackend requires a local fallback")
        self.preferred = nil
        self.fallback = fallback
    }

    public func setPreferred(_ preferred: (any TranscriptionBackend)?) async {
        await acquireLifecycleOperation()
        defer { releaseLifecycleOperation() }
        self.preferred = preferred
        preferenceVersion += 1
        guard !runActive, activeStreams == 0 else { return }
        releasePending = false
        let previous = clearPreparedBackend()
        if let previous {
            await previous.release()
        }
    }

    public func state() async -> BackendState {
        await acquireLifecycleOperation()
        defer { releaseLifecycleOperation() }
        if runActive, let frozenPreparedState {
            return frozenPreparedState
        }
        if let preparedBackend {
            return await preparedBackend.state()
        }
        if let preferred {
            let preferredState = await preferred.state()
            if preferredState.isAvailable {
                return preferredState
            }
        }
        return await fallback.state()
    }

    public func prepare() async throws {
        await acquireLifecycleOperation()
        defer { releaseLifecycleOperation() }
        guard !runActive else {
            throw MilkTranscribeError.invalidInput(
                "不可在 transcription run 執行中重新 prepare backend")
        }
        try await prepareSelectionWithLifecycleAccess()
    }

    private func prepareSelectionWithLifecycleAccess() async throws {
        guard activeStreams == 0 else {
            throw MilkTranscribeError.invalidInput(
                "不可在轉錄區塊仍執行時重新選擇 compute backend")
        }
        let selectionVersion = preferenceVersion
        let preferredForSelection = preferred
        if let preparedBackend,
            preparedPreferenceVersion == selectionVersion
        {
            let state = await preparedBackend.state()
            if state.isAvailable {
                frozenPreparedState = state
                return
            }
        }
        if let previous = preparedBackend {
            self.preparedBackend = nil
            preparedPreferenceVersion = nil
            frozenPreparedState = nil
            await previous.release()
        }
        if let preferredForSelection {
            let preferredState = await preferredForSelection.state()
            if preferredState.isAvailable {
                do {
                    try await preferredForSelection.prepare()
                    preparedBackend = preferredForSelection
                    preparedPreferenceVersion = selectionVersion
                    frozenPreparedState = preferredState
                    return
                } catch {
                    // Preparation is the last remote operation before fan-out.
                    // A failure here selects local for the complete run.
                    await preferredForSelection.release()
                }
            }
        }
        try await fallback.prepare()
        let fallbackState = await fallback.state()
        guard fallbackState.isAvailable else {
            await fallback.release()
            throw MilkTranscribeError.invalidInput(
                fallbackState.unavailableReason
                    ?? "local transcription backend 不可用")
        }
        preparedBackend = fallback
        // A configured preferred backend is retried on the next run. A
        // local-only router can safely reuse its already-prepared fallback.
        preparedPreferenceVersion =
            preferredForSelection == nil ? selectionVersion : nil
        frozenPreparedState = fallbackState
    }

    public func beginTranscriptionRun() async throws -> BackendState {
        await acquireLifecycleOperation()
        defer { releaseLifecycleOperation() }
        guard !runActive else {
            throw MilkTranscribeError.invalidInput("transcription backend 已有執行中的 run")
        }
        runActive = true
        do {
            try await prepareSelectionWithLifecycleAccess()
            guard preparedBackend != nil else {
                throw MilkTranscribeError.invalidInput(
                    "transcription backend 尚未 prepare")
            }
            guard let frozenPreparedState else {
                throw MilkTranscribeError.invalidInput(
                    "transcription backend 缺少 prepared state")
            }
            return frozenPreparedState
        } catch {
            runActive = false
            if releasePending {
                await releasePreparedResourcesWithLifecycleAccess()
            }
            throw error
        }
    }

    public func endTranscriptionRun() async {
        await acquireLifecycleOperation()
        defer { releaseLifecycleOperation() }
        guard runActive else { return }
        runActive = false
        if releasePending {
            await releasePreparedResourcesWithLifecycleAccess()
        }
    }

    public func recoverTranscriptionRun(
        from failedState: BackendState
    ) async throws -> BackendState? {
        await acquireLifecycleOperation()
        defer { releaseLifecycleOperation() }
        try Task.checkCancellation()
        guard runActive else {
            throw MilkTranscribeError.invalidInput(
                "transcription backend 沒有執行中的 run")
        }
        guard failedState.location == .remote else { return nil }
        guard frozenPreparedState == failedState,
            let failedBackend = preparedBackend
        else {
            throw MilkTranscribeError.invalidInput(
                "transcription backend 的 failed state 與目前 run 不一致")
        }
        await waitForStreamsToDrain()
        try Task.checkCancellation()
        guard
            let quiescingBackend =
                failedBackend as? any TranscriptionRunQuiescing
        else {
            throw MilkTranscribeError.invalidInput(
                "remote transcription backend 無法證明 cancellation cleanup 已完成")
        }
        try await quiescingBackend.awaitTranscriptionQuiescence()
        try Task.checkCancellation()

        preparedBackend = nil
        preparedPreferenceVersion = nil
        frozenPreparedState = nil
        await failedBackend.release()

        do {
            try Task.checkCancellation()
            try await fallback.prepare()
            try Task.checkCancellation()
            let fallbackState = await fallback.state()
            guard fallbackState.location == .local else {
                throw MilkTranscribeError.invalidInput(
                    "transcription fallback 必須在本機執行")
            }
            guard fallbackState.isAvailable else {
                throw MilkTranscribeError.invalidInput(
                    fallbackState.unavailableReason
                        ?? "local transcription backend 不可用")
            }
            preparedBackend = fallback
            // Runtime fallback is scoped to this run. The next run reevaluates
            // the preferred backend instead of silently pinning local forever.
            preparedPreferenceVersion = nil
            frozenPreparedState = fallbackState
            return fallbackState
        } catch {
            await fallback.release()
            throw error
        }
    }

    public func release() async {
        await acquireLifecycleOperation()
        defer { releaseLifecycleOperation() }
        if runActive || activeStreams > 0 {
            releasePending = true
            return
        }
        await releasePreparedResourcesWithLifecycleAccess()
    }

    private func releasePreparedResourcesWithLifecycleAccess() async {
        releasePending = false
        let selected = clearPreparedBackend()
        if let selected {
            await selected.release()
        }
    }

    private func clearPreparedBackend() -> (any TranscriptionBackend)? {
        let selected = preparedBackend
        preparedBackend = nil
        preparedPreferenceVersion = nil
        frozenPreparedState = nil
        return selected
    }

    public nonisolated func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                var acquired = false
                do {
                    let backend = try await self.acquirePreparedBackend()
                    acquired = true
                    for try await event in backend.transcribeChunk(
                        audio: audio,
                        chunk: chunk,
                        options: options)
                    {
                        try Task.checkCancellation()
                        continuation.yield(event)
                    }
                    await self.releaseStream()
                    acquired = false
                    continuation.finish()
                } catch {
                    if acquired {
                        await self.releaseStream()
                    }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func acquirePreparedBackend() throws -> any TranscriptionBackend {
        guard let preparedBackend else {
            throw MilkTranscribeError.invalidInput(
                "transcription backend 尚未 prepare")
        }
        activeStreams += 1
        return preparedBackend
    }

    private func releaseStream() async {
        activeStreams -= 1
        if activeStreams == 0 {
            let waiters = streamDrainWaiters
            streamDrainWaiters.removeAll()
            for waiter in waiters {
                waiter.resume()
            }
        }
        if activeStreams == 0, !runActive, releasePending {
            await acquireLifecycleOperation()
            defer { releaseLifecycleOperation() }
            if activeStreams == 0, !runActive, releasePending {
                await releasePreparedResourcesWithLifecycleAccess()
            }
        }
    }

    private func waitForStreamsToDrain() async {
        guard activeStreams > 0 else { return }
        await withCheckedContinuation { continuation in
            streamDrainWaiters.append(continuation)
        }
    }

    /// Actor methods are reentrant at every backend await. This lease keeps
    /// preference, prepare, release, and recovery transitions serialized so a
    /// stale selection can never be installed after `setPreferred` returns.
    private func acquireLifecycleOperation() async {
        guard lifecycleOperationActive else {
            lifecycleOperationActive = true
            return
        }
        await withCheckedContinuation { continuation in
            lifecycleWaiters.append(continuation)
        }
    }

    private func releaseLifecycleOperation() {
        guard !lifecycleWaiters.isEmpty else {
            lifecycleOperationActive = false
            return
        }
        lifecycleWaiters.removeFirst().resume()
    }
}
