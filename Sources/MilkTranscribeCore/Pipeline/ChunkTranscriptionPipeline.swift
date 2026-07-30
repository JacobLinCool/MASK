import Foundation
import MilkTranscribeData

public struct ChunkExecutionPolicy: Sendable, Equatable {
    public var localConcurrency: Int
    public var remoteConcurrency: Int
    public var maximumAttemptsPerChunk: Int

    public init(
        localConcurrency: Int = 1,
        remoteConcurrency: Int = 6,
        maximumAttemptsPerChunk: Int = 2
    ) {
        precondition(localConcurrency > 0)
        precondition(remoteConcurrency > 0)
        precondition(maximumAttemptsPerChunk > 0)
        self.localConcurrency = localConcurrency
        self.remoteConcurrency = remoteConcurrency
        self.maximumAttemptsPerChunk = maximumAttemptsPerChunk
    }
}

/// Executes the planner-visible units, while the backend remains responsible only
/// for one chunk. Offsets, chunk indices, ordering, progress, and retry live here.
public struct ChunkTranscriptionPipeline: Sendable {
    private let backend: any TranscriptionBackend
    private let policy: ChunkExecutionPolicy

    public init(
        backend: any TranscriptionBackend,
        policy: ChunkExecutionPolicy = ChunkExecutionPolicy()
    ) {
        self.backend = backend
        self.policy = policy
    }

    public func transcribe(
        audio: AudioRef,
        plan: ChunkPlan,
        durationSeconds: Double,
        options: TranscriptionOptions,
        onChunkReset: @escaping @Sendable (Int) async -> Void = { _ in },
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> TranscriptionResult {
        _ = try audio.validated()
        _ = try plan.validated(durationSeconds: durationSeconds)
        let preparedState = try await backend.beginTranscriptionRun()
        let progress = RunProgressReporter()
        let partials = VisibleChunkPartials()
        do {
            let initialCeiling = preparedState.location == .remote ? 0.9 : 1
            let result: TranscriptionResult
            do {
                result = try await transcribePreparedRun(
                    audio: audio,
                    plan: plan,
                    options: options,
                    preparedState: preparedState,
                    progressRange: 0...initialCeiling,
                    progress: progress,
                    partials: partials,
                    onChunkReset: onChunkReset,
                    onEvent: onEvent)
            } catch {
                if Self.isCancellation(error) {
                    throw CancellationError()
                }
                guard preparedState.location == .remote else {
                    throw error
                }

                // `transcribePreparedRun` does not return until its throwing
                // task group has cancelled and awaited every remote chunk.
                await Self.resetVisiblePartials(
                    partials,
                    onChunkReset: onChunkReset)
                guard
                    let fallbackState =
                        try await backend.recoverTranscriptionRun(
                            from: preparedState)
                else {
                    throw error
                }
                guard fallbackState.location == .local else {
                    throw MilkTranscribeError.invalidInput(
                        "runtime transcription fallback 必須在本機執行")
                }
                let fallbackFloor = await progress.current
                result = try await transcribePreparedRun(
                    audio: audio,
                    plan: plan,
                    options: options,
                    preparedState: fallbackState,
                    progressRange: fallbackFloor...1,
                    progress: progress,
                    partials: partials,
                    onChunkReset: onChunkReset,
                    onEvent: onEvent)
            }
            await progress.complete(onEvent: onEvent)
            await backend.endTranscriptionRun()
            return result
        } catch {
            await Self.resetVisiblePartials(
                partials,
                onChunkReset: onChunkReset)
            await backend.endTranscriptionRun()
            if Self.isCancellation(error) {
                throw CancellationError()
            }
            throw error
        }
    }

    private func transcribePreparedRun(
        audio: AudioRef,
        plan: ChunkPlan,
        options: TranscriptionOptions,
        preparedState: BackendState,
        progressRange: ClosedRange<Double>,
        progress: RunProgressReporter,
        partials: VisibleChunkPartials,
        onChunkReset: @escaping @Sendable (Int) async -> Void,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> TranscriptionResult {
        guard preparedState.isAvailable else {
            throw MilkTranscribeError.invalidInput(
                preparedState.unavailableReason
                    ?? String(localized: "轉錄後端目前不可用"))
        }
        try ModelIdentifier.requireCurrent(preparedState.modelId)
        let concurrency =
            preparedState.location == .remote
            ? policy.remoteConcurrency
            : policy.localConcurrency
        let chunkProgress = ChunkProgressAccumulator(
            chunks: plan.chunks,
            range: progressRange,
            reporter: progress)
        let backend = self.backend
        let maximumAttempts = policy.maximumAttemptsPerChunk
        var results: [Int: TranscriptionResult] = [:]

        try await withThrowingTaskGroup(of: ChunkOutcome.self) { group in
            var next = 0

            func addNext() {
                guard next < plan.chunks.count else { return }
                let chunk = plan.chunks[next]
                next += 1
                group.addTask {
                    try await Self.transcribeChunk(
                        backend: backend,
                        audio: audio,
                        chunk: chunk,
                        options: options,
                        maximumAttempts: maximumAttempts,
                        progress: chunkProgress,
                        partials: partials,
                        onChunkReset: onChunkReset,
                        onEvent: onEvent)
                }
            }

            for _ in 0..<min(concurrency, plan.chunks.count) {
                addNext()
            }
            do {
                while let outcome = try await group.next() {
                    results[outcome.index] = outcome.result
                    addNext()
                }
            } catch {
                group.cancelAll()
                while !group.isEmpty {
                    _ = try? await group.next()
                }
                if Task.isCancelled {
                    throw CancellationError()
                }
                throw error
            }
        }

        let ordered = try plan.chunks.map { chunk in
            guard let result = results[chunk.index] else {
                throw MilkTranscribeError.engineReturnedNoResult
            }
            return result
        }
        guard let modelId = ordered.first?.modelId else {
            throw MilkTranscribeError.engineReturnedNoResult
        }
        try ModelIdentifier.requireCurrent(modelId)
        guard ordered.allSatisfy({ $0.modelId == modelId }) else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        guard modelId == preparedState.modelId else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }

        let segments = zip(plan.chunks, ordered).flatMap { chunk, result in
            result.segments.map { Self.locate($0, in: chunk) }
        }
        guard !segments.isEmpty else { throw MilkTranscribeError.engineReturnedNoResult }

        let totalTokens = ordered.compactMap(\.stats?.totalTokens).reduce(0, +)
        let totalTime = ordered.compactMap(\.stats?.totalTime).reduce(0, +)
        let peakMemory = ordered.compactMap(\.stats?.peakMemoryGB).max()
        let hasStats = ordered.contains { $0.stats != nil }
        return TranscriptionResult(
            segments: segments,
            fullText: ordered.map(\.fullText).filter { !$0.isEmpty }.joined(separator: "\n"),
            language: ordered.compactMap(\.language).first,
            stats: hasStats
                ? EngineStats(
                    totalTokens: totalTokens,
                    tokensPerSecond: totalTime > 0 ? Double(totalTokens) / totalTime : nil,
                    totalTime: totalTime,
                    peakMemoryGB: peakMemory)
                : nil,
            modelId: modelId)
    }

    private static func transcribeChunk(
        backend: any TranscriptionBackend,
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions,
        maximumAttempts: Int,
        progress: ChunkProgressAccumulator,
        partials: VisibleChunkPartials,
        onChunkReset: @escaping @Sendable (Int) async -> Void,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> ChunkOutcome {
        var lastError: Error?
        for attempt in 1...maximumAttempts {
            do {
                var finished: TranscriptionResult?
                for try await event in backend.transcribeChunk(
                    audio: audio, chunk: chunk, options: options)
                {
                    try Task.checkCancellation()
                    switch event {
                    case .progress(let fraction, let detail):
                        await progress.publish(
                            chunkIndex: chunk.index,
                            fraction: fraction,
                            detail: detail
                                ?? String(
                                    localized:
                                        "區塊 \(chunk.index + 1)/\(progress.count)"),
                            onEvent: onEvent)
                    case .partial(let segments):
                        let located = try segments.map {
                            try validatedAndLocated($0, in: chunk)
                        }
                        if !located.isEmpty {
                            await partials.markVisible(chunk.index)
                            await onEvent(.partial(segments: located))
                        }
                    case .finished(let result):
                        guard finished == nil else {
                            throw MilkTranscribeError.engineReturnedNoResult
                        }
                        for segment in result.segments {
                            _ = try validatedAndLocated(segment, in: chunk)
                        }
                        finished = result
                    }
                }
                guard let finished else { throw MilkTranscribeError.engineReturnedNoResult }
                await progress.publish(
                    chunkIndex: chunk.index,
                    fraction: 1,
                    detail: nil,
                    onEvent: onEvent)
                return ChunkOutcome(index: chunk.index, result: finished)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                if isCancellation(error) {
                    throw CancellationError()
                }
                lastError = error
                if attempt < maximumAttempts {
                    await partials.reset(chunk.index)
                    await onChunkReset(chunk.index)
                    await progress.reset(chunkIndex: chunk.index)
                }
            }
        }
        throw lastError ?? MilkTranscribeError.engineReturnedNoResult
    }

    private static func resetVisiblePartials(
        _ partials: VisibleChunkPartials,
        onChunkReset: @escaping @Sendable (Int) async -> Void
    ) async {
        for chunkIndex in await partials.takeAllVisible() {
            await onChunkReset(chunkIndex)
        }
    }

    private static func isCancellation(_ error: Error) -> Bool {
        if error is CancellationError || Task.isCancelled {
            return true
        }
        return (error as? URLError)?.code == .cancelled
    }

    private static func validatedAndLocated(
        _ segment: MossSegment,
        in chunk: ChunkPlan.Chunk
    ) throws -> MossSegment {
        let tolerance = 0.25
        let duration = chunk.durationSeconds
        guard segment.start.isFinite, segment.end.isFinite,
            segment.start >= -tolerance,
            segment.end >= segment.start,
            segment.end <= duration + tolerance
        else {
            throw MilkTranscribeError.engineReturnedNoResult
        }
        return locate(segment, in: chunk)
    }

    private static func locate(
        _ segment: MossSegment,
        in chunk: ChunkPlan.Chunk
    ) -> MossSegment {
        var located = segment
        located.start += chunk.startSeconds
        located.end += chunk.startSeconds
        located.chunkIndex = chunk.index
        return located
    }
}

private struct ChunkOutcome: Sendable {
    var index: Int
    var result: TranscriptionResult
}

private actor ChunkProgressAccumulator {
    let count: Int
    private let durations: [Int: Double]
    private let totalDuration: Double
    private let range: ClosedRange<Double>
    private let reporter: RunProgressReporter
    private var fractions: [Int: Double] = [:]

    init(
        chunks: [ChunkPlan.Chunk],
        range: ClosedRange<Double>,
        reporter: RunProgressReporter
    ) {
        count = chunks.count
        durations = Dictionary(
            uniqueKeysWithValues: chunks.map { ($0.index, $0.durationSeconds) })
        totalDuration = chunks.map(\.durationSeconds).reduce(0, +)
        self.range = range
        self.reporter = reporter
    }

    func publish(
        chunkIndex: Int,
        fraction: Double,
        detail: String?,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async {
        fractions[chunkIndex] = min(max(fraction, fractions[chunkIndex] ?? 0), 1)
        let weighted =
            fractions.reduce(0.0) { partial, entry in
                partial + entry.value * (durations[entry.key] ?? 0)
            } / max(totalDuration, .leastNonzeroMagnitude)
        let mapped =
            range.lowerBound
            + weighted * (range.upperBound - range.lowerBound)
        await reporter.publish(
            mapped,
            detail: detail,
            onEvent: onEvent)
    }

    func reset(chunkIndex: Int) {
        fractions[chunkIndex] = 0
    }
}

private actor RunProgressReporter {
    private(set) var current = 0.0

    func publish(
        _ fraction: Double,
        detail: String?,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async {
        current = max(current, min(max(fraction, 0), 1))
        await onEvent(.progress(fraction: current, detail: detail))
    }

    func complete(
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async {
        guard current < 1 else { return }
        current = 1
        await onEvent(.progress(fraction: 1, detail: nil))
    }
}

private actor VisibleChunkPartials {
    private var chunkIndices: Set<Int> = []

    func markVisible(_ chunkIndex: Int) {
        chunkIndices.insert(chunkIndex)
    }

    func reset(_ chunkIndex: Int) {
        chunkIndices.remove(chunkIndex)
    }

    func takeAllVisible() -> [Int] {
        defer { chunkIndices.removeAll() }
        return chunkIndices.sorted()
    }
}
