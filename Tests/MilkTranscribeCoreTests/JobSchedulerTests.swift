import Testing

@testable import MilkTranscribeCore

private struct SchedulingBackend: TranscriptionBackend {
    let location: ComputeLocation
    let available: Bool

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: available,
            modelId: "milk-transcribe-tests/scheduler@abc123",
            needsDownload: false,
            unavailableReason: available ? nil : "unavailable")
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
}

@Suite("JobScheduler")
struct JobSchedulerTests {
    @Test("local compute lane is FIFO and mutually exclusive")
    func localLaneSerialization() async {
        let scheduler = JobScheduler<Int>()
        await scheduler.enqueue(
            id: "a",
            value: 1,
            lane: .localCompute)
        await scheduler.enqueue(
            id: "b",
            value: 2,
            lane: .localCompute)

        let firstBatch = await scheduler.dequeueReady()
        #expect(firstBatch.map(\.id) == ["a"])
        #expect(await scheduler.snapshot().active.map(\.id) == ["a"])
        #expect(await scheduler.dequeueReady().isEmpty)

        await scheduler.finishActive(id: "a")
        let secondBatch = await scheduler.dequeueReady()
        #expect(secondBatch.map(\.id) == ["b"])
        await scheduler.finishActive(id: "b")
        #expect(await scheduler.snapshot().active.isEmpty)
    }

    @Test("remote transcription can overlap local GPU work")
    func independentLanesRunTogether() async {
        let scheduler = JobScheduler<Int>()
        await scheduler.enqueue(
            id: "remote",
            value: 1,
            lane: .remoteCompute,
            serializationKey: "recording-a")
        await scheduler.enqueue(
            id: "local",
            value: 2,
            lane: .localCompute,
            serializationKey: "recording-b")

        let claimed = await scheduler.dequeueReady()
        #expect(Set(claimed.map(\.id)) == ["remote", "local"])
        #expect(
            Set(await scheduler.snapshot().active.map(\.lane))
                == [.remoteCompute, .localCompute])

        await scheduler.finishActive(id: "remote")
        await scheduler.finishActive(id: "local")
    }

    @Test("fallback-capable preferred router always reserves local compute")
    func preferredRouterUsesLocalLane() async {
        let local = SchedulingBackend(
            location: .local,
            available: true)
        let noPreferred = PreferredTranscriptionBackend(
            fallback: local)
        let unavailablePreferred = PreferredTranscriptionBackend(
            preferred: SchedulingBackend(
                location: .remote,
                available: false),
            fallback: local)
        let healthyPreferred = PreferredTranscriptionBackend(
            preferred: SchedulingBackend(
                location: .remote,
                available: true),
            fallback: local)

        #expect(
            JobSchedulingPolicy.transcriptionLane(
                for: noPreferred,
                requiresLocalDownstream: false)
                == .localCompute)
        let fallbackLane =
            JobSchedulingPolicy.transcriptionLane(
                for: unavailablePreferred,
                requiresLocalDownstream: false)
        #expect(fallbackLane == .localCompute)
        #expect(
            JobSchedulingPolicy.transcriptionLane(
                for: healthyPreferred,
                requiresLocalDownstream: false)
                == .localCompute)

        let scheduler = JobScheduler<Int>()
        await scheduler.enqueue(
            id: "transcription",
            value: 1,
            lane: fallbackLane,
            serializationKey: "recording-a")
        await scheduler.enqueue(
            id: "identify",
            value: 2,
            lane: .localCompute,
            serializationKey: "recording-b")
        #expect(
            await scheduler.dequeueReady().map(\.id)
                == ["transcription"])
        #expect(await scheduler.dequeueReady().isEmpty)
        await scheduler.finishActive(id: "transcription")
    }

    @Test("pure remote ASR overlaps local work only without local downstream")
    func pureRemoteLaneRequiresNoLocalDownstream() async {
        let remote = SchedulingBackend(
            location: .remote,
            available: true)
        let lane = JobSchedulingPolicy.transcriptionLane(
            for: remote,
            requiresLocalDownstream: false)
        #expect(lane == .remoteCompute)

        let scheduler = JobScheduler<Int>()
        await scheduler.enqueue(
            id: "transcription",
            value: 1,
            lane: lane,
            serializationKey: "recording-a")
        await scheduler.enqueue(
            id: "summary",
            value: 2,
            lane: .localCompute,
            serializationKey: "recording-b")
        #expect(
            Set(await scheduler.dequeueReady().map(\.id))
                == ["transcription", "summary"])
        await scheduler.finishActive(id: "transcription")
        await scheduler.finishActive(id: "summary")

        let compoundLane = JobSchedulingPolicy.transcriptionLane(
            for: remote,
            requiresLocalDownstream: true)
        #expect(compoundLane == .localCompute)
        let compoundScheduler = JobScheduler<Int>()
        await compoundScheduler.enqueue(
            id: "remote-asr-with-identification",
            value: 1,
            lane: compoundLane,
            serializationKey: "recording-c")
        await compoundScheduler.enqueue(
            id: "other-local-job",
            value: 2,
            lane: .localCompute,
            serializationKey: "recording-d")
        #expect(
            await compoundScheduler.dequeueReady().map(\.id)
                == ["remote-asr-with-identification"])
        #expect(await compoundScheduler.dequeueReady().isEmpty)
        await compoundScheduler.finishActive(
            id: "remote-asr-with-identification")
    }

    @Test("same recording stays serialized across compute locations")
    func recordingSerializationKey() async {
        let scheduler = JobScheduler<Int>()
        await scheduler.enqueue(
            id: "remote",
            value: 1,
            lane: .remoteCompute,
            serializationKey: "same-recording")
        await scheduler.enqueue(
            id: "local",
            value: 2,
            lane: .localCompute,
            serializationKey: "same-recording")

        #expect(
            await scheduler.dequeueReady().map(\.id)
                == ["remote"])
        #expect(await scheduler.dequeueReady().isEmpty)

        await scheduler.finishActive(id: "remote")
        #expect(
            await scheduler.dequeueReady().map(\.id)
                == ["local"])
        await scheduler.finishActive(id: "local")
    }

    @Test("queued cancellation never removes active work")
    func cancellation() async {
        let scheduler = JobScheduler<Int>()
        await scheduler.enqueue(
            id: "active",
            value: 1,
            lane: .localCompute)
        await scheduler.enqueue(
            id: "queued",
            value: 2,
            lane: .localCompute)
        _ = await scheduler.dequeueReady()

        #expect(await scheduler.cancelQueued(id: "active") == false)
        #expect(await scheduler.cancelQueued(id: "queued"))
        #expect(await scheduler.snapshot().queued.isEmpty)
        await scheduler.finishActive(id: "active")
    }
}
