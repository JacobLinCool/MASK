import Foundation
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

@Suite("MilkTranscribeServices intent facade")
struct MilkTranscribeServicesFacadeTests {
    private struct NoopBackend: TranscriptionBackend {
        let location: ComputeLocation = .local

        func state() async -> BackendState {
            BackendState(
                location: .local,
                isAvailable: true,
                modelId: "test/noop@fixture",
                needsDownload: false)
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

    private struct LifecycleBackend: ComputeBackend {
        let location: ComputeLocation
        let modelId: String

        func state() async -> BackendState {
            BackendState(
                location: location,
                isAvailable: true,
                modelId: modelId,
                needsDownload: false)
        }

        func prepare() async throws {}
        func release() async {}
    }

    private struct LifecycleSummaryEngine: SummaryEngine, ComputeBackend {
        let engineName = "test-summary"
        let isAvailable = true
        let location = ComputeLocation.local

        func generate(instructions: String, input: String) async throws -> String {
            input
        }

        func state() async -> BackendState {
            BackendState(
                location: .local,
                isAvailable: true,
                modelId: "test/summary@fixture",
                needsDownload: false)
        }

        func prepare() async throws {}
        func release() async {}
    }

    private func makeServices() throws -> (services: MilkTranscribeServices, directory: URL) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-facade-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return (
            MilkTranscribeServices(
                database: try AppDatabase.inMemory(),
                transcriptionBackend: NoopBackend(),
                dataDirectory: directory),
            directory
        )
    }

    @Test("compute lifecycle includes transcription, speaker, live models, and summary")
    func completeComputeLifecycle() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-lifecycle-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: NoopBackend(),
            summaryEngine: LifecycleSummaryEngine(),
            computeBackends: [
                ComputeBackendRegistration(
                    id: "moss",
                    backend: LifecycleBackend(
                        location: .local,
                        modelId: "test/noop@fixture")),
                ComputeBackendRegistration(
                    id: "fluid",
                    backend: LifecycleBackend(
                        location: .local,
                        modelId: "test/speaker@fixture")),
                ComputeBackendRegistration(
                    id: "silero",
                    backend: LifecycleBackend(
                        location: .local,
                        modelId: "test/vad@fixture")),
                ComputeBackendRegistration(
                    id: "smartturn",
                    backend: LifecycleBackend(
                        location: .local,
                        modelId: "test/smart-turn@fixture")),
                ComputeBackendRegistration(
                    id: "bonsai",
                    backend: LifecycleSummaryEngine()),
            ],
            dataDirectory: directory)

        let states = await services.computeBackendStates()
        #expect(services.computeBackends.count == 5)
        #expect(Set(services.computeBackends.map(\.id)) == [
            "moss", "fluid", "silero", "smartturn", "bonsai",
        ])
        #expect(
            Set(states.values.map(\.modelId)) == [
                "test/noop@fixture",
                "test/speaker@fixture",
                "test/vad@fixture",
                "test/smart-turn@fixture",
                "test/summary@fixture",
            ])
    }

    @Test("execution router is separate while preload warms remote and local fallback")
    func executionAndManagementLifecyclesAreSeparate() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-lifecycle-routing-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)

        let execution = TranscriptionLifecycleProbe(
            location: .local,
            modelId: "test/shared@fixture")
        let localFallback = LifecycleProbe(
            location: .local,
            modelId: "test/shared@fixture")
        let remote = LifecycleProbe(
            location: .remote,
            modelId: "test/shared@fixture")
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: execution,
            computeBackends: [
                ComputeBackendRegistration(
                    id: "moss", backend: localFallback)
            ],
            dataDirectory: directory)

        let failures = await services.prepareComputeBackends(
            including: [
                ComputeBackendRegistration(
                    id: "remote-transcription", backend: remote)
            ])
        #expect(failures.isEmpty)
        #expect(await execution.prepareCount == 0)
        #expect(await localFallback.prepareCount == 1)
        #expect(await remote.prepareCount == 1)

        let states = await services.computeBackendStates()
        #expect(Set(states.keys) == ["moss"])
        #expect(states["moss"]?.location == .local)
    }

    @Test("stable registrations do not collide when model identities match")
    func stableBackendIdentityDoesNotCollide() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-lifecycle-identity-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let modelId = "test/shared@fixture"
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: NoopBackend(),
            computeBackends: [
                ComputeBackendRegistration(
                    id: "local", backend: LifecycleBackend(
                        location: .local, modelId: modelId)),
                ComputeBackendRegistration(
                    id: "remote", backend: LifecycleBackend(
                        location: .remote, modelId: modelId)),
            ],
            dataDirectory: directory)

        let states = await services.computeBackendStates()
        #expect(Set(states.keys) == ["local", "remote"])
        #expect(states["local"]?.modelId == modelId)
        #expect(states["remote"]?.modelId == modelId)
    }

    @Test("場景、成員、錄音歸屬與詞彙以 intent API 寫入")
    func collectionIntents() async throws {
        let (services, directory) = try makeServices()
        defer { try? FileManager.default.removeItem(at: directory) }

        let collection = try await services.createCollection(
            name: "  每週會議  ", note: "  產品團隊  ")
        #expect(collection.name == "每週會議")
        #expect(collection.note == "產品團隊")

        let person = PersonRecord(name: "小美")
        try await services.persons.insert(person)
        let recording = RecordingRecord(title: "例會", sourceType: .file)
        try await services.recordings.insert(recording)

        try await services.addCollectionMember(
            collectionId: collection.id, personId: person.id)
        try await services.addCollectionMember(
            collectionId: collection.id, personId: person.id)
        #expect(
            try await services.collections.memberIds(collectionId: collection.id)
                == [person.id])

        try await services.removeCollectionMember(
            collectionId: collection.id, personId: person.id)
        #expect(
            try await services.collections.memberIds(collectionId: collection.id)
                .isEmpty)

        try await services.setRecordingCollection(
            recordingId: recording.id, collectionId: collection.id)
        #expect(
            try await services.recordings.fetch(id: recording.id)?.collectionId
                == collection.id)

        let term = try await services.addVocabularyTerm(
            collectionId: collection.id, term: "  MILK Transcribe  ")
        #expect(term.term == "MILK Transcribe")
        try await services.setVocabularyTermPinned(id: term.id, pinned: true)
        #expect(
            try await services.vocabulary.list(collectionId: collection.id).first?.pinned
                == true)
        try await services.deleteVocabularyTerm(id: term.id)
        #expect(
            try await services.vocabulary.list(collectionId: collection.id).isEmpty)

        try await services.renameCollection(id: collection.id, name: "  設計週會 ")
        #expect(
            try await services.collections.fetch(id: collection.id)?.name
                == "設計週會")

        try await services.deleteCollection(id: collection.id)
        #expect(try await services.collections.fetch(id: collection.id) == nil)
        #expect(
            try await services.recordings.fetch(id: recording.id)?.collectionId
                == nil)
    }

    @Test("facade 集中保護場景與成員的不變式")
    func collectionInvariants() async throws {
        let (services, directory) = try makeServices()
        defer { try? FileManager.default.removeItem(at: directory) }

        let defaultCollection = try await services.collections.ensureDefaultScene()

        await #expect(throws: MilkTranscribeError.self) {
            try await services.createCollection(name: " \n ")
        }
        await #expect(throws: MilkTranscribeError.self) {
            try await services.renameCollection(
                id: defaultCollection.id, name: "不能改")
        }
        await #expect(throws: MilkTranscribeError.self) {
            try await services.deleteCollection(id: defaultCollection.id)
        }
        await #expect(throws: MilkTranscribeError.self) {
            try await services.addVocabularyTerm(
                collectionId: defaultCollection.id, term: "  ")
        }
        await #expect(throws: MilkTranscribeError.self) {
            try await services.addCollectionMember(
                collectionId: defaultCollection.id, personId: "missing")
        }

        #expect(
            try await services.collections.fetch(id: CollectionRecord.defaultId)
                != nil)
    }

    @Test("人物 profile、合併與刪除不再由 UI 操作 repository")
    func personIntents() async throws {
        let (services, directory) = try makeServices()
        defer { try? FileManager.default.removeItem(at: directory) }

        let target = PersonRecord(
            name: "舊名字", note: "不可被 profile 更新清掉", aliases: ["別名"])
        let source = PersonRecord(name: "來源")
        let disposable = PersonRecord(name: "待刪除")
        try await services.persons.insert(target)
        try await services.persons.insert(source)
        try await services.persons.insert(disposable)

        try await services.updatePersonProfile(
            personId: target.id, name: "  新名字  ", colorHex: "#123456")
        let updated = try #require(try await services.persons.fetch(id: target.id))
        #expect(updated.name == "新名字")
        #expect(updated.colorHex == "#123456")
        #expect(updated.note == target.note)
        #expect(updated.aliases == target.aliases)

        try await services.mergePerson(sourceId: source.id, into: target.id)
        #expect(try await services.persons.fetch(id: source.id) == nil)
        #expect(try await services.persons.fetch(id: target.id) != nil)

        await #expect(throws: MilkTranscribeError.self) {
            try await services.mergePerson(sourceId: target.id, into: target.id)
        }
        #expect(try await services.persons.fetch(id: target.id) != nil)

        try await services.deletePerson(id: disposable.id)
        #expect(try await services.persons.fetch(id: disposable.id) == nil)
        await #expect(throws: MilkTranscribeError.self) {
            try await services.deletePerson(id: disposable.id)
        }
    }

    @Test("片段人工文字由 facade 驗證目標後寫入")
    func segmentTextIntent() async throws {
        let (services, directory) = try makeServices()
        defer { try? FileManager.default.removeItem(at: directory) }

        let recording = RecordingRecord(title: "訪談", sourceType: .file)
        try await services.recordings.insert(recording)
        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: "OpenMOSS-Team/MOSS-Transcribe-Diarize@test")
        let segment = SegmentRecord(
            transcriptId: transcript.id,
            idx: 0,
            startTime: 0,
            endTime: 1,
            textRaw: "原文")
        try await services.transcripts.insertTranscript(
            transcript, segments: [segment])

        try await services.setSegmentText(
            segmentId: segment.id, text: "人工文字")
        #expect(
            try await services.transcripts.fetchSegment(id: segment.id)?.textCurrent
                == "人工文字")
        #expect(
            try await services.transcripts.fetchSegment(id: segment.id)?
                .textCurrentIsEdited == true)

        try await services.setSegmentText(segmentId: segment.id, text: nil)
        #expect(
            try await services.transcripts.fetchSegment(id: segment.id)?.textCurrent
                == "原文")

        await #expect(throws: MilkTranscribeError.self) {
            try await services.setSegmentText(
                segmentId: "missing", text: "不應寫入")
        }
    }
}

private actor LifecycleProbe: ComputeBackend {
    nonisolated let location: ComputeLocation
    nonisolated let modelId: String
    private(set) var prepareCount = 0

    init(location: ComputeLocation, modelId: String) {
        self.location = location
        self.modelId = modelId
    }

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: true,
            modelId: modelId,
            needsDownload: false)
    }

    func prepare() async throws {
        prepareCount += 1
    }

    func release() async {}
}

private actor TranscriptionLifecycleProbe: TranscriptionBackend {
    nonisolated let location: ComputeLocation
    nonisolated let modelId: String
    private(set) var prepareCount = 0

    init(location: ComputeLocation, modelId: String) {
        self.location = location
        self.modelId = modelId
    }

    func state() async -> BackendState {
        BackendState(
            location: location,
            isAvailable: true,
            modelId: modelId,
            needsDownload: false)
    }

    func prepare() async throws {
        prepareCount += 1
    }

    func release() async {}

    nonisolated func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
}
