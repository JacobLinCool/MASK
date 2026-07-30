import Foundation
import Testing

@testable import MilkTranscribeEngine

@Suite("Fluid speaker model revision")
struct FluidSpeakerModelRevisionTests {
    @Test("declared model id and snapshot directory use the immutable revision")
    func modelIdentityMatchesSnapshotDirectory() {
        #expect(
            FluidSpeakerEngine.defaultModelId
                == "\(ModelCatalog.fluidRepo)@\(ModelCatalog.fluidRevision)")
        #expect(ModelCatalog.fluidRevision.count == 40)

        let current = ModelCatalog.fluidModelDirectory()
        let other = ModelCatalog.fluidModelDirectory(
            revision: String(repeating: "a", count: 40))
        #expect(current != other)
        #expect(current.lastPathComponent.contains(ModelCatalog.fluidRevision))
    }

    @Test("snapshot download receives the declared repository and revision")
    func downloadUsesPinnedRevision() async {
        let probe = DownloadProbe()
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }

        await #expect(throws: DownloadProbe.Stop.self) {
            try await FluidSpeakerModelSnapshot.prepare(
                destination: destination,
                download: { repository, revision, destination, matching in
                    await probe.record(
                        repository: repository,
                        revision: revision,
                        destination: destination,
                        matching: matching)
                    throw DownloadProbe.Stop()
                })
        }

        let request = await probe.request
        #expect(request?.repository == ModelCatalog.fluidRepo)
        #expect(request?.revision == ModelCatalog.fluidRevision)
        #expect(request?.destination == destination)
        #expect(
            request?.matching
                == FluidSpeakerModelSnapshot.snapshotGlobs)
    }

    @Test("snapshot globs never match bare directory tree entries")
    func snapshotGlobsSkipDirectoryEntries() {
        // downloadSnapshot 不會濾掉 type=directory 的 tree entry；glob 命中
        // 目錄（weights/analytics）會被當檔案下載而炸 invalidFileDestination。
        // 這裡用與上游相同的 fnmatch(flags: 0) 語義鎖住：目錄不得命中、
        // 巢狀權重檔必須命中。
        func matches(_ path: String) -> Bool {
            FluidSpeakerModelSnapshot.snapshotGlobs.contains {
                fnmatch($0, path, 0) == 0
            }
        }
        for directory in FluidSpeakerModelSnapshot.compiledModelDirectories {
            #expect(!matches("\(directory)/weights"))
            #expect(!matches("\(directory)/analytics"))
            #expect(matches("\(directory)/coremldata.bin"))
            #expect(matches("\(directory)/weights/weight.bin"))
            #expect(matches("\(directory)/analytics/coremldata.bin"))
        }
        #expect(matches(FluidSpeakerModelSnapshot.pldaParametersFile))
    }

    @Test("snapshot validation rejects a partial model set")
    func validationRejectsPartialSnapshot() throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        try FileManager.default.createDirectory(
            at: destination,
            withIntermediateDirectories: true)

        #expect(throws: Error.self) {
            try FluidSpeakerModelSnapshot.validate(at: destination)
        }
    }

    @Test("snapshot above UI byte threshold is incomplete when a model is missing")
    func byteThresholdCannotDeclareRuntimeReadiness() throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let oneModel = destination.appendingPathComponent(
            FluidSpeakerModelSnapshot.compiledModelDirectories[0],
            isDirectory: true)
        try FileManager.default.createDirectory(
            at: oneModel,
            withIntermediateDirectories: true)
        let largePartial = oneModel.appendingPathComponent("partial.bin")
        FileManager.default.createFile(
            atPath: largePartial.path,
            contents: nil)
        let handle = try FileHandle(forWritingTo: largePartial)
        try handle.truncate(
            atOffset: UInt64(ModelCatalog.fluidExpectedMB * 0.91 * 1_048_576))
        try handle.close()

        #expect(
            ModelCatalog.directorySizeMB(destination)
                > ModelCatalog.fluidExpectedMB * 0.9)
        #expect(!FluidSpeakerModelSnapshot.isComplete(at: destination))
    }

    @Test("complete pinned snapshot never invokes the downloader")
    func completeSnapshotSkipsDownload() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        try createCompleteManifest(at: destination)
        let probe = DownloadProbe()

        try await FluidSpeakerModelSnapshot.prepare(
            destination: destination,
            download: { repository, revision, destination, matching in
                await probe.record(
                    repository: repository,
                    revision: revision,
                    destination: destination,
                    matching: matching)
            })

        #expect(await probe.request == nil)
    }

    @Test("snapshot manifest covers every model consumed by both Fluid paths")
    func validationAcceptsCompleteManifest() throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }

        try createCompleteManifest(at: destination)
        try FluidSpeakerModelSnapshot.validate(at: destination)
        #expect(FluidSpeakerModelSnapshot.isComplete(at: destination))
    }

    private func createCompleteManifest(at destination: URL) throws {
        for relativePath in FluidSpeakerModelSnapshot.compiledModelDirectories {
            let modelDirectory = destination.appendingPathComponent(
                relativePath,
                isDirectory: true)
            try FileManager.default.createDirectory(
                at: modelDirectory,
                withIntermediateDirectories: true)
            try Data([0x01]).write(
                to: modelDirectory.appendingPathComponent("model.bin"))
        }
        try Data("{}".utf8).write(
            to: destination.appendingPathComponent(
                FluidSpeakerModelSnapshot.pldaParametersFile))
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(
            "milk-transcribe-fluid-model-test-\(UUID().uuidString)",
            isDirectory: true)
    }
}

private actor DownloadProbe {
    struct Request: Sendable {
        var repository: String
        var revision: String
        var destination: URL
        var matching: [String]
    }

    struct Stop: Error {}

    private(set) var request: Request?

    func record(
        repository: String,
        revision: String,
        destination: URL,
        matching: [String]
    ) {
        request = Request(
            repository: repository,
            revision: revision,
            destination: destination,
            matching: matching)
    }
}
