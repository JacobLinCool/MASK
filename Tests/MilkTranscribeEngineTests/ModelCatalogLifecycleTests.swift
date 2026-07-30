import Foundation
import MilkTranscribeCore
import Testing

@testable import MilkTranscribeEngine

@Suite("Pinned model lifecycle")
struct ModelCatalogLifecycleTests {
    @Test("a partial snapshot above the UI threshold is not runtime-ready")
    func partialSnapshotIsNotReady() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-model-manifest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true)
        try Data("{}".utf8).write(
            to: directory.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(
            to: directory.appendingPathComponent("tokenizer.json"))
        let weights = directory.appendingPathComponent("model.safetensors")
        FileManager.default.createFile(atPath: weights.path, contents: nil)
        let handle = try FileHandle(forWritingTo: weights)
        defer { try? handle.close() }

        try handle.truncate(atOffset: 9_100)
        #expect(
            !ModelCatalog.isPinnedAudioSnapshotComplete(
                directory,
                minimumWeightBytes: 10_000,
                requiresTokenizer: true))

        try handle.truncate(atOffset: 10_000)
        #expect(
            ModelCatalog.isPinnedAudioSnapshotComplete(
                directory,
                minimumWeightBytes: 10_000,
                requiresTokenizer: true))
    }

    @Test("presentation readiness follows backend state, not the 90 percent estimate")
    func presentationUsesRuntimeAuthority() {
        let approximate = ModelInfo(
            id: "fixture",
            name: "Fixture",
            detail: "",
            sizeMB: 91,
            expectedMB: 100)
        #expect(approximate.state == .ready)

        let incomplete = BackendState(
            location: .local,
            isAvailable: true,
            modelId: "test/model@fixture",
            needsDownload: true,
            downloadFraction: 0.91)
        #expect(!ModelRuntimeReadiness.isReady(incomplete))
        #expect(
            ModelRuntimeReadiness.isReady(
                BackendState(
                    location: .local,
                    isAvailable: true,
                    modelId: "test/model@fixture",
                    needsDownload: false)))
        #expect(
            !ModelRuntimeReadiness.isReady(
                BackendState(
                    location: .local,
                    isAvailable: false,
                    modelId: "test/model@fixture",
                    needsDownload: false)))
        #expect(!ModelRuntimeReadiness.isReady(nil))
    }
}
