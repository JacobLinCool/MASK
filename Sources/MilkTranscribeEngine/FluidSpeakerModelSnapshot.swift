@preconcurrency import CoreML
@preconcurrency import FluidAudio
import Foundation
import HuggingFace
import MilkTranscribeCore

/// 固定 Fluid speaker weights 的下載與本機載入邊界。
///
/// FluidAudio 0.15.5 的 `ModelHub` 只會 resolve `main`，也會在載入失敗時
/// 清除 cache 後重抓 `main`。這裡刻意不使用該路徑：snapshot 以 immutable
/// revision 下載到隔離目錄，之後只從該目錄直接建立 CoreML models。
enum FluidSpeakerModelSnapshot {
    typealias Download = @Sendable (
        _ repository: String,
        _ revision: String,
        _ destination: URL,
        _ matching: [String]
    ) async throws -> Void

    static let compiledModelDirectories = [
        "Segmentation.mlmodelc",
        "FBank.mlmodelc",
        "Embedding.mlmodelc",
        "PldaRho.mlmodelc",
        "pyannote_segmentation.mlmodelc",
        "wespeaker_v2.mlmodelc",
    ]
    static let pldaParametersFile = "plda-parameters.json"

    // glob 必須排除「目錄」tree entry：swift-huggingface 的 downloadSnapshot 用
    // fnmatch 過濾 recursive listing，但不會濾掉 type=directory 的 entry——
    // 命中的目錄會被當成檔案下載，撞上已建立的同名資料夾即噴
    // invalidFileDestination。mlmodelc 內所有真實檔案都有副檔名、
    // 目錄（weights/analytics）都沒有，`*.*` 恰好切在這條線上
    //（fnmatch 無 FNM_PATHNAME，`*` 會跨 `/`，巢狀檔案照樣命中）。
    static let snapshotGlobs =
        compiledModelDirectories.map { "\($0)/*.*" }
        + [pldaParametersFile]

    static func prepare(
        repository: String = ModelCatalog.fluidRepo,
        revision: String = ModelCatalog.fluidRevision,
        destination: URL = ModelCatalog.fluidModelDirectory(),
        download: Download = downloadPinnedSnapshot
    ) async throws {
        guard
            repository.split(separator: "/").count == 2,
            revision.count == 40,
            revision.allSatisfy(\.isHexDigit)
        else {
            throw MilkTranscribeError.invalidInput(
                "Fluid speaker model 必須使用 immutable repository revision")
        }

        if isComplete(at: destination) {
            return
        }

        try FileManager.default.createDirectory(
            at: destination,
            withIntermediateDirectories: true)
        try await download(repository, revision, destination, snapshotGlobs)
        try validate(at: destination)
    }

    static func isComplete(at directory: URL) -> Bool {
        (try? validate(at: directory)) != nil
    }

    static func validate(at directory: URL) throws {
        let fileManager = FileManager.default
        for relativePath in compiledModelDirectories {
            let modelURL = directory.appendingPathComponent(
                relativePath,
                isDirectory: true)
            var isDirectory: ObjCBool = false
            guard
                fileManager.fileExists(
                    atPath: modelURL.path,
                    isDirectory: &isDirectory),
                isDirectory.boolValue,
                containsRegularFile(modelURL, fileManager: fileManager)
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "固定版本 Fluid model 缺少或損壞：\(relativePath)")
            }
        }

        let parametersURL = directory.appendingPathComponent(pldaParametersFile)
        guard
            let attributes = try? fileManager.attributesOfItem(
                atPath: parametersURL.path),
            (attributes[.type] as? FileAttributeType) == .typeRegular,
            (attributes[.size] as? NSNumber)?.intValue ?? 0 > 0
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "固定版本 Fluid model 缺少或損壞：\(pldaParametersFile)")
        }
    }

    static func loadEmbeddingModels(
        from directory: URL = ModelCatalog.fluidModelDirectory()
    ) throws -> DiarizerModels {
        try validate(at: directory)
        return try DiarizerModels.load(
            localSegmentationModel: directory.appendingPathComponent(
                "pyannote_segmentation.mlmodelc",
                isDirectory: true),
            localEmbeddingModel: directory.appendingPathComponent(
                "wespeaker_v2.mlmodelc",
                isDirectory: true))
    }

    static func loadOfflineModels(
        from directory: URL = ModelCatalog.fluidModelDirectory()
    ) throws -> OfflineDiarizerModels {
        try validate(at: directory)
        let startedAt = Date()

        let inferenceConfiguration = MLModelConfiguration()
        inferenceConfiguration.computeUnits = .all
        inferenceConfiguration.allowLowPrecisionAccumulationOnGPU = true

        let fbankConfiguration = MLModelConfiguration()
        fbankConfiguration.computeUnits = .cpuOnly

        let segmentation = try MLModel(
            contentsOf: directory.appendingPathComponent(
                "Segmentation.mlmodelc",
                isDirectory: true),
            configuration: inferenceConfiguration)
        let embedding = try MLModel(
            contentsOf: directory.appendingPathComponent(
                "Embedding.mlmodelc",
                isDirectory: true),
            configuration: inferenceConfiguration)
        let pldaRho = try MLModel(
            contentsOf: directory.appendingPathComponent(
                "PldaRho.mlmodelc",
                isDirectory: true),
            configuration: inferenceConfiguration)
        let fbank = try MLModel(
            contentsOf: directory.appendingPathComponent(
                "FBank.mlmodelc",
                isDirectory: true),
            configuration: fbankConfiguration)

        return OfflineDiarizerModels(
            segmentationModel: segmentation,
            fbankModel: fbank,
            embeddingModel: embedding,
            pldaRhoModel: pldaRho,
            pldaPsi: try loadPLDAPsi(
                from: directory.appendingPathComponent(pldaParametersFile)),
            compilationDuration: Date().timeIntervalSince(startedAt))
    }

    private static func downloadPinnedSnapshot(
        repository: String,
        revision: String,
        destination: URL,
        matching: [String]
    ) async throws {
        guard let repositoryId = Repo.ID(rawValue: repository) else {
            throw MilkTranscribeError.invalidInput(
                "無效的 Fluid model repository：\(repository)")
        }
        _ = try await HubClient.default.downloadSnapshot(
            of: repositoryId,
            kind: .model,
            to: destination,
            revision: revision,
            matching: matching)
    }

    private static func containsRegularFile(
        _ directory: URL,
        fileManager: FileManager
    ) -> Bool {
        guard
            let enumerator = fileManager.enumerator(
                at: directory,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles])
        else { return false }

        for case let fileURL as URL in enumerator {
            if (try? fileURL.resourceValues(
                forKeys: [.isRegularFileKey]).isRegularFile) == true
            {
                return true
            }
        }
        return false
    }

    private static func loadPLDAPsi(from url: URL) throws -> [Double] {
        let data = try Data(contentsOf: url)
        let jsonObject = try JSONSerialization.jsonObject(with: data)
        guard
            let root = jsonObject as? [String: Any],
            let tensors = root["tensors"] as? [String: Any],
            let psi = tensors["psi"] as? [String: Any],
            let encoded = psi["data_base64"] as? String,
            let decoded = Data(
                base64Encoded: encoded,
                options: [.ignoreUnknownCharacters]),
            !decoded.isEmpty,
            decoded.count.isMultiple(of: MemoryLayout<Float>.size)
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "固定版本 Fluid model 的 PLDA parameters 無效")
        }

        let count = decoded.count / MemoryLayout<Float>.size
        var values = [Float](repeating: 0, count: count)
        _ = values.withUnsafeMutableBytes { destination in
            decoded.copyBytes(to: destination)
        }
        guard values.allSatisfy(\.isFinite) else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "固定版本 Fluid model 的 PLDA parameters 含非有限值")
        }
        return values.map(Double.init)
    }
}
