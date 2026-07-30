import Foundation
import MilkTranscribeCore

/// 模型清單與下載狀態（設定頁「模型管理」用）。
public struct ModelInfo: Sendable, Identifiable {
    public let id: String
    public let name: String
    public let detail: String
    /// 目前磁碟上的大小
    public let sizeMB: Double
    /// 完整下載後的預期大小——用來估下載進度，也用來分辨「下載到一半」
    public let expectedMB: Double

    public enum State: Sendable, Equatable {
        case missing
        case partial
        case ready
    }

    public var state: State {
        if sizeMB < 1 { return .missing }
        // 預期值是實測來的估計，留 10% 餘裕免得永遠差一點點而顯示未完成
        return sizeMB >= expectedMB * 0.9 ? .ready : .partial
    }

    public var downloaded: Bool { state == .ready }

    /// 下載進度 0–1（沒有預期大小時退回二元判定）。
    public var fraction: Double {
        guard expectedMB > 0 else { return downloaded ? 1 : 0 }
        return min(1, sizeMB / expectedMB)
    }
}

/// Presentation authority for whether a model can be used now.
///
/// `ModelInfo` is intentionally only a byte-progress estimate. Its 90% display
/// threshold must never produce a green checkmark or onboarding readiness.
public enum ModelRuntimeReadiness {
    public static func isReady(_ state: BackendState?) -> Bool {
        guard let state else { return false }
        return state.isAvailable && !state.needsDownload
    }
}

public enum ModelCatalog {
    /// mlx-audio 的 hub 佈局：repo id 的 `/` 換成 `_`（與 ModelUtils 一致）。
    static let hubBase = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".cache/huggingface/hub/mlx-audio")

    public static let mossRepo = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    public static let mossRevision = MossTranscriber.defaultRevision
    public static let fluidRepo = "FluidInference/speaker-diarization-coreml"
    public static let fluidRevision = "1ed7a662fdc7109e36d822db793ee6eebdaf8594"
    public static let fluidModelId = "\(fluidRepo)@\(fluidRevision)"

    private static let fluidModelsBase =
        FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first!
        .appendingPathComponent("FluidAudio/Models/MILK Transcribe-pinned", isDirectory: true)

    public static func modelDirectory(repo: String, revision: String) -> URL {
        let folder = repo.replacingOccurrences(of: "/", with: "_")
        return hubBase.appendingPathComponent("\(folder)--\(revision)")
    }

    /// Standard Hugging Face cache location used by mlx-swift-lm for an
    /// immutable repository snapshot.
    public static func huggingFaceSnapshotDirectory(
        repo: String,
        revision: String
    ) -> URL {
        let folder = repo.replacingOccurrences(of: "/", with: "--")
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/models--\(folder)")
            .appendingPathComponent("snapshots/\(revision)")
    }

    public static func isHuggingFaceSnapshotComplete(_ directory: URL) -> Bool {
        let fileManager = FileManager.default
        func isWeightFile(_ url: URL) -> Bool {
            guard
                let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
                let size = values.fileSize
            else { return false }
            return size > 1024
        }
        guard
            fileManager.fileExists(
                atPath: directory.appendingPathComponent("config.json").path),
            ["tokenizer.json", "tokenizer.model"].contains(where: {
                fileManager.fileExists(
                    atPath: directory.appendingPathComponent($0).path)
            })
        else { return false }

        let indexURL = directory.appendingPathComponent(
            "model.safetensors.index.json")
        if let data = try? Data(contentsOf: indexURL),
            let object = try? JSONSerialization.jsonObject(with: data)
                as? [String: Any],
            let weightMap = object["weight_map"] as? [String: String],
            !weightMap.isEmpty
        {
            return Set(weightMap.values).allSatisfy {
                isWeightFile(directory.appendingPathComponent($0))
            }
        }

        guard
            let files = try? fileManager.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.fileSizeKey])
        else { return false }
        return files.contains {
            $0.pathExtension == "safetensors"
                && isWeightFile($0)
        }
    }

    /// Validates the immutable MLX-audio payload used at runtime. UI byte
    /// progress is deliberately not a readiness signal: a 91% partial weight
    /// file must still be repaired by `downloadSnapshot`.
    public static func isPinnedAudioSnapshotComplete(
        _ directory: URL,
        minimumWeightBytes: Int64,
        requiresTokenizer: Bool
    ) -> Bool {
        let fileManager = FileManager.default
        guard fileManager.fileExists(
            atPath: directory.appendingPathComponent("config.json").path)
        else { return false }
        if requiresTokenizer,
            !fileManager.fileExists(
                atPath: directory.appendingPathComponent("tokenizer.json").path)
        {
            return false
        }
        guard
            let files = try? fileManager.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.fileSizeKey])
        else { return false }
        let totalWeightBytes = files
            .filter { $0.pathExtension == "safetensors" }
            .reduce(Int64(0)) { total, url in
                let size =
                    (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize)
                    ?? 0
                return total + Int64(size)
            }
        return totalWeightBytes >= minimumWeightBytes
    }

    /// FluidAudio upstream 的下載器固定走 `main`，因此 MILK Transcribe 使用自己的
    /// revision-isolated snapshot 目錄，避免不同權重共用同一份 cache。
    public static func fluidModelDirectory(
        repo: String = fluidRepo,
        revision: String = fluidRevision
    ) -> URL {
        let folder = repo.replacingOccurrences(of: "/", with: "_")
        return fluidModelsBase.appendingPathComponent(
            "\(folder)--\(revision)",
            isDirectory: true)
    }

    /// 某個 mlx-audio repo 是否已完整下載——pipeline 用它決定進度文案要說
    /// 「下載模型中」還是「載入模型中」（首次使用要等好幾分鐘，不講會像當掉）。
    public static func isDownloaded(
        repo: String,
        revision: String,
        expectedMB: Double
    ) -> Bool {
        let size = directorySizeMB(
            modelDirectory(repo: repo, revision: revision))
        return size >= expectedMB * 0.9
    }

    public static func statuses() -> [ModelInfo] {
        func hubModel(
            id: String, name: String, detail: String, folder: String, expectedMB: Double
        ) -> ModelInfo {
            let url = hubBase.appendingPathComponent(folder)
            return ModelInfo(
                id: id, name: name, detail: detail,
                sizeMB: directorySizeMB(url), expectedMB: expectedMB)
        }

        let fluidDirectory = fluidModelDirectory()
        let fluidSize = directorySizeMB(fluidDirectory)

        let bonsaiURL = huggingFaceSnapshotDirectory(
            repo: MLXLMSummaryEngine.defaultRepo,
            revision: MLXLMSummaryEngine.defaultRevision)

        return [
            hubModel(
                id: "moss", name: "MOSS-Transcribe-Diarize",
                detail: String(localized: "轉錄＋語者分割（bf16）"),
                folder:
                    "OpenMOSS-Team_MOSS-Transcribe-Diarize--\(mossRevision)",
                expectedMB: mossExpectedMB),
            hubModel(
                id: "silero", name: "Silero VAD",
                detail: String(localized: "語音活動偵測（即時模式）"),
                folder:
                    "mlx-community_silero-vad--\(LocalVADBackend.revision)",
                expectedMB: LocalVADBackend.expectedMB),
            hubModel(
                id: "smartturn", name: "Smart Turn v3",
                detail: String(localized: "語意斷句（即時模式）"),
                folder:
                    "mlx-community_smart-turn-v3--\(LocalSmartTurnBackend.revision)",
                expectedMB: LocalSmartTurnBackend.expectedMB),
            ModelInfo(
                id: "fluid", name: String(localized: "高精度語者分析（FluidAudio）"),
                detail: String(localized: "Community-1＋WeSpeaker＋PLDA/VBx（CoreML）"),
                sizeMB: fluidSize, expectedMB: fluidExpectedMB),
            ModelInfo(
                id: "bonsai", name: "Ternary-Bonsai-27B",
                detail: String(localized: "摘要與智慧格式化（Qwen3.6-27B 2-bit、支援思考）"),
                sizeMB: directorySizeMB(bonsaiURL),
                expectedMB: MLXLMSummaryEngine.expectedMB),
        ]
    }

    /// 實測值（2026-07，實際磁碟佔用）。`ModelInfo.state` 用 0.9 倍當完成門檻，
    /// 所以預期值只要略低於真實大小即可——設得太高會讓已下載完的模型永遠顯示「下載中」。
    public static let mossExpectedMB: Double = 1748
    public static let mossMinimumWeightBytes: Int64 = 1_817_113_576
    public static let fluidExpectedMB: Double = 34

    public static func directorySizeMB(_ url: URL) -> Double {
        guard
            let enumerator = FileManager.default.enumerator(
                at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
                options: [.skipsHiddenFiles])
        else { return 0 }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard
                let values = try? fileURL.resourceValues(
                    forKeys: [.fileSizeKey, .isRegularFileKey]),
                values.isRegularFile == true
            else { continue }
            total += Int64(values.fileSize ?? 0)
        }
        return Double(total) / 1_048_576
    }
}
