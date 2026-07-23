import FluidAudio
import Foundation

/// 模型清單與下載狀態（設定頁「模型管理」用）。
public struct ModelInfo: Sendable, Identifiable {
    public let id: String
    public let name: String
    public let detail: String
    public let downloaded: Bool
    public let sizeMB: Double
}

public enum ModelCatalog {

    public static func statuses() -> [ModelInfo] {
        let hubBase = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/mlx-audio")

        func hubModel(id: String, name: String, detail: String, folder: String) -> ModelInfo {
            let url = hubBase.appendingPathComponent(folder)
            let size = directorySizeMB(url)
            return ModelInfo(
                id: id, name: name, detail: detail,
                downloaded: size > 1, sizeMB: size)
        }

        let fluidEmbeddingSize = directorySizeMB(DiarizerModels.defaultModelsDirectory())
        let fluidOfflineSize = directorySizeMB(OfflineDiarizerModels.defaultModelsDirectory())
        let fluidSize = fluidEmbeddingSize + fluidOfflineSize

        // mlx-swift-lm 下載到標準 HF hub 佈局（models--org--repo）
        let bonsaiURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-27B-mlx-2bit")
        let bonsaiSize = directorySizeMB(bonsaiURL)

        return [
            hubModel(
                id: "moss", name: "MOSS-Transcribe-Diarize",
                detail: String(localized: "轉錄＋語者分割（bf16，約 1.8GB）"),
                folder: "OpenMOSS-Team_MOSS-Transcribe-Diarize"),
            hubModel(
                id: "silero", name: "Silero VAD",
                detail: String(localized: "語音活動偵測（即時模式）"),
                folder: "mlx-community_silero-vad"),
            hubModel(
                id: "smartturn", name: "Smart Turn v3",
                detail: String(localized: "語意斷句（即時模式）"),
                folder: "mlx-community_smart-turn-v3"),
            ModelInfo(
                id: "fluid", name: String(localized: "高精度語者分析（FluidAudio）"),
                detail: String(
                    localized: "Community-1＋WeSpeaker＋PLDA/VBx（CoreML）"),
                downloaded: fluidEmbeddingSize > 1 && fluidOfflineSize > 1,
                sizeMB: fluidSize),
            ModelInfo(
                id: "bonsai", name: "Ternary-Bonsai-27B",
                detail: String(localized: "摘要與智慧格式化（Qwen3.6-27B 2-bit、支援思考，約 8.5GB）"),
                downloaded: bonsaiSize > 1, sizeMB: bonsaiSize),
        ]
    }

    static func directorySizeMB(_ url: URL) -> Double {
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
