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

        let fluidURL = DiarizerModels.defaultModelsDirectory()
        let fluidSize = directorySizeMB(fluidURL)

        return [
            hubModel(
                id: "moss", name: "MOSS-Transcribe-Diarize",
                detail: "轉錄＋語者分割（bf16，約 1.8GB）",
                folder: "OpenMOSS-Team_MOSS-Transcribe-Diarize"),
            hubModel(
                id: "silero", name: "Silero VAD",
                detail: "語音活動偵測（即時模式）",
                folder: "mlx-community_silero-vad"),
            hubModel(
                id: "smartturn", name: "Smart Turn v3",
                detail: "語意斷句（即時模式）",
                folder: "mlx-community_smart-turn-v3"),
            ModelInfo(
                id: "fluid", name: "WeSpeaker 聲紋（FluidAudio）",
                detail: "人物識別 embedding（CoreML，CC-BY-4.0）",
                downloaded: fluidSize > 1, sizeMB: fluidSize),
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
