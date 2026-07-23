import MaskCore
import MaskData
import MaskEngine
import SwiftUI

struct SettingsView: View {
    var body: some View {
        TabView {
            GeneralSettingsTab()
                .tabItem { Label("一般", systemImage: "gearshape") }
            ModelSettingsTab()
                .tabItem { Label("模型", systemImage: "cpu") }
            AboutTab()
                .tabItem { Label("關於", systemImage: "info.circle") }
        }
        .frame(width: 520, height: 420)
    }
}

// MARK: - 一般

private struct GeneralSettingsTab: View {
    @Environment(AppModel.self) private var model

    @State private var port = ""
    @State private var token = ""
    @State private var autoThreshold = 0.62
    @State private var suggestThreshold = 0.50

    var body: some View {
        Form {
            Section("HTTP API（重啟 app 後生效）") {
                TextField("Port", text: $port)
                    .onSubmit { save(SettingsRepository.Key.serverPort, port) }
                HStack {
                    TextField("Bearer token（留空＝不驗證）", text: $token)
                        .onSubmit {
                            save(SettingsRepository.Key.serverToken, token.isEmpty ? nil : token)
                        }
                    Button("產生") {
                        token = UUID().uuidString
                        save(SettingsRepository.Key.serverToken, token)
                    }
                }
                if let serverPort = model.serverPort {
                    LabeledContent("目前狀態") {
                        Text(verbatim:
                            "http://127.0.0.1:\(serverPort) · \(String(localized: "API 文件")) /docs"
                        )
                            .textSelection(.enabled)
                    }
                }
            }

            Section("摘要生成") {
                Picker(
                    "引擎",
                    selection: Binding(
                        get: { model.summaryProvider },
                        set: { model.setSummaryProvider($0) })
                ) {
                    ForEach(SummaryProvider.allCases) { provider in
                        Text(provider.displayName).tag(provider)
                    }
                }
                Text(summaryProviderDetail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("語者辨識門檻") {
                LabeledContent(String(
                    format: String(localized: "自動指派 ≥ %.2f"), autoThreshold)) {
                    Slider(value: $autoThreshold, in: 0.5...0.8) { editing in
                        if !editing {
                            save(
                                SettingsRepository.Key.identifyAutoThreshold,
                                String(format: "%.2f", autoThreshold))
                        }
                    }
                }
                LabeledContent(String(
                    format: String(localized: "顯示建議 ≥ %.2f"), suggestThreshold)) {
                    Slider(value: $suggestThreshold, in: 0.3...0.65) { editing in
                        if !editing {
                            save(
                                SettingsRepository.Key.identifySuggestThreshold,
                                String(format: "%.2f", suggestThreshold))
                        }
                    }
                }
                Text("實測參考：同一人跨錄音約 0.9+，同麥克風不同人約 0.48。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .task { await load() }
    }

    private var summaryProviderDetail: String {
        switch model.summaryProvider {
        case .local:
            return String(localized: "完全離線，使用本機 MLX 模型；首次生成需下載約 8.5GB。")
        case .codex:
            return String(localized: "不需下載摘要模型。會開啟 Codex 並把逐字稿交由你的 OpenAI/Codex 方案處理；音訊檔仍只留在 Mac。")
        }
    }

    private func load() async {
        let settings = model.services.settings
        port = String(
            (try? await settings.int(SettingsRepository.Key.serverPort, default: 27121)) ?? 27121)
        token = (try? await settings.get(SettingsRepository.Key.serverToken)) ?? ""
        autoThreshold =
            (try? await settings.double(
                SettingsRepository.Key.identifyAutoThreshold, default: 0.62)) ?? 0.62
        suggestThreshold =
            (try? await settings.double(
                SettingsRepository.Key.identifySuggestThreshold, default: 0.50)) ?? 0.50
    }

    private func save(_ key: String, _ value: String?) {
        Task { try? await model.services.settings.set(key, value) }
    }
}

// MARK: - 模型

private struct ModelSettingsTab: View {
    @Environment(AppModel.self) private var model
    @State private var models: [ModelInfo] = []
    @State private var working = false

    var body: some View {
        Form {
            Section("模型狀態") {
                ForEach(models) { info in
                    HStack {
                        Image(
                            systemName: info.downloaded
                                ? "checkmark.circle.fill" : "arrow.down.circle.dotted"
                        )
                        .foregroundStyle(info.downloaded ? .green : .orange)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(info.name)
                            Text(info.detail)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(
                            info.downloaded
                                ? String(format: "%.0f MB", info.sizeMB)
                                : String(localized: "未下載")
                        )
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                    }
                }
            }
            Section {
                HStack {
                    Button("預先下載／載入全部模型") {
                        working = true
                        Task {
                            await model.preloadModels()
                            models = ModelCatalog.statuses()
                            working = false
                        }
                    }
                    .disabled(working)
                    Button("卸載模型（釋放記憶體）") {
                        Task {
                            await model.unloadModels()
                        }
                    }
                    if working { ProgressView().controlSize(.small) }
                }
                Text("首次使用會自動下載；MOSS 約 1.8GB，請耐心等候。閒置 30 分鐘自動卸載。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .task { models = ModelCatalog.statuses() }
    }
}

// MARK: - 關於

private struct AboutTab: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("MASK")
                    .font(.title.bold())
                Text("完全原生的 macOS 轉錄與語者分割 app——Swift + MLX，無 Python。")
                    .foregroundStyle(.secondary)

                Divider()

                Text("模型與套件致謝")
                    .font(.headline)

                attribution(
                    "MOSS-Transcribe-Diarize",
                    String(localized: "OpenMOSS Team — 轉錄＋語者分割模型"))
                attribution(
                    "mlx-audio-swift",
                    String(localized: "Prince Canuma（MIT）— MLX 音訊模型框架"))
                attribution(
                    String(localized: "Community-1＋WeSpeaker 語者模型（FluidAudio 轉換）"),
                    String(localized: "離線 segmentation、PLDA/VBx clustering 與語者 embedding；FluidAudio SDK（Apache 2.0）"))
                attribution(
                    "Smart Turn v3", String(localized: "Pipecat（BSD-2-Clause）— 語意斷句"))
                attribution(
                    "Ternary-Bonsai-27B",
                    String(localized: "prism-ml（Apache 2.0）— 摘要與智慧格式化（Qwen3.6-27B 2-bit、thinking）"))
                attribution("Silero VAD", String(localized: "Silero Team — 語音活動偵測"))
                attribution(
                    "SwiftyOpenCC / OpenCC", String(localized: "MIT / Apache 2.0 — 簡繁轉換"))
                attribution("FlyingFox", "Simon Whitty (MIT) — HTTP server")
                attribution("GRDB.swift", "Gwendal Roué (MIT) — SQLite")
                attribution("MLX / mlx-swift", String(localized: "Apple（MIT）— 陣列運算框架"))
            }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func attribution(_ name: String, _ detail: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(name).font(.callout.bold())
            Text(detail).font(.caption).foregroundStyle(.secondary)
        }
    }
}
