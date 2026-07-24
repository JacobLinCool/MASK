import MaskCore
import MaskData
import SwiftUI

/// 即時錄音：VAD＋Smart Turn 語意斷句，逐 turn 出現轉錄卡片。
struct LiveView: View {
    @Environment(AppModel.self) private var model
    @State private var selectedSource: LiveAudioSource = .microphone
    @State private var scenes: [CollectionRecord] = []
    @State private var selectedSceneId: String?

    private var isActive: Bool {
        model.liveState != .idle && model.liveState != .done
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if model.liveTurns.isEmpty {
                Spacer()
                if isActive {
                    VStack(spacing: 8) {
                        Image(systemName: "waveform.and.mic")
                            .font(.system(size: 40))
                            .foregroundStyle(.secondary)
                        Text("開始說話就會出現逐字稿")
                            .foregroundStyle(.secondary)
                    }
                } else {
                    ContentUnavailableView(
                        "即時轉錄", systemImage: "mic.circle",
                        description: Text("按下錄音，說完一句話（語意斷句）就會轉錄一段"))
                }
                Spacer()
            } else {
                turnList
            }
        }
        .navigationTitle("即時錄音")
        .task {
            // 上一段已存檔/放棄後回到此頁 → 恢復初始狀態（進行中的錄音不受影響）
            model.resetLiveViewIfInactive()
            scenes = (try? await model.services.collections.list()) ?? []
        }
    }

    private var header: some View {
        VStack(spacing: 10) {
            if !isActive {
                Picker("音訊來源", selection: $selectedSource) {
                    ForEach(LiveAudioSource.allCases) { source in
                        Text(source.displayName).tag(source)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                HStack {
                    Text(sourceHint)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if !scenes.isEmpty {
                        Picker("場景", selection: $selectedSceneId) {
                            Text("（無場景）").tag(String?.none)
                            ForEach(scenes) { scene in
                                Text(scene.name).tag(String?.some(scene.id))
                            }
                        }
                        .fixedSize()
                        .help("掛上場景後，即時語者辨識優先比對場景成員，存檔的錄音也會歸入場景")
                    }
                }
            }
            HStack(spacing: 16) {
                Button {
                    Task {
                        if isActive {
                            await model.stopLive()
                        } else {
                            await model.startLive(
                                source: selectedSource, collectionId: selectedSceneId)
                        }
                    }
                } label: {
                    Label(
                        isActive
                            ? String(localized: "停止並存檔")
                            : String(localized: "開始錄音"),
                        systemImage: isActive ? "stop.circle.fill" : "record.circle"
                    )
                    .font(.title3)
                    .foregroundStyle(isActive ? .red : .accentColor)
                }
                .buttonStyle(.bordered)
                .disabled(model.liveState == .preparingModels || model.liveState == .finalizing)

                if isActive {
                    Button("放棄") {
                        Task { await model.cancelLive() }
                    }
                    .buttonStyle(.borderless)
                }

                Spacer()

                Text(stateLabel)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            if isActive {
                LevelMeter(level: model.liveLevel, speaking: model.liveState == .inTurn)
            }

            if let error = model.liveError {
                Text(error)
                    .font(.callout)
                    .foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
    }

    private var turnList: some View {
        ScrollViewReader { proxy in
            List(model.liveTurns) { turn in
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(TranscriptExporter.clockTime(turn.atSeconds))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                        if let personName = turn.personName {
                            Text(personName)
                                .font(.caption.bold())
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1)
                                .background(.blue.opacity(0.15), in: Capsule())
                                .foregroundStyle(.blue)
                        }
                        if turn.segments.isEmpty {
                            ProgressView()
                                .controlSize(.mini)
                            Text("轉錄中…")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    ForEach(Array(turn.segments.enumerated()), id: \.offset) { _, segment in
                        HStack(alignment: .top, spacing: 6) {
                            Text(segment.speakerLabel ?? "S??")
                                .font(.caption2.bold())
                                .foregroundStyle(SpeakerPalette.color(for: segment.speakerLabel))
                            Text(segment.text)
                                .textSelection(.enabled)
                        }
                    }
                }
                .padding(.vertical, 3)
                .id(turn.id)
            }
            .onChange(of: model.liveTurns.count) {
                if let last = model.liveTurns.last {
                    withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
        }
    }

    private var sourceHint: String {
        switch selectedSource {
        case .microphone:
            return String(localized: "面對面情境：只收這台 Mac 的麥克風")
        case .system:
            return String(localized: "只收系統播放的聲音（線上演講、影片）；首次使用需允許「系統音訊錄製」")
        case .both:
            return String(localized: "線上會議：自己的聲音＋遠端與會者一起收；首次使用需允許「系統音訊錄製」")
        }
    }

    private var stateLabel: String {
        switch model.liveState {
        case .idle: return String(localized: "未開始")
        case .preparingModels: return String(localized: "載入模型中…")
        case .listening: return String(localized: "聆聽中")
        case .inTurn: return String(localized: "說話中")
        case .transcribingTurn: return String(localized: "轉錄中…")
        case .finalizing: return String(localized: "存檔中…")
        case .done: return String(localized: "已存檔")
        }
    }
}

private struct LevelMeter: View {
    let level: Double
    let speaking: Bool

    var body: some View {
        GeometryReader { geometry in
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(.quaternary)
                Capsule()
                    .fill(speaking ? Color.green : Color.secondary)
                    .frame(width: max(4, geometry.size.width * level))
                    .animation(.linear(duration: 0.1), value: level)
            }
        }
        .frame(height: 6)
    }
}
