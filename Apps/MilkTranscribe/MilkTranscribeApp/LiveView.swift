import MilkTranscribeCore
import MilkTranscribeData
import SwiftUI

/// 即時錄音：VAD＋Smart Turn 語意斷句，逐 turn 出現轉錄卡片。
struct LiveView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var selectedSource: LiveAudioSource = .microphone
    @State private var scenes: [CollectionRecord] = []
    @State private var selectedSceneId: String?
    // Core Audio process-tap probe 會建立硬體物件，第一次還會跳授權對話框。
    // 不放在 view 建構路徑；只有選到系統音訊來源時才觸發。
    @State private var micState: PermissionState = .unknown
    @State private var systemAudioState: PermissionState = .unknown
    @State private var confirmingDiscard = false
    // 逐字稿列表是否貼在底部；只有貼底時新 turn 才自動捲動，
    // 捲上去讀舊內容的人保有自己的位置。
    @State private var turnListPinnedToBottom = true

    private var isActive: Bool {
        model.liveIsEngaged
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
            do {
                scenes = try await model.services.listCollections()
            } catch {
                model.errorMessage = String(
                    localized: "讀取場景失敗：\(error.localizedDescription)")
            }
            micState = Permissions.microphone
            systemAudioState = Permissions.cachedSystemAudio
        }
        .onChange(of: selectedSource, initial: true) { _, source in
            guard source != .microphone else { return }
            systemAudioState = Permissions.probeSystemAudio()
        }
        .confirmationDialog(
            "放棄這段錄音？",
            isPresented: $confirmingDiscard,
            titleVisibility: .visible
        ) {
            Button("放棄錄音", role: .destructive) {
                // 明示放棄時把殘留的單輪錯誤一併清掉，
                // 免得回到 idle 後被重新渲染成「錄音已中止」的致命通知。
                model.liveError = nil
                Task { await model.cancelLive() }
            }
            Button("繼續錄音", role: .cancel) {}
        } message: {
            Text("尚未存檔的音訊與即時逐字稿會永久刪除。")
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
                    if selectedSource != .microphone {
                        Button("重新檢查") {
                            systemAudioState =
                                Permissions.probeSystemAudio(forceRefresh: true)
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                    }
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
                            // 殘留的單輪錯誤在停止當下清掉；存檔若失敗會重新填入。
                            model.liveError = nil
                            await model.stopLive()
                        } else {
                            // 先把授權問完再開錄，免得錄音看似開始卻是一片靜音
                            if selectedSource != .system, micState == .notDetermined {
                                micState = await Permissions.requestMicrophone()
                            }
                            guard !permissionDeniedForSelection else { return }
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
                .disabled(
                    model.liveState == .preparingModels
                        || model.liveState == .finalizing
                        || (!isActive && permissionDeniedForSelection))
                .help(
                    permissionDeniedForSelection
                        ? String(localized: "請先在系統設定允許所選音訊來源")
                        : "")

                if isActive {
                    Button("放棄") {
                        confirmingDiscard = true
                    }
                    .buttonStyle(.borderless)
                    // 存檔中不可放棄：cancel 會與進行中的 save 競速，落點不可預期
                    //（可能照樣存檔，對話框的「永久刪除」承諾就是假的）。
                    // .preparingModels 期間保持可按——錄音鈕那時也鎖著，這是唯一逃生口。
                    .disabled(model.liveState == .finalizing)
                }

                Spacer()

                // 載入模型／存檔都可能長達數十秒，光靠靜態文字看起來像當掉
                if model.liveState == .preparingModels
                    || model.liveState == .finalizing {
                    ProgressView()
                        .controlSize(.small)
                }
                Text(stateLabel)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            if !isActive {
                permissionNotice
            }

            if isActive {
                LevelMeter(level: model.liveLevel, speaking: model.liveState == .inTurn)
            }

            if let block = model.liveAdmissionBlock {
                admissionBlockNotice(block)
            }

            if let error = model.liveError {
                liveErrorNotice(error)
            }
        }
        .padding(12)
    }

    /// 本機 GPU 被批次工作佔住、即時錄音進不去。
    ///
    /// 這不是一般錯誤——顯示成紅字錯誤只會讓使用者反覆按錄音鈕。
    /// 產品原則是「不要用隱含降級糊弄，把破壞性選擇交回人手上」，
    /// 所以這裡給三個明確選項：取消那個工作／改用遠端運算／稍後再試。
    @ViewBuilder
    private func admissionBlockNotice(
        _ block: AppModel.LiveAdmissionBlock
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("本機 GPU 正被其他工作佔用，錄音無法開始", systemImage: "hourglass")
                .font(.callout.weight(.medium))
            Text(blockDetail(block))
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 10) {
                if let job = block.blockingJob {
                    Button("停止「\(job.kind.label)」") {
                        Task {
                            await model.cancelJob(id: job.id)
                            model.dismissLiveAdmissionBlock()
                        }
                    }
                }
                SettingsLink {
                    Text("改用遠端運算…")
                }
                Button("稍後再試") { model.dismissLiveAdmissionBlock() }
                    .buttonStyle(.borderless)
                Spacer()
            }
            .controlSize(.small)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
    }

    private func blockDetail(_ block: AppModel.LiveAdmissionBlock) -> String {
        let base = String(
            localized: "即時轉錄與檔案轉錄／摘要共用同一顆 GPU，一次只能跑一件。等待逾時後就沒有再繼續等，避免你對著一個看似在錄、其實沒在動的畫面說話。")
        guard let job = block.blockingJob else { return base }
        return String(
            format: String(localized: "目前佔用者：%1$@（%2$@）。"),
            job.kind.label, block.holderLabel) + base
    }

    /// 同一個 `liveError` 承載兩種嚴重度：session 還在錄的單輪失敗（轉錄照常繼續），
    /// 與 session 已終止的致命失敗（VAD／語意斷句／存檔失敗）。以「還在錄嗎」分流，
    /// 免得使用者分不清錄音是否還活著；致命訊息以肇因字串為主，不猜哪些音訊遺失
    /// （存檔失敗時音訊可能已部分寫入）。
    @ViewBuilder
    private func liveErrorNotice(_ detail: String) -> some View {
        if isActive {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
                VStack(alignment: .leading, spacing: 2) {
                    Text("這一段轉錄失敗，錄音仍在進行。")
                        .font(.callout.weight(.medium))
                    Text(detail)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                dismissErrorButton
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
        } else {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Label("錄音已中止", systemImage: "exclamationmark.octagon.fill")
                        .font(.callout.weight(.medium))
                        .foregroundStyle(.red)
                    Spacer(minLength: 8)
                    dismissErrorButton
                }
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Text("可按「開始錄音」重新開始。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.red.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    private var dismissErrorButton: some View {
        Button {
            model.liveError = nil
        } label: {
            Image(systemName: "xmark")
                .font(.caption)
        }
        .buttonStyle(.borderless)
        .accessibilityLabel("關閉錯誤訊息")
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
            // 容差抓一行左右：turnFinal 把「轉錄中…」換成正式段落時底部會長高一點，
            // 不該因此就被判定成「使用者捲走了」而停止跟隨。
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.contentOffset.y + geometry.containerSize.height
                    >= geometry.contentSize.height + geometry.contentInsets.bottom - 40
            } action: { _, pinned in
                turnListPinnedToBottom = pinned
            }
            .onChange(of: model.liveTurns.count) {
                guard turnListPinnedToBottom, let last = model.liveTurns.last else {
                    return
                }
                if reduceMotion {
                    proxy.scrollTo(last.id, anchor: .bottom)
                } else {
                    withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
        }
    }

    /// 所選來源缺哪個授權就先說，而不是等按下錄音、收不到聲音才丟錯誤字串。
    @ViewBuilder
    private var permissionNotice: some View {
        if selectedSource != .system, micState != .granted, micState != .unknown {
            permissionBar(
                message: String(localized: "尚未允許使用麥克風，錄不到你的聲音。"),
                request: micState == .notDetermined
                    ? { Task { micState = await Permissions.requestMicrophone() } }
                    : nil,
                openSettings: Permissions.openMicrophoneSettings)
        }
        if selectedSource != .microphone, systemAudioState != .granted {
            permissionBar(
                message: systemAudioPermissionMessage,
                openSettings: Permissions.openSystemAudioSettings)
        }
    }

    private var systemAudioPermissionMessage: String {
        switch systemAudioState {
        case .denied:
            return String(localized: "尚未允許系統音訊錄製，收不到系統播放的聲音。")
        case .unknown, .notDetermined:
            return String(localized: "目前無法確認系統音訊錄製權限。")
        case .granted:
            return ""
        }
    }

    private var permissionDeniedForSelection: Bool {
        let microphoneDenied =
            selectedSource != .system && micState == .denied
        let systemDenied =
            selectedSource != .microphone && systemAudioState == .denied
        return microphoneDenied || systemDenied
    }

    private func permissionBar(
        message: String, request: (() -> Void)? = nil,
        openSettings: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            Text(message)
                .font(.caption)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            if let request {
                Button("允許", action: request).controlSize(.small)
            }
            Button("系統設定", action: openSettings)
                .buttonStyle(.link)
                .font(.caption)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
        .frame(maxWidth: .infinity, alignment: .leading)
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
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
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
                    .animation(
                        reduceMotion ? nil : .linear(duration: 0.1),
                        value: level)
            }
        }
        .frame(height: 6)
        .accessibilityHidden(true)
    }
}
