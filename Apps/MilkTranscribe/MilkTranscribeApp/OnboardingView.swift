import MilkTranscribeCore
import MilkTranscribeEngine
import SwiftUI

/// 首次啟動的快速設定。收集使用者的名字與別稱 → 建立「我」這個人物，
/// 這些字會成為每段錄音預設的 hotword，讓模型第一次就把名字拼對。
/// 最後引導錄一段自我介紹，讓使用者立刻看到效果。
struct OnboardingView: View {
    @Environment(AppModel.self) private var model

    private enum Step { case profile, prepare, nudge }

    /// `ForEach(indices, id: \.self)` ＋ `$aliases[index]` ＋ `remove(at:)`
    /// 是已知的 index-out-of-range 崩潰組合：刪掉一列之後 SwiftUI 仍可能用舊索引
    /// 去讀 binding。給每列一個穩定身分就沒有這個問題。
    private struct AliasField: Identifiable, Equatable {
        let id = UUID()
        var text: String
    }

    @State private var step: Step = .profile
    @State private var name = ""
    @State private var aliases: [AliasField] = [AliasField(text: "")]
    @State private var working = false
    // 這張 sheet 蓋住 RootView 的 alert host，全域 errorMessage 在這裡彈不出來；
    // 儲存失敗改搬進這個本地 caption 顯示（見 captureSaveError）。
    @State private var saveError: String?
    // 權限狀態不放在 @State 預設值，避免 SwiftUI 重建時執行外部探測。
    @State private var micState: PermissionState = .unknown
    @State private var systemAudioState: PermissionState = .unknown

    var body: some View {
        VStack(spacing: 0) {
            switch step {
            case .profile: profileStep
            case .prepare: prepareStep
            case .nudge: nudgeStep
            }
        }
        .frame(width: 480)
        .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: Step 1 — 名字與別稱

    private var profileStep: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 8) {
                Image(systemName: "waveform.badge.mic")
                    .font(.system(size: 34))
                    .foregroundStyle(.tint)
                Text("歡迎使用 MILK Transcribe")
                    .font(.title.bold())
                Text(
                    "MILK Transcribe 在本機把錄音轉成逐字稿並辨識語者。先告訴我們你的名字和別人怎麼稱呼你——這些會成為辨識提示（hotword），讓模型一開始就把你的名字拼對。"
                )
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("你的名字")
                    .font(.headline)
                TextField("例如：林振可", text: $name)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(advanceIfPossible)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("別人可能怎麼稱呼你")
                    .font(.headline)
                Text("別稱、綽號、英文名——這些較難拼的字最能看出效果")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                ForEach($aliases) { $alias in
                    HStack(spacing: 6) {
                        TextField("別稱（可留空）", text: $alias.text)
                            .textFieldStyle(.roundedBorder)
                        Button {
                            aliases.removeAll { $0.id == alias.id }
                            if aliases.isEmpty { aliases = [AliasField(text: "")] }
                        } label: {
                            Image(systemName: "minus.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .frame(minWidth: 20, minHeight: 20)
                        .accessibilityLabel("移除別稱")
                        .disabled(aliases.count == 1 && alias.text.isEmpty)
                    }
                }
                Button {
                    aliases.append(AliasField(text: ""))
                } label: {
                    Label("新增別稱", systemImage: "plus.circle")
                        .font(.caption)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.tint)
            }

            if let saveError {
                Text(saveError)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Button("略過") {
                    Task {
                        saveError = nil
                        if await model.skipOnboarding() {
                            model.showOnboarding = false
                        } else {
                            captureSaveError()
                        }
                    }
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                // Esc 也要走「有記錄的略過」，不能讓 sheet 直接被關掉——
                // 那樣 onboardingCompleted 沒寫入，下次啟動又會跳出來。
                .keyboardShortcut(.cancelAction)
                Spacer()
                if working {
                    ProgressView()
                        .controlSize(.small)
                        .accessibilityLabel("正在儲存個人資料")
                }
                Button("下一步") { advanceIfPossible() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || working)
            }
        }
        .padding(28)
    }

    private func advanceIfPossible() {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !working else { return }
        working = true
        saveError = nil
        Task {
            let saved = await model.completeOnboarding(
                name: trimmed, aliases: aliases.map(\.text))
            working = false
            if saved { step = .prepare } else { captureSaveError() }
        }
    }

    /// 把 completeOnboarding／skipOnboarding 寫進全域 errorMessage 的失敗
    /// 搬到本地 caption 並清掉來源，免得 sheet 關閉後才冒出過期的 alert。
    private func captureSaveError() {
        saveError = model.errorMessage
        model.errorMessage = nil
    }

    // MARK: Step 2 — 權限與模型

    /// 過去這兩件事都要等到第一次錄音才會撞上：權限對話框突然跳出，
    /// 以及 1.8GB 模型在「模型處理中…」的轉圈後面靜靜下載好幾分鐘。
    private var prepareStep: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 8) {
                Image(systemName: "checklist")
                    .font(.system(size: 30))
                    .foregroundStyle(.tint)
                Text("開始之前")
                    .font(.title2.bold())
                Text("這兩件事現在處理好，第一次錄音就不會卡住。都可以稍後再說。")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            VStack(alignment: .leading, spacing: 10) {
                Text("錄音權限")
                    .font(.headline)
                permissionRow(
                    title: String(localized: "麥克風"),
                    detail: String(localized: "錄下你自己的聲音"),
                    state: micState,
                    request: {
                        Task { micState = await Permissions.requestMicrophone() }
                    },
                    openSettings: Permissions.openMicrophoneSettings)
                permissionRow(
                    title: String(localized: "系統音訊"),
                    detail: String(localized: "錄下視訊會議另一端的聲音（選用）"),
                    state: systemAudioState,
                    canRecheck: true,
                    request: {
                        systemAudioState =
                            Permissions.probeSystemAudio(forceRefresh: true)
                    },
                    openSettings: Permissions.openSystemAudioSettings)
            }

            VStack(alignment: .leading, spacing: 8) {
                Text("語音模型")
                    .font(.headline)
                if requiredModels.isEmpty || requiredBackendStates == nil {
                    // 磁碟進度與 runtime manifest 尚未一起掃完時，不猜測 readiness。
                    ProgressView()
                        .controlSize(.small)
                        .accessibilityLabel("正在檢查模型狀態")
                } else if requiredBackendStates?.allSatisfy({
                    ModelRuntimeReadiness.isReady($0)
                }) == true {
                    Label("已就緒", systemImage: "checkmark.circle.fill")
                        .font(.callout)
                        .foregroundStyle(.green)
                } else {
                    if modelsDownloaded {
                        Text("模型已下載，載入後即可開始使用。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    } else {
                        Text("轉錄與語者辨識需要約 \(remainingText) 的模型。現在下載，或等第一次轉錄時自動下載。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if model.preloadingModels {
                        ProgressView(value: downloadFraction)
                        Text("下載中…可以先繼續，下載會在背景進行。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        Button {
                            Task { await model.preloadModels() }
                        } label: {
                            if modelsDownloaded {
                                Label("載入模型", systemImage: "memorychip")
                            } else {
                                Label("現在下載", systemImage: "arrow.down.circle")
                            }
                        }
                    }
                    if let error = model.modelPreloadError {
                        Text(error)
                            .font(.caption)
                            .foregroundStyle(.red)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }

            HStack {
                // 名字與別稱都留在 @State，completeOnboarding 是 upsert，回頭改再前進是安全的。
                Button("返回") { step = .profile }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                Button("稍後再說") { step = .nudge }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .keyboardShortcut(.cancelAction)
                Spacer()
                Button("下一步") { step = .nudge }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(28)
        .task {
            micState = Permissions.microphone
            // Onboarding 不主動觸發選用的系統音訊授權；設定頁或 LiveView
            // 選到系統音訊來源時才 probe。這裡只顯示 session 內既有結果。
            systemAudioState = Permissions.cachedSystemAudio
            await model.refreshModelStatuses()
        }
    }

    /// 轉錄與語者辨識用得到的（即時模式的 VAD／斷句模型很小，跟著首次即時錄音下載即可）
    private var requiredModels: [ModelInfo] {
        model.modelStatuses.filter { $0.id == "moss" || $0.id == "fluid" }
    }

    /// `ModelInfo` only estimates byte progress. Runtime completeness from each
    /// backend is required before onboarding can claim the models are ready.
    private var requiredBackendStates: [BackendState]? {
        let ids = ["moss", "fluid"]
        let states = ids.compactMap { model.computeBackendStates[$0] }
        return states.count == ids.count ? states : nil
    }

    private var remainingMB: Double {
        requiredModels.reduce(0) { $0 + max(0, $1.expectedMB - $1.sizeMB) }
    }

    /// 同 SettingsView 的 guard：留 5MB 餘裕，免得預期值的小誤差
    /// 讓文案變成「需要約 0 MB 的模型」還催人下載。
    private var modelsDownloaded: Bool { remainingMB <= 5 }

    private var remainingText: String {
        let mb = remainingMB
        return mb >= 1024
            ? String(format: "%.1f GB", mb / 1024) : String(format: "%.0f MB", mb)
    }

    private var downloadFraction: Double {
        let expected = requiredModels.reduce(0) { $0 + $1.expectedMB }
        guard expected > 0 else { return 0 }
        return requiredModels.reduce(0) { $0 + min($1.sizeMB, $1.expectedMB) } / expected
    }

    @ViewBuilder
    private func permissionRow(
        title: String, detail: String, state: PermissionState,
        canRecheck: Bool = false,
        request: @escaping () -> Void, openSettings: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 8) {
            Image(systemName: state.symbol)
                .foregroundStyle(state.tint)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.callout)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(state.label)
                .font(.caption)
                .foregroundStyle(.secondary)
            switch state {
            case .notDetermined:
                Button("允許", action: request)
                    .controlSize(.small)
            case .denied:
                if canRecheck {
                    Button("重新檢查", action: request)
                        .controlSize(.small)
                }
                Button("開啟系統設定", action: openSettings)
                    .controlSize(.small)
            case .unknown where canRecheck:
                Button("檢查", action: request)
                    .controlSize(.small)
            case .granted, .unknown:
                EmptyView()
            }
        }
    }

    // MARK: Step 3 — 立刻試錄

    private var nudgeStep: some View {
        VStack(spacing: 16) {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 40))
                .foregroundStyle(.green)
            Text("設定完成！")
                .font(.title2.bold())
            Text(
                "現在錄一段 10 秒自我介紹試試——說出你的名字，看看 MILK Transcribe 是不是一次就把它拼對了。"
            )
            .font(.callout)
            .foregroundStyle(.secondary)
            .multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)

            if model.preloadingModels {
                Label("模型還在下載，第一段錄音的轉錄會等它完成。", systemImage: "arrow.down.circle")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Button("返回") { step = .prepare }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                Button("稍後再說") {
                    model.showOnboarding = false
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .keyboardShortcut(.cancelAction)
                Spacer()
                Button {
                    model.sidebarSelection = .live
                    model.showOnboarding = false
                } label: {
                    Label("開始錄音", systemImage: "mic.fill")
                }
                .keyboardShortcut(.defaultAction)
            }
            .padding(.top, 4)
        }
        .padding(28)
    }
}
