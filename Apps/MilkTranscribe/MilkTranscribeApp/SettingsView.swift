import AppKit
import MilkTranscribeCore
import MilkTranscribeData
import MilkTranscribeEngine
import MilkTranscribeRemote
import SwiftUI

struct SettingsView: View {
    var body: some View {
        TabView {
            GeneralSettingsTab()
                .tabItem { Label("一般", systemImage: "gearshape") }
            PostProcessingSettingsTab()
                .tabItem { Label("後處理", systemImage: "wand.and.stars") }
            ModelSettingsTab()
                .tabItem { Label("模型", systemImage: "cpu") }
            AboutTab()
                .tabItem { Label("關於", systemImage: "info.circle") }
        }
        .frame(width: 540, height: 440)
    }
}

// MARK: - 一般

private struct GeneralSettingsTab: View {
    @Environment(AppModel.self) private var model

    private enum Field { case port, token }
    @FocusState private var focused: Field?

    @State private var port = ""
    @State private var portError: String?
    @State private var token = ""
    @State private var revealToken = false
    @State private var confirmTokenRegeneration = false
    /// 這個分頁自己的讀寫錯誤。設定視窗是獨立 scene，主視窗的全域 alert
    /// 無法在這裡呈現，錯誤必須就地顯示（同 remoteTranscriptionSaveError 的做法）。
    @State private var settingsError: String?
    @State private var autoThreshold = Self.defaultAuto
    @State private var suggestThreshold = Self.defaultSuggest
    @State private var remoteTranscriptionEnabled = false
    @State private var remoteTranscriptionURL = ""
    @State private var remoteTranscriptionToken = ""
    @State private var remoteTranscriptionModelId = AppModel.defaultRemoteModelId
    @State private var remoteTranscriptionSaving = false
    @State private var remoteTranscriptionSaveError: String?
    /// 已套用（持久化）的遠端運算設定快照。狀態列要反映「實際生效的」，
    /// 不是還沒按「套用」的表單值——否則切掉開關就顯示「本機」會是謊話。
    @State private var savedRemoteEnabled = false
    @State private var savedRemoteURL = ""
    @State private var savedRemoteToken = ""
    @State private var savedRemoteModelId = AppModel.defaultRemoteModelId
    @State private var savedRemoteSendsHotwords = true
    /// load() 填 @State 時不得觸發 onChange 的自動存檔
    @State private var loaded = false
    /// 送不送 hotword（場景人物的姓名與別稱＋詞彙表）到遠端
    @State private var remoteSendsHotwords = true
    /// 外送告知 sheet 的內容；非 nil 時顯示
    @State private var egressDisclosure: RemoteEgressDisclosureBox?
    @State private var loadingDisclosure = false
    // system-audio probe 會實際建立 process tap，第一次呼叫會觸發系統的
    //「錄製系統音訊」授權對話框（見 Permissions.swift 的約定），所以開設定頁
    // 只讀快取；真正的 probe 只由「重新檢查」按鈕明確觸發。
    @State private var micState: PermissionState = .unknown
    @State private var systemAudioState: PermissionState = .unknown

    private static let defaultAuto = 0.62
    private static let defaultSuggest = 0.50

    var body: some View {
        Form {
            if let settingsError {
                Section {
                    Label(settingsError, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.red)
                        .textSelection(.enabled)
                }
            }

            Section("錄音權限") {
                permissionRow(
                    title: String(localized: "麥克風"),
                    state: micState,
                    request: { Task { micState = await Permissions.requestMicrophone() } },
                    openSettings: Permissions.openMicrophoneSettings)
                systemAudioPermissionRow
            }

            Section("HTTP API（重啟 app 後生效）") {
                TextField("Port", text: $port)
                    .focused($focused, equals: .port)
                    .onSubmit { savePort() }
                if let portError {
                    Text(portError)
                        .font(.caption)
                        .foregroundStyle(.red)
                }
                HStack {
                    Group {
                        if revealToken {
                            TextField("Bearer token（留空＝不驗證）", text: $token)
                        } else {
                            SecureField("Bearer token（留空＝不驗證）", text: $token)
                        }
                    }
                    .focused($focused, equals: .token)
                    .onSubmit { saveToken() }
                    Button {
                        revealToken.toggle()
                    } label: {
                        Image(systemName: revealToken ? "eye.slash" : "eye")
                    }
                    .frame(minWidth: 20, minHeight: 20)
                    .help(revealToken ? "隱藏" : "顯示")
                    .accessibilityLabel(revealToken ? "隱藏 token" : "顯示 token")
                    Button("產生") {
                        // 既有 token 沒有任何備份（SecureField 連看都看不到），
                        // 直接取代等於讓所有發出去的 API 憑證靜默失效——要先確認。
                        if token.isEmpty {
                            generateToken()
                        } else {
                            confirmTokenRegeneration = true
                        }
                    }
                    .confirmationDialog(
                        "取代現有 token？",
                        isPresented: $confirmTokenRegeneration,
                        titleVisibility: .visible
                    ) {
                        Button("產生新 token", role: .destructive) {
                            generateToken()
                        }
                        Button("取消", role: .cancel) {}
                    } message: {
                        Text("舊 token 不會保留；app 重啟後，現有的 API 用戶端將無法再存取。")
                    }
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(token, forType: .string)
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                    .frame(minWidth: 20, minHeight: 20)
                    .disabled(token.isEmpty)
                    .help("複製 token")
                    .accessibilityLabel("複製 token")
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
                if model.summaryProvider == .local,
                    !ModelRuntimeReadiness.isReady(
                        model.computeBackendStates["bonsai"])
                {
                    Label(
                        "摘要模型尚未下載完成，可在「模型」分頁預先下載。",
                        systemImage: "info.circle"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }

            remoteComputeSection

            Section {
                LabeledContent(
                    String(format: String(localized: "自動指派 ≥ %.2f"), autoThreshold)
                ) {
                    Slider(value: $autoThreshold, in: 0.5...0.8) { editing in
                        if !editing { saveThresholds() }
                    }
                }
                LabeledContent(
                    String(format: String(localized: "顯示建議 ≥ %.2f"), suggestThreshold)
                ) {
                    Slider(value: $suggestThreshold, in: 0.3...0.65) { editing in
                        if !editing { saveThresholds() }
                    }
                }
                Text(
                    "相似度高於「自動指派」直接認定是同一人；介於兩者之間只顯示建議，等你確認。實測參考：同一人跨錄音約 0.9+，同麥克風不同人約 0.48。"
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            } header: {
                HStack {
                    Text("語者辨識門檻")
                    Spacer()
                    if autoThreshold != Self.defaultAuto
                        || suggestThreshold != Self.defaultSuggest
                    {
                        Button("還原預設") {
                            autoThreshold = Self.defaultAuto
                            suggestThreshold = Self.defaultSuggest
                            saveThresholds()
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .sheet(item: $egressDisclosure) { box in
            RemoteEgressDisclosureSheet(disclosure: box.value) {
                Task {
                    await model.acknowledgeRemoteEgress(
                        host: box.value.endpoint.host)
                    egressDisclosure = nil
                    await saveRemoteTranscription()
                }
            } onCancel: {
                egressDisclosure = nil
            }
        }
        .task {
            micState = Permissions.microphone
            systemAudioState = Permissions.cachedSystemAudio
            await load()
            await model.refreshModelStatuses()
        }
        // 切走輸入框就存檔——過去只有按 Enter 才會儲存，改了直接關視窗會靜默丟失
        .onChange(of: focused) { previous, _ in
            switch previous {
            case .port: savePort()
            case .token: saveToken()
            case nil: break
            }
        }
        // 關閉遠端運算立即存檔生效：停用不需要外送確認（也不清除既有確認，
        // 見 applyRemoteTranscription），拖到「套用」只會讓使用者以為已經關了、
        // 音訊卻還在外送。啟用維持走「套用」的告知流程，不在這裡偷跑。
        .onChange(of: remoteTranscriptionEnabled) { _, newValue in
            guard loaded, !newValue else { return }
            Task { await saveRemoteTranscription() }
        }
    }

    // MARK: 檔案轉錄運算（遠端）

    /// 開啟遠端運算＝把原始音訊與（預設）人物名冊送到第三方端點。
    /// 資料送出去就收不回來，所以這一區必須先讓使用者看見「實際會送出什麼」再確認。
    @ViewBuilder
    private var remoteComputeSection: some View {
        Section("檔案轉錄運算") {
            Toggle("優先使用遠端運算", isOn: $remoteTranscriptionEnabled)
            TextField(
                "服務 URL（例如 https://compute.example.com/）",
                text: $remoteTranscriptionURL)
                .disabled(!remoteTranscriptionEnabled)
            SecureField(
                "Bearer token（選填）",
                text: $remoteTranscriptionToken)
                .disabled(!remoteTranscriptionEnabled)
            TextField(
                "模型 repository@immutable-revision",
                text: $remoteTranscriptionModelId)
                .disabled(!remoteTranscriptionEnabled)
            Toggle("連場景人物的姓名與別稱一起送出（提升辨識準確度）", isOn: $remoteSendsHotwords)
                .disabled(!remoteTranscriptionEnabled)
            Text(
                "關掉之後不會送出任何人名、別稱或詞彙表，但這些字的轉錄準確度會下降（hotword 對準確度是實測有效的）。"
            )
            .font(.caption)
            .foregroundStyle(.secondary)

            Label(
                "音訊會離開這台 Mac：整段錄音會以無損格式逐塊上傳到你設定的端點。",
                systemImage: "arrow.up.forward.app"
            )
            .font(.caption)
            .foregroundStyle(.secondary)

            HStack {
                Button("檢視會送出的內容…") {
                    Task { await showDisclosure() }
                }
                .disabled(
                    !remoteTranscriptionEnabled || loadingDisclosure
                        || remoteTranscriptionSaving)
                Button("套用") {
                    Task { await applyRemoteTranscription() }
                }
                .disabled(remoteTranscriptionSaving)
                if remoteTranscriptionSaving || loadingDisclosure {
                    ProgressView().controlSize(.small)
                }
                if hasUnappliedRemoteChanges {
                    Label("尚未套用", systemImage: "exclamationmark.circle")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                // 狀態列反映「已套用」的設定，不是表單值——
                // 表單改了但沒按「套用」時，說「目前偏好：本機」會是謊話。
                if savedRemoteEnabled {
                    if let state = model.remoteTranscriptionState {
                        Text(remoteStateLabel(state))
                            .font(.caption)
                            .foregroundStyle(
                                state.isAvailable ? Color.secondary : Color.red)
                    } else {
                        Text("目前偏好：遠端")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                } else {
                    Text("目前偏好：本機")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            if let host = model.remoteEgressAcknowledgedHost {
                Label(
                    String(format: String(localized: "已確認外送對象：%@"), host),
                    systemImage: "checkmark.seal"
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            if let error =
                remoteTranscriptionSaveError ?? model.remoteTranscriptionError
            {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.red)
                    .textSelection(.enabled)
            }
            Text(
                "遠端健康檢查或暖機失敗時，會在送出區塊前改用本機；執行中失敗時會丟棄該輪遠端暫存結果，從第一塊起以本機重跑整份轉錄。"
            )
            .font(.caption)
            .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private func permissionRow(
        title: String, state: PermissionState,
        request: @escaping () -> Void, openSettings: @escaping () -> Void
    ) -> some View {
        LabeledContent(title) {
            HStack(spacing: 6) {
                Image(systemName: state.symbol).foregroundStyle(state.tint)
                Text(state.label).foregroundStyle(.secondary)
                switch state {
                case .notDetermined:
                    Button("允許", action: request).controlSize(.small)
                case .denied:
                    Button("開啟系統設定", action: openSettings).controlSize(.small)
                case .granted, .unknown:
                    EmptyView()
                }
            }
        }
    }

    private var systemAudioPermissionRow: some View {
        LabeledContent(String(localized: "系統音訊錄製")) {
            HStack(spacing: 6) {
                Image(systemName: systemAudioState.symbol)
                    .foregroundStyle(systemAudioState.tint)
                Text(systemAudioState.label)
                    .foregroundStyle(.secondary)
                Button("重新檢查") {
                    systemAudioState = Permissions.probeSystemAudio(forceRefresh: true)
                }
                .controlSize(.small)
                if systemAudioState == .denied {
                    Button("開啟系統設定", action: Permissions.openSystemAudioSettings)
                        .controlSize(.small)
                }
            }
        }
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
        do {
            port = String(
                try await model.services.settingInt(
                    SettingsRepository.Key.serverPort, default: 27121))
            token =
                try await model.services.setting(
                    SettingsRepository.Key.serverToken) ?? ""
            autoThreshold =
                try await model.services.settingDouble(
                    SettingsRepository.Key.identifyAutoThreshold,
                    default: Self.defaultAuto)
            suggestThreshold =
                try await model.services.settingDouble(
                    SettingsRepository.Key.identifySuggestThreshold,
                    default: Self.defaultSuggest)
            remoteTranscriptionEnabled =
                try await model.services.setting(
                    SettingsRepository.Key.remoteTranscriptionEnabled) == "1"
            remoteTranscriptionURL =
                try await model.services.setting(
                    SettingsRepository.Key.remoteTranscriptionURL) ?? ""
            remoteTranscriptionToken =
                try await model.services.setting(
                    SettingsRepository.Key.remoteTranscriptionToken) ?? ""
            remoteTranscriptionModelId =
                try await model.services.setting(
                    SettingsRepository.Key.remoteTranscriptionModelId)
                ?? AppModel.defaultRemoteModelId
            savedRemoteEnabled = remoteTranscriptionEnabled
            savedRemoteURL = remoteTranscriptionURL
            savedRemoteToken = remoteTranscriptionToken
            savedRemoteModelId = remoteTranscriptionModelId
        } catch {
            settingsError = String(
                localized: "讀取設定失敗：\(error.localizedDescription)")
            return
        }
        do {
            remoteSendsHotwords = try await model.loadRemoteHotwordPolicy() == .send
            try await model.refreshRemoteEgressAcknowledgement()
        } catch {
            settingsError = String(
                localized: "讀取遠端運算設定失敗：\(error.localizedDescription)")
        }
        savedRemoteSendsHotwords = remoteSendsHotwords
        loaded = true
    }

    /// 只接受合法的 TCP port。存進沒驗證的值會讓下次啟動的 UInt16(...) 直接 trap，
    /// 而且因為是在啟動階段崩潰，使用者再也打不開設定頁改回來。
    private func savePort() {
        guard let value = Int(port.trimmingCharacters(in: .whitespaces)),
            (1024...65535).contains(value)
        else {
            portError = String(localized: "Port 必須介於 1024–65535")
            return
        }
        portError = nil
        save(SettingsRepository.Key.serverPort, String(value))
    }

    private func saveToken() {
        save(SettingsRepository.Key.serverToken, token.isEmpty ? nil : token)
    }

    private func generateToken() {
        token = UUID().uuidString
        saveToken()
    }

    private func saveThresholds() {
        // 建議門檻高於自動門檻是矛盾狀態（比自動指派還嚴格的「建議」永遠不會出現）
        if suggestThreshold > autoThreshold { suggestThreshold = autoThreshold }
        save(
            SettingsRepository.Key.identifyAutoThreshold,
            String(format: "%.2f", autoThreshold))
        save(
            SettingsRepository.Key.identifySuggestThreshold,
            String(format: "%.2f", suggestThreshold))
    }

    private func save(_ key: String, _ value: String?) {
        Task {
            do {
                try await model.services.setSetting(key, value: value)
                settingsError = nil
            } catch {
                settingsError = String(
                    localized: "儲存設定失敗：\(error.localizedDescription)")
            }
        }
    }

    private var remoteHotwordPolicy: RemoteHotwordPolicy {
        remoteSendsHotwords ? .send : .strip
    }

    /// 表單值與已套用（持久化）的設定不一致。比對用 trim 過的值，
    /// 因為 `configureRemoteTranscription` 持久化前會 trim。
    private var hasUnappliedRemoteChanges: Bool {
        if remoteTranscriptionEnabled != savedRemoteEnabled { return true }
        guard remoteTranscriptionEnabled else { return false }
        return remoteTranscriptionURL.trimmingCharacters(in: .whitespacesAndNewlines)
            != savedRemoteURL
            || remoteTranscriptionToken.trimmingCharacters(in: .whitespacesAndNewlines)
                != savedRemoteToken
            || remoteTranscriptionModelId.trimmingCharacters(in: .whitespacesAndNewlines)
                != savedRemoteModelId
            || remoteSendsHotwords != savedRemoteSendsHotwords
    }

    /// 顯示「實際會送出什麼」。清單直接來自 `HotwordPromptBuilder`，
    /// 與真正送進 `options.prompt` 的內容是同一份資料。
    private func showDisclosure() async {
        guard !loadingDisclosure else { return }
        loadingDisclosure = true
        defer { loadingDisclosure = false }
        do {
            egressDisclosure = RemoteEgressDisclosureBox(
                value: try await model.remoteEgressDisclosure(
                    baseURL: remoteTranscriptionURL,
                    bearerToken: remoteTranscriptionToken,
                    expectedModelId: remoteTranscriptionModelId,
                    hotwordPolicy: remoteHotwordPolicy))
            remoteTranscriptionSaveError = nil
        } catch {
            remoteTranscriptionSaveError = AppModel.describe(error)
        }
    }

    /// 啟用遠端運算之前，若這個 host 還沒被確認過，先跳出外送告知。
    /// 確認是給「人」的：換了 host 就要重新看一次。
    private func applyRemoteTranscription() async {
        guard remoteTranscriptionEnabled else {
            // 停用不需要確認，也**不清除**既有的確認紀錄
            //（只是暫時關掉，重開同一個 host 不必再問一次）。
            await saveRemoteTranscription()
            return
        }
        do {
            let disclosure = try await model.remoteEgressDisclosure(
                baseURL: remoteTranscriptionURL,
                bearerToken: remoteTranscriptionToken,
                expectedModelId: remoteTranscriptionModelId,
                hotwordPolicy: remoteHotwordPolicy)
            if try await model.services.remoteEgressIsAcknowledged(
                host: disclosure.endpoint.host)
            {
                await saveRemoteTranscription()
            } else {
                egressDisclosure = RemoteEgressDisclosureBox(value: disclosure)
            }
            remoteTranscriptionSaveError = nil
        } catch {
            remoteTranscriptionSaveError = AppModel.describe(error)
        }
    }

    private func saveRemoteTranscription() async {
        guard !remoteTranscriptionSaving else { return }
        remoteTranscriptionSaving = true
        defer { remoteTranscriptionSaving = false }
        do {
            try await model.configureRemoteTranscription(
                enabled: remoteTranscriptionEnabled,
                baseURL: remoteTranscriptionURL,
                bearerToken: remoteTranscriptionToken,
                expectedModelId: remoteTranscriptionModelId,
                hotwordPolicy: remoteHotwordPolicy)
            remoteTranscriptionSaveError = nil
            savedRemoteEnabled = remoteTranscriptionEnabled
            savedRemoteURL = remoteTranscriptionURL
                .trimmingCharacters(in: .whitespacesAndNewlines)
            savedRemoteToken = remoteTranscriptionToken
                .trimmingCharacters(in: .whitespacesAndNewlines)
            savedRemoteModelId = remoteTranscriptionModelId
                .trimmingCharacters(in: .whitespacesAndNewlines)
            savedRemoteSendsHotwords = remoteSendsHotwords
        } catch {
            remoteTranscriptionSaveError = AppModel.describe(error)
        }
    }

    private func remoteStateLabel(_ state: BackendState) -> String {
        if ModelRuntimeReadiness.isReady(state) {
            return String(localized: "遠端服務可用")
        }
        if state.isAvailable, state.needsDownload {
            return String(localized: "遠端服務尚未完成模型準備")
        }
        return String(
            localized:
                "遠端不可用：\(state.unavailableReason ?? String(localized: "原因不明"))")
    }
}

// MARK: - 資料外送告知

/// `sheet(item:)` 需要 Identifiable。刻意用包裝型別而不是對 MilkTranscribeCore 的
/// `RemoteEgressDisclosure` 加 retroactive conformance——那會在上游哪天自己補上
/// `Identifiable` 時變成衝突。
struct RemoteEgressDisclosureBox: Identifiable {
    let value: RemoteEgressDisclosure
    var id: String { value.endpoint.host }
}

/// 「開啟遠端運算之後，哪些資料會離開這台 Mac」。
///
/// 逐字列出實際會送出的人名與詞彙——這是隱私告知，估計值或摘要都不夠：
/// 使用者要能自己判斷「這些字送出去我可以接受嗎」。
private struct RemoteEgressDisclosureSheet: View {
    let disclosure: RemoteEgressDisclosure
    let onAcknowledge: () -> Void
    let onCancel: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 8) {
                Text("這些資料會離開這台 Mac")
                    .font(.title3.bold())
                Text(
                    String(
                        format: String(localized: "目的地：%@"), disclosure.endpoint.host)
                )
                .font(.callout)
                .textSelection(.enabled)
                if !disclosure.endpoint.isEncrypted {
                    Label("這個連線沒有加密（http）", systemImage: "lock.open.trianglebadge.exclamationmark")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                Text("資料送出去就收不回來。請確認你信任這個端點的營運者。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(20)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    ForEach(disclosure.categories, id: \.rawValue) { category in
                        HStack(alignment: .top, spacing: 8) {
                            Image(systemName: symbol(category))
                                .foregroundStyle(.orange)
                                .frame(width: 18)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(title(category)).font(.callout.weight(.medium))
                                Text(detail(category))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }

                    if disclosure.endpoint.sendsHotwords, !disclosure.scenes.isEmpty {
                        Divider()
                        Text("實際會送出的詞彙（逐字）")
                            .font(.callout.weight(.medium))
                        ForEach(disclosure.scenes) { scene in
                            if !scene.hotwords.isEmpty {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(scene.name)
                                        .font(.caption.weight(.semibold))
                                    Text(scene.hotwords.joined(separator: "、"))
                                        .font(.caption.monospaced())
                                        .foregroundStyle(.secondary)
                                        .textSelection(.enabled)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                        }
                        Text(
                            String.localizedStringWithFormat(
                                String(localized: "共 %lld 個詞。"),
                                disclosure.totalHotwordCount)
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            Divider()

            HStack {
                Spacer()
                Button("取消", action: onCancel)
                    .keyboardShortcut(.cancelAction)
                // 刻意沒有 .defaultAction：這是不可逆資料外送的同意鈕，
                // 連按 Return 不該等於「我讀過並同意」。Esc（取消）仍是安全出口。
                Button("我了解，啟用遠端運算", action: onAcknowledge)
            }
            .padding(16)
        }
        .frame(width: 520, height: 480)
    }

    private func symbol(_ category: RemoteEgressCategory) -> String {
        switch category {
        case .audioChunks: "waveform"
        case .personNamesAndAliases: "person.text.rectangle"
        case .vocabularyTerms: "textformat.abc"
        case .recordingIdentifier: "number"
        case .bearerToken: "key"
        }
    }

    private func title(_ category: RemoteEgressCategory) -> String {
        switch category {
        case .audioChunks: String(localized: "原始音訊")
        case .personNamesAndAliases: String(localized: "人物姓名與別稱")
        case .vocabularyTerms: String(localized: "場景詞彙表")
        case .recordingIdentifier: String(localized: "錄音識別碼與時間範圍")
        case .bearerToken: String(localized: "你設定的 bearer token")
        }
    }

    private func detail(_ category: RemoteEgressCategory) -> String {
        switch category {
        case .audioChunks:
            String(localized: "整段錄音會以無損格式逐塊上傳，內容包含所有講過的話。")
        case .personNamesAndAliases:
            String(localized: "場景成員的姓名與別稱會放進辨識提示，每一塊都會送出。")
        case .vocabularyTerms:
            String(localized: "場景詞彙表的啟用集會放進辨識提示，每一塊都會送出。")
        case .recordingIdentifier:
            String(localized: "錄音的內部識別碼與每塊的起訖秒數，用來讓伺服器去重。")
        case .bearerToken:
            String(localized: "只會送往這個端點，用來通過它的授權檢查。")
        }
    }
}

// MARK: - 後處理

private struct PostProcessingSettingsTab: View {
    @Environment(AppModel.self) private var model
    @State private var configuration = PostProcessConfiguration.default
    @State private var loaded = false
    /// 設定視窗是獨立 scene，主視窗的全域 alert 呈現不了——錯誤就地顯示並給重試。
    @State private var loadError: String?

    var body: some View {
        Form {
            if let loadError {
                Section {
                    Label(loadError, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.red)
                        .textSelection(.enabled)
                    Button("重試") {
                        Task { await loadConfiguration() }
                    }
                }
            }

            Section {
                Toggle(
                    "智慧標點與斷句",
                    isOn: $configuration.smartFormattingEnabled
                )
                .disabled(
                    !smartFormattingAvailable
                        && !configuration.smartFormattingEnabled)
                Text("支援中文、英文及其他語言；只整理標點與斷句，保留原本語言，不翻譯內容。")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if !smartFormattingAvailable {
                    Label(
                        configuration.smartFormattingEnabled
                            ? "智慧格式化模型目前不可用；新錄音會保留原文，模型就緒後才會套用。"
                            : "智慧格式化需要先在「模型」分頁下載摘要與格式化模型。",
                        systemImage: "info.circle"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            } header: {
                Text("所有語言")
            }
            // 讀取失敗時鎖住表單：onChange 的 `guard loaded` 會丟棄所有寫入，
            // 表單開著會讓編輯靜默消失。
            .disabled(!loaded)

            Section {
                Picker(
                    "中文字體",
                    selection: $configuration.chineseConversion
                ) {
                    Text("保留原文").tag(
                        PostProcessConfiguration.ChineseConversion.unchanged)
                    Text("簡體轉繁體（台灣用語）").tag(
                        PostProcessConfiguration.ChineseConversion.simplifiedToTaiwan)
                    Text("繁體轉簡體").tag(
                        PostProcessConfiguration.ChineseConversion.traditionalToSimplified)
                }

                Toggle(
                    "CJK 與拉丁字元間加入空格",
                    isOn: $configuration.cjkLatinSpacingEnabled)

                Text("這兩項只會改動中文、日文、韓文與拉丁字元相鄰的內容；純英文逐字稿不受影響。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } header: {
                Text("中文與 CJK")
            }
            .disabled(!loaded)

            Section {
                Label(currentPipelineSummary, systemImage: currentPipelineIcon)
                Text("每次匯入音訊或結束即時錄音後自動套用。變更不會改動既有逐字稿；可在錄音頁的「更多」選單依新設定重新處理。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } header: {
                HStack {
                    Text("自動套用")
                    Spacer()
                    if configuration != .default {
                        Button("還原預設") {
                            configuration = .default
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                    }
                }
            }
            .disabled(!loaded)
        }
        .formStyle(.grouped)
        .task {
            await loadConfiguration()
            await model.refreshModelStatuses()
        }
        .onChange(of: configuration) { _, newValue in
            guard loaded else { return }
            model.setAutomaticPostProcessConfiguration(newValue)
        }
    }

    private func loadConfiguration() async {
        do {
            let raw = try await model.services.setting(
                SettingsRepository.Key.postprocessDefaultChain)
            configuration = PostProcessConfiguration(
                chain: model.services.postProcess.parseChain(raw))
            loaded = true
            loadError = nil
        } catch {
            loadError = String(
                localized: "讀取後處理設定失敗：\(error.localizedDescription)")
        }
    }

    private var smartFormattingAvailable: Bool {
        model.services.postProcess.isSmartFormatAvailable
    }

    private var currentPipelineIcon: String {
        configuration.chain.isEmpty ? "text.badge.xmark" : "checkmark.circle.fill"
    }

    private var currentPipelineSummary: String {
        var steps: [String] = []
        if configuration.smartFormattingEnabled {
            steps.append(String(localized: "智慧標點"))
        }
        switch configuration.chineseConversion {
        case .unchanged:
            break
        case .simplifiedToTaiwan:
            steps.append(String(localized: "簡體轉繁體"))
        case .traditionalToSimplified:
            steps.append(String(localized: "繁體轉簡體"))
        }
        if configuration.cjkLatinSpacingEnabled {
            steps.append(String(localized: "CJK／拉丁間距"))
        }
        return steps.isEmpty
            ? String(localized: "不自動處理，保留模型原文")
            : String(
                format: String(localized: "套用順序：%@"),
                steps.joined(separator: " → "))
    }
}

// MARK: - 模型

private struct ModelSettingsTab: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section("模型狀態") {
                ForEach(model.modelStatuses) { info in
                    ModelRow(
                        info: info,
                        backendState: model.computeBackendStates[info.id],
                        active: model.preloadingModelId == info.id)
                }
            }
            Section {
                HStack {
                    Button("下載／載入全部模型") {
                        Task { await model.preloadModels() }
                    }
                    .disabled(model.preloadingModels)
                    Button("卸載模型（釋放記憶體）") {
                        Task { await model.unloadModels() }
                    }
                    .disabled(model.preloadingModels)
                    if model.preloadingModels { ProgressView().controlSize(.small) }
                }
                if let error = model.modelPreloadError {
                    Label(error, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.red)
                        .textSelection(.enabled)
                }
                // 留點餘裕，免得預期值的小誤差變成「尚需下載約 0 MB」
                if remainingMB > 5 {
                    Text("尚需下載約 \(ModelRow.sizeText(remainingMB))。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Text("轉錄與摘要會在需要時自動下載模型；閒置 30 分鐘自動卸載以釋放記憶體。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .task { await model.refreshModelStatuses() }
    }

    private var remainingMB: Double {
        model.modelStatuses.reduce(0) { $0 + max(0, $1.expectedMB - $1.sizeMB) }
    }
}

/// 一列模型：狀態圖示、說明，下載未完成時顯示進度條與已下載／預期大小。
private struct ModelRow: View {
    let info: ModelInfo
    let backendState: BackendState?
    let active: Bool

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .foregroundStyle(iconColor)
                .frame(width: 16)
            VStack(alignment: .leading, spacing: 2) {
                Text(info.name)
                Text(info.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let backendState {
                    Text(runtimeLabel(backendState))
                        .font(.caption2)
                        .foregroundStyle(
                            backendState.isAvailable
                                ? Color.secondary
                                : Color.red)
                }
                if backendState?.needsDownload == true {
                    ProgressView(value: info.fraction)
                        .controlSize(.small)
                }
            }
            Spacer()
            Text(sizeLabel)
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }

    private var icon: String {
        if active { return "arrow.down.circle.fill" }
        guard let backendState else {
            return info.sizeMB < 1
                ? "arrow.down.circle.dotted"
                : "circle.dotted"
        }
        if !backendState.isAvailable {
            return "exclamationmark.triangle.fill"
        }
        if ModelRuntimeReadiness.isReady(backendState) {
            return "checkmark.circle.fill"
        }
        return info.sizeMB < 1
            ? "arrow.down.circle.dotted"
            : "circle.dotted"
    }

    private var iconColor: Color {
        if active { return .accentColor }
        if backendState?.isAvailable == false { return .red }
        if ModelRuntimeReadiness.isReady(backendState) { return .green }
        return info.sizeMB < 1 ? .secondary : .orange
    }

    private var sizeLabel: String {
        if backendState?.needsDownload == true {
            guard info.sizeMB >= 1 else {
                return String(
                    format: String(localized: "未下載 · 約 %@"),
                    Self.sizeText(info.expectedMB))
            }
            return "\(Self.sizeText(info.sizeMB)) / \(Self.sizeText(info.expectedMB))"
        }
        if info.sizeMB < 1 {
            return String(
                format: String(localized: "未下載 · 約 %@"), Self.sizeText(info.expectedMB))
        }
        return Self.sizeText(info.sizeMB)
    }

    static func sizeText(_ mb: Double) -> String {
        mb >= 1024
            ? String(format: "%.1f GB", mb / 1024)
            : String(format: "%.0f MB", mb)
    }

    private func runtimeLabel(_ state: BackendState) -> String {
        let location =
            state.location == .local
            ? String(localized: "本機") : String(localized: "遠端")
        if !state.isAvailable {
            return "\(location)・\(state.unavailableReason ?? String(localized: "不可用"))"
        }
        return state.needsDownload
            ? "\(location)・\(String(localized: "需要下載"))"
            : "\(location)・\(String(localized: "可用"))"
    }
}

// MARK: - 關於

private struct AboutTab: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("MILK Transcribe")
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
