import AppKit
import SwiftUI

@main
struct MilkTranscribeApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var model = AppModel()

    init() {
        // adaptor 的 delegate 在任何 Scene 建立之前就存在；termination 攔截
        // 需要 model，必須在這裡交接，不能等視圖出現。
        appDelegate.model = model
    }

    var body: some Scene {
        // 單一視窗 scene：AppModel 是全 app 共用狀態（導覽、警示、抽屜都掛在上面），
        // WindowGroup 能開出的第二個視窗只會是第一個的完全鏡像。
        Window("MILK Transcribe", id: "main") {
            RootView()
                .environment(model)
                .frame(minWidth: 900, minHeight: 560)
        }
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("轉錄音訊檔…") {
                    model.requestAudioImport()
                }
                .keyboardShortcut("o", modifiers: .command)
                .disabled(!model.startupReady)
            }
            // 摘要抽屜是檢視狀態，歸「顯示方式」選單；⇧⌘S 讓給系統的另存新檔慣例。
            CommandGroup(after: .sidebar) {
                Button(model.summaryVisible ? "隱藏摘要" : "顯示摘要") {
                    model.summaryVisible.toggle()
                }
                .keyboardShortcut("i", modifiers: [.command, .shift])
                .disabled(model.selectedRecording?.activeTranscriptId == nil)
            }
            RecordingCommands(model: model)
        }
        Settings {
            SettingsView()
                .environment(model)
        }
    }
}

/// 錄音操作選單：即時錄音的開始/停止與目前錄音的播放控制，
/// 讓核心動作從選單列與快捷鍵可達。播放狀態是 per-recording 的，
/// 由 RecordingDetailView 以 focusedSceneValue 提供（見 SharedUX.swift）。
private struct RecordingCommands: Commands {
    let model: AppModel
    @FocusedValue(\.playback) private var playback

    var body: some Commands {
        CommandMenu("錄音操作") {
            Button(model.liveIsEngaged ? "停止並存檔" : "開始錄音") {
                Task { await toggleLive() }
            }
            .keyboardShortcut("r", modifiers: [.command, .shift])
            .disabled(
                !model.startupReady
                    || model.liveState == .preparingModels
                    || model.liveState == .finalizing)

            Divider()

            Button(playback?.isPlaying == true ? "暫停" : "播放") {
                playback?.togglePlayback()
            }
            .keyboardShortcut("p", modifiers: [.command, .shift])
            .disabled(playback == nil)
        }
    }

    @MainActor
    private func toggleLive() async {
        if model.liveIsEngaged {
            await model.stopLive()
            return
        }
        // 與 LiveView 錄音鈕同一套前置：先切到即時錄音頁（權限橫幅在那裡），
        // 先問完麥克風授權；被拒絕就不開錄，否則會錄出一段靜音。
        model.sidebarSelection = .live
        if Permissions.microphone == .notDetermined {
            _ = await Permissions.requestMicrophone()
        }
        guard Permissions.microphone != .denied else { return }
        await model.startLive()
    }
}

/// 攔下會摧毀進行中即時錄音的結束（Cmd-Q／登出）。即時 session 的音訊與
/// 逐字稿在 stop()→save() 之前只存在記憶體；app 內的「放棄」有破壞性確認，
/// 結束 app 不能例外。
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// 由 MilkTranscribeApp.init 注入（adaptor 的 delegate 早於任何 Scene 存在）。
    var model: AppModel?

    func applicationShouldTerminate(
        _ sender: NSApplication
    ) -> NSApplication.TerminateReply {
        guard let model, model.liveIsEngaged else { return .terminateNow }
        let alert = NSAlert()
        alert.messageText = String(localized: "錄音還在進行中，要先停止並存檔嗎？")
        alert.informativeText = String(localized: "尚未存檔的音訊與即時逐字稿會永久刪除。")
        // 第一顆是預設鈕（Return）＝取消：反射性的 Cmd-Q＋Return 不會毀掉錄音。
        alert.addButton(withTitle: String(localized: "取消"))
        alert.addButton(withTitle: String(localized: "停止並存檔"))
        let discard = alert.addButton(withTitle: String(localized: "放棄並結束"))
        discard.hasDestructiveAction = true
        switch alert.runModal() {
        case .alertSecondButtonReturn:
            Task { @MainActor in
                // 先清掉 session 期間殘留的暫時性錯誤，存檔後的 liveError
                // 才代表這次 stop 的結果。
                model.liveError = nil
                await model.stopLive()
                // 存檔失敗絕不能照樣結束——那等於替使用者選了放棄。
                let saved = !model.liveIsEngaged && model.liveError == nil
                NSApp.reply(toApplicationShouldTerminate: saved)
            }
            return .terminateLater
        case .alertThirdButtonReturn:
            Task { @MainActor in
                // 與 LiveView「放棄錄音」同一條路：清完暫存才結束。
                await model.cancelLive()
                NSApp.reply(toApplicationShouldTerminate: true)
            }
            return .terminateLater
        default:
            return .terminateCancel
        }
    }
}
