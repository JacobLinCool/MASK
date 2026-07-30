import MilkTranscribeData
import SwiftUI
import UniformTypeIdentifiers

struct RootView: View {
    @Environment(AppModel.self) private var model
    @State private var showingImporter = false
    @State private var pendingDelete: RecordingRecord?
    @State private var columnVisibility: NavigationSplitViewVisibility = .all
    @State private var windowWidth: CGFloat = 0
    @State private var recordingSearch = ""
    /// 因開摘要抽屜而自動收側欄時記下來，關抽屜自動還原
    @State private var sidebarAutoCollapsed = false

    /// 側欄＋detail＋抽屜同時舒適共存所需的最小視窗寬
    private let comfortableWidthWithInspector: CGFloat = 1280

    private var filteredRecordings: [RecordingRecord] {
        let query = recordingSearch.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return model.recordings }
        return model.recordings.filter {
            $0.title.localizedCaseInsensitiveContains(query)
        }
    }

    var body: some View {
        @Bindable var model = model
        NavigationSplitView(columnVisibility: $columnVisibility) {
            List(selection: $model.sidebarSelection) {
                Section {
                    NavigationLink(value: AppModel.SidebarSelection.live) {
                        // 錄音在離開 Live 頁後仍繼續；側欄是唯一全域可見的位置，
                        // 必須反映「麥克風還開著」的狀態。
                        if model.liveIsEngaged {
                            Label("即時錄音", systemImage: "record.circle.fill")
                                .foregroundStyle(.red)
                                .accessibilityValue("錄音中")
                        } else {
                            Label("即時錄音", systemImage: "mic")
                        }
                    }
                    NavigationLink(value: AppModel.SidebarSelection.people) {
                        Label("人物", systemImage: "person.2")
                    }
                    NavigationLink(value: AppModel.SidebarSelection.collections) {
                        Label("場景", systemImage: "square.stack.3d.up")
                    }
                    NavigationLink(value: AppModel.SidebarSelection.stats) {
                        Label("統計", systemImage: "chart.bar")
                    }
                    NavigationLink(value: AppModel.SidebarSelection.jobs) {
                        Label("任務", systemImage: "list.bullet.rectangle")
                    }
                }
                Section("錄音庫") {
                    ForEach(filteredRecordings) { recording in
                        RecordingRow(recording: recording)
                            .tag(AppModel.SidebarSelection.recording(recording.id))
                            .contextMenu {
                                Button("刪除錄音…", role: .destructive) {
                                    pendingDelete = recording
                                }
                                // 與錄音頁的刪除鈕同一條件：正在跑任務的錄音不能刪，
                                // 否則背景 pipeline 會對著已消失的資料寫入而失敗。
                                .disabled(model.hasActiveJob(recordingId: recording.id))
                            }
                    }
                    if filteredRecordings.isEmpty, !recordingSearch.isEmpty {
                        Text("找不到符合的錄音")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 220, ideal: 260)
            .searchable(
                text: $recordingSearch,
                placement: .sidebar,
                prompt: "搜尋錄音")
        } detail: {
            switch model.sidebarSelection {
            case .live:
                LiveView()
            case .people:
                PeopleView()
            case .collections:
                CollectionsView()
            case .stats:
                StatsView()
            case .jobs:
                JobsView()
            case .recording:
                if let recording = model.selectedRecording {
                    RecordingDetailView(recording: recording)
                        .id(recording.id)
                } else {
                    ContentUnavailableView("找不到錄音", systemImage: "waveform")
                }
            case nil:
                if model.startupReady {
                    ContentUnavailableView(
                        "選擇或匯入錄音",
                        systemImage: "waveform",
                        description: Text("點右上角「轉錄音訊檔」開始")
                    )
                } else {
                    ProgressView("正在準備 MILK Transcribe…")
                        .controlSize(.large)
                        .accessibilityLabel("正在準備 MILK Transcribe")
                }
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    model.requestAudioImport()
                } label: {
                    Label("轉錄音訊檔", systemImage: "plus")
                }
                .labelStyle(.titleAndIcon)
                .disabled(!model.startupReady)
                .help(
                    model.startupReady
                        ? String(localized: "轉錄音訊檔")
                        : String(localized: "MILK Transcribe 正在完成啟動設定，請稍候"))
            }
        }
        .onGeometryChange(for: CGFloat.self) { proxy in
            proxy.size.width
        } action: { width in
            windowWidth = width
        }
        .onChange(of: model.summaryVisible) { _, visible in
            // 視窗不夠寬時兩個側欄會互擠：開抽屜先收側欄，關抽屜還原
            if visible, windowWidth < comfortableWidthWithInspector,
                columnVisibility != .detailOnly
            {
                columnVisibility = .detailOnly
                sidebarAutoCollapsed = true
            } else if !visible, sidebarAutoCollapsed {
                columnVisibility = .all
                sidebarAutoCollapsed = false
            }
        }
        .onChange(of: model.sidebarSelection) { _, selection in
            if case .recording? = selection { return }
            model.summaryVisible = false
        }
        .onChange(of: model.audioImportRequest) {
            showingImporter = true
        }
        .confirmationDialog(
            "刪除「\(pendingDelete?.title ?? "")」？",
            isPresented: Binding(
                get: { pendingDelete != nil },
                set: { if !$0 { pendingDelete = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button("刪除錄音", role: .destructive) {
                if let recording = pendingDelete {
                    Task { await model.deleteRecording(recording) }
                }
                pendingDelete = nil
            }
            Button("取消", role: .cancel) { pendingDelete = nil }
        } message: {
            Text(pendingDelete.map { deleteRecordingMessage(for: $0) } ?? "")
        }
        .fileImporter(
            isPresented: $showingImporter,
            allowedContentTypes: [.audio, .mpeg4Audio, .wav, .mp3, .aiff],
            allowsMultipleSelection: true
        ) { result in
            switch result {
            case .success(let urls):
                Task {
                    // transcribe 每次都會把選取跳到新建的錄音；多檔匯入只停在
                    // 第一個檔案，其餘照樣排入佇列、由側欄各列自行顯示進度。
                    var selectionAfterFirst: AppModel.SidebarSelection?
                    for url in urls {
                        await model.transcribe(fileURL: url)
                        if selectionAfterFirst == nil {
                            selectionAfterFirst = model.sidebarSelection
                        }
                    }
                    if urls.count > 1, let selectionAfterFirst {
                        model.sidebarSelection = selectionAfterFirst
                    }
                }
            case .failure(let error):
                model.errorMessage = String(
                    localized: "無法選取音訊檔：\(error.localizedDescription)")
            }
        }
        .alert(
            "發生問題",
            isPresented: Binding(
                get: { model.errorMessage != nil },
                set: { if !$0 { model.errorMessage = nil } }),
            actions: {
                Button("好") { model.errorMessage = nil }
            },
            message: { Text(model.errorMessage ?? "") }
        )
        .sheet(isPresented: $model.showOnboarding) {
            OnboardingView()
        }
    }
}

private struct RecordingRow: View {
    @Environment(AppModel.self) private var model
    let recording: RecordingRecord

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(recording.title)
                .lineLimit(1)
            HStack(spacing: 6) {
                if let jobId = model.jobForRecording[recording.id],
                    let job = model.activeJobs[jobId]
                {
                    ProgressView(value: job.fraction)
                        .controlSize(.mini)
                        .frame(width: 80)
                    Text(stateText(job))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                } else {
                    Text(durationText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    // 失敗任務會離開 activeJobs，沒有這行的話失敗的匯入
                    // 在側欄看起來與成功完全相同。重試入口留在錄音頁的
                    // 橫幅（那裡才有破壞性確認），這裡只做提示。
                    if let failure = model.failedJobs[recording.id] {
                        Label("\(failure.kind.label)失敗", systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }
            }
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(recording.title)
        .accessibilityValue(accessibilityValue)
    }

    private var durationText: String {
        let minutes = Int(recording.durationSeconds) / 60
        let seconds = Int(recording.durationSeconds) % 60
        return String(format: "%d:%02d", minutes, seconds)
    }

    private func stateText(_ job: AppModel.JobProgress) -> String {
        // 轉錄以外的狀態走 displayLabel（exhaustive），不再落到 rawValue。
        if case .transcribing = job.state {
            return String(format: String(localized: "轉錄 %.0f%%"), job.fraction * 100)
        }
        return job.state.displayLabel
    }

    private var accessibilityValue: String {
        if let jobId = model.jobForRecording[recording.id],
            let job = model.activeJobs[jobId]
        {
            return stateText(job)
        }
        if let failure = model.failedJobs[recording.id] {
            return String(
                format: String(localized: "%@失敗，長度 %@"),
                failure.kind.label, durationText)
        }
        return String(
            format: String(localized: "長度 %@"),
            durationText)
    }
}
