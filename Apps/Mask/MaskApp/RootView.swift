import MaskData
import SwiftUI
import UniformTypeIdentifiers

struct RootView: View {
    @Environment(AppModel.self) private var model
    @State private var showingImporter = false
    @State private var pendingDelete: RecordingRecord?
    @State private var columnVisibility: NavigationSplitViewVisibility = .all
    @State private var windowWidth: CGFloat = 0
    /// 因開摘要抽屜而自動收側欄時記下來，關抽屜自動還原
    @State private var sidebarAutoCollapsed = false

    /// 側欄＋detail＋抽屜同時舒適共存所需的最小視窗寬
    private let comfortableWidthWithInspector: CGFloat = 1150

    var body: some View {
        @Bindable var model = model
        NavigationSplitView(columnVisibility: $columnVisibility) {
            List(selection: $model.sidebarSelection) {
                Section {
                    NavigationLink(value: AppModel.SidebarSelection.live) {
                        Label("即時錄音", systemImage: "mic")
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
                    ForEach(model.recordings) { recording in
                        RecordingRow(recording: recording)
                            .tag(AppModel.SidebarSelection.recording(recording.id))
                            .contextMenu {
                                Button("刪除錄音…", role: .destructive) {
                                    pendingDelete = recording
                                }
                            }
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 220, ideal: 260)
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
                ContentUnavailableView(
                    "選擇或匯入錄音",
                    systemImage: "waveform",
                    description: Text("點右上角「轉錄音訊檔」開始")
                )
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    showingImporter = true
                } label: {
                    Label("轉錄音訊檔", systemImage: "plus")
                }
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
            Text("音訊副本、逐字稿與摘要會一併刪除；已建立的人物與聲紋保留。原始音訊檔不受影響。")
        }
        .fileImporter(
            isPresented: $showingImporter,
            allowedContentTypes: [.audio, .mpeg4Audio, .wav, .mp3, .aiff],
            allowsMultipleSelection: false
        ) { result in
            if case .success(let urls) = result, let url = urls.first {
                Task { await model.transcribe(fileURL: url) }
            }
        }
        .alert(
            "發生問題",
            isPresented: .constant(model.initError != nil),
            actions: {
                Button("好") { model.initError = nil }
            },
            message: { Text(model.initError ?? "") }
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
                }
            }
        }
        .padding(.vertical, 2)
    }

    private var durationText: String {
        let minutes = Int(recording.durationSeconds) / 60
        let seconds = Int(recording.durationSeconds) % 60
        return String(format: "%d:%02d", minutes, seconds)
    }

    private func stateText(_ job: AppModel.JobProgress) -> String {
        switch job.state {
        case .queued: return String(localized: "排隊中")
        case .decoding: return String(localized: "解碼中")
        case .transcribing:
            return String(format: String(localized: "轉錄 %.0f%%"), job.fraction * 100)
        case .failed: return String(localized: "失敗")
        default: return job.state.rawValue
        }
    }
}
