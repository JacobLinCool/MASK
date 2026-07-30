import AppKit
import MilkTranscribeCore
import MilkTranscribeData
import SwiftUI

/// 任務中心：所有 job（含外部 agent 透過 API 提交的）的狀態總覽。
struct JobsView: View {
    @Environment(AppModel.self) private var model
    @State private var jobs: [JobRecord] = []
    /// 「詳情／收合」攤開哪一筆截斷的錯誤訊息（存 job id）
    @State private var expandedError: String?
    /// 事件驅動的重讀 debounce：非 nil 表示已排定一次重讀
    @State private var pendingReload: Task<Void, Never>?
    /// 重跑會清掉既有逐字稿時，先確認
    @State private var confirmingRetry: JobRecord?
    @State private var confirmingClearFinished = false
    @State private var searchText = ""
    @State private var filter: JobFilter = .all

    private enum JobFilter: String, CaseIterable, Identifiable {
        case all
        case active
        case failed

        var id: Self { self }
        var label: String {
            switch self {
            case .all: String(localized: "全部任務")
            case .active: String(localized: "進行中")
            case .failed: String(localized: "失敗")
            }
        }
    }

    private var filteredJobs: [JobRecord] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        return jobs.filter { job in
            let matchesFilter =
                switch filter {
                case .all: true
                case .active: !job.state.isTerminal
                case .failed: job.state == .failed
                }
            guard matchesFilter else { return false }
            guard !query.isEmpty else { return true }
            let recordingTitle = recording(for: job)?.title ?? ""
            return job.kind.label.localizedCaseInsensitiveContains(query)
                || recordingTitle.localizedCaseInsensitiveContains(query)
                || (job.error?.localizedCaseInsensitiveContains(query) ?? false)
        }
    }

    private var finishedCount: Int {
        jobs.count { $0.state.isTerminal }
    }

    var body: some View {
        Group {
            if jobs.isEmpty {
                ContentUnavailableView(
                    "尚無任務",
                    systemImage: "list.bullet.rectangle",
                    description: Text("轉錄音訊檔或重跑辨識後，任務進度會顯示在這裡"))
            } else if filteredJobs.isEmpty {
                ContentUnavailableView(
                    "找不到符合的任務",
                    systemImage: "line.3.horizontal.decrease.circle",
                    description: Text("調整篩選或搜尋內容後再試一次"))
            } else {
                List(filteredJobs) { job in
                    HStack(spacing: 10) {
                        stateIcon(job.state)
                            .frame(width: 20)
                            .accessibilityLabel(stateLabel(job.state))
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(job.kind.label)
                                    .font(.callout)
                                if let recording = recording(for: job) {
                                    Text(recording.title)
                                        .font(.callout)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                            }
                            HStack(alignment: .firstTextBaseline, spacing: 6) {
                                Text(job.createdAt, style: .relative)
                                if let error = job.error {
                                    Text(error)
                                        .foregroundStyle(.red)
                                        .lineLimit(expandedError == job.id ? nil : 2)
                                        .textSelection(.enabled)
                                    if error.count > 80 {
                                        Button(expandedError == job.id ? "收合" : "詳情") {
                                            expandedError = expandedError == job.id ? nil : job.id
                                        }
                                        .buttonStyle(.link)
                                        .font(.caption)
                                    }
                                }
                            }
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if !job.state.isTerminal {
                            Text(stateLabel(job.state))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            // 外部 API 提交的任務不在 activeJobs，退回 DB 裡
                            // 節流寫入的粗進度。
                            ProgressView(value: model.activeJobs[job.id]?.fraction ?? job.progress)
                                .frame(width: 100)
                            // 執行中的任務也吃停止。停止不具破壞性（不回復任何已提交
                            // 的寫入、不碰人工編修），所以不需要二次確認。
                            if model.cancelingJobs.contains(job.id) {
                                Text("停止中…")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            } else {
                                Button("停止") {
                                    Task {
                                        await model.cancelJob(id: job.id)
                                        await reload()
                                    }
                                }
                                .controlSize(.small)
                            }
                        } else {
                            if job.state == .failed, retry(for: job) != nil {
                                Button(isDestructive(job) ? "重試…" : "重試") {
                                    requestRetry(job)
                                }
                                .controlSize(.small)
                            }
                            Text(stateLabel(job.state))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        if recording(for: job) != nil || job.error != nil {
                            Menu {
                                if let recording = recording(for: job) {
                                    Button("顯示錄音") {
                                        model.sidebarSelection = .recording(recording.id)
                                    }
                                }
                                if let error = job.error {
                                    Button("複製錯誤訊息") {
                                        copyError(error)
                                    }
                                }
                            } label: {
                                Image(systemName: "ellipsis.circle")
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()
                            .frame(minWidth: 20, minHeight: 20)
                            .help("任務動作")
                            .accessibilityLabel("任務動作")
                        }
                    }
                    .padding(.vertical, 2)
                    .contextMenu {
                        if let recording = recording(for: job) {
                            Button("顯示錄音") {
                                model.sidebarSelection = .recording(recording.id)
                            }
                        }
                        if job.state == .failed, retry(for: job) != nil {
                            Button(isDestructive(job) ? "重試…" : "重試") {
                                requestRetry(job)
                            }
                        }
                        if let error = job.error {
                            Button("複製錯誤訊息") {
                                copyError(error)
                            }
                        }
                    }
                }
            }
        }
        .navigationTitle("任務")
        .searchable(text: $searchText, prompt: "搜尋任務")
        .toolbar {
            ToolbarItem {
                Picker("篩選任務", selection: $filter) {
                    ForEach(JobFilter.allCases) { option in
                        Text(option.label).tag(option)
                    }
                }
                .fixedSize()
            }
            ToolbarItem(placement: .primaryAction) {
                Button {
                    confirmingClearFinished = true
                } label: {
                    Label("清除已完成", systemImage: "trash")
                }
                // macOS 慣例：沒東西可清時 disable 而非隱藏，工具列才不會跳動。
                .disabled(finishedCount == 0)
                .help("清除所有已完成、失敗與取消的任務")
            }
        }
        .confirmationDialog(
            "再跑一次這個破壞性任務？",
            isPresented: Binding(
                get: { confirmingRetry != nil },
                set: { if !$0 { confirmingRetry = nil } }),
            titleVisibility: .visible,
            presenting: confirmingRetry
        ) { job in
            Button(destructiveRetryLabel(job), role: .destructive) { retryJob(job) }
            Button("取消", role: .cancel) {}
        } message: { job in
            Text(destructiveRetryMessage(job))
        }
        .confirmationDialog(
            "清除 \(finishedCount) 筆任務紀錄？",
            isPresented: $confirmingClearFinished,
            titleVisibility: .visible
        ) {
            Button("清除任務紀錄", role: .destructive) {
                Task { await clearFinishedJobs() }
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text("會永久清除已完成、失敗與取消的任務歷程；錄音、逐字稿與摘要不受影響。")
        }
        .task { await observeJobEvents() }
        .onChange(of: model.activeJobs.count) {
            Task { await reload() }
        }
        .onChange(of: model.cancelingJobs.count) {
            Task { await reload() }
        }
    }

    /// 重試按鈕的字：三種破壞性重跑毀掉的東西不同，不能共用一句話。
    private func destructiveRetryLabel(_ job: JobRecord) -> String {
        switch retry(for: job) {
        case .identify: return String(localized: "重跑並捨棄人工語者結果")
        case .postprocess: return String(localized: "重跑並捨棄人工編修")
        case .retranscribe, .none: return String(localized: "重新轉錄")
        }
    }

    private func destructiveRetryMessage(_ job: JobRecord) -> String {
        switch retry(for: job) {
        case .identify:
            return String(
                localized:
                    "這個任務原本就設定成捨棄人工語者結果。人工指定的語者、人工新增與改名的語者、語者與人物的指派都會被清除，而且無法還原。逐字稿文字、人物與聲紋不受影響。")
        case .postprocess:
            return String(
                localized:
                    "這個任務原本就設定成捨棄人工編修的文字，自動結果會取代它們。被捨棄的版本仍完整保留在「逐字稿處理歷程」，隨時可以切回。")
        case .retranscribe, .none:
            return String(
                localized:
                    "現有逐字稿（含你人工編修過的文字與整份版本歷程）與語者指派都會重置，無法還原。人物與聲紋保留。")
        }
    }

    /// 先訂閱再做初始載入（避免訂閱前的空窗漏掉事件），之後跟著事件重讀。
    /// 外部 agent 透過 HTTP API 提交的任務不在 `model.activeJobs`，只有事件
    /// 能讓它們在面板開著時前進。`.progress` 頻率太高刻意不觸發重讀；
    /// API 任務的進度靠 stateChanged 帶動的重讀吃到 DB 裡節流寫入的值。
    private func observeJobEvents() async {
        let stream = await model.services.events.subscribe()
        await reload()
        for await event in stream {
            switch event {
            case .stateChanged, .completed, .failed, .resync:
                scheduleReload()
            default:
                continue
            }
        }
    }

    /// 短暫 debounce：狀態事件常成串出現（如 done→completed），合併成一次重讀。
    private func scheduleReload() {
        guard pendingReload == nil else { return }
        pendingReload = Task {
            try? await Task.sleep(for: .milliseconds(300))
            pendingReload = nil
            await reload()
        }
    }

    private func reload() async {
        do {
            jobs = try await model.services.listJobs()
        } catch {
            model.errorMessage = String(
                localized: "讀取任務失敗：\(error.localizedDescription)")
        }
    }

    private func clearFinishedJobs() async {
        do {
            _ = try await model.services.deleteFinishedJobs()
            await reload()
        } catch {
            model.errorMessage = String(
                localized: "清除任務紀錄失敗：\(error.localizedDescription)")
        }
    }

    private func recording(for job: JobRecord) -> RecordingRecord? {
        guard let recordingId = job.recordingId else { return nil }
        return model.recordings.first { $0.id == recordingId }
    }

    private func copyError(_ error: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(error, forType: .string)
    }

    /// 匯出與摘要沒有重跑路徑（前者不留狀態、後者由摘要抽屜自己重試）。
    private func retry(for job: JobRecord) -> AppModel.RetryAction? {
        guard job.recordingId != nil else { return nil }
        return model.retryAction(for: job)
    }

    /// 重跑會不會毀掉既有逐字稿（含人工編修）——是的話要先確認。
    private func isDestructive(_ job: JobRecord) -> Bool {
        let hasTranscript = recording(for: job)?.activeTranscriptId != nil
        return retry(for: job)?.isDestructive(hasTranscript: hasTranscript) ?? false
    }

    private func requestRetry(_ job: JobRecord) {
        if isDestructive(job) {
            confirmingRetry = job
        } else {
            retryJob(job)
        }
    }

    private func retryJob(_ job: JobRecord) {
        guard let recordingId = job.recordingId, let action = retry(for: job) else { return }
        Task {
            await model.retryFailedJob(
                AppModel.FailedJob(
                    id: job.id, kind: job.kind, recordingId: recordingId,
                    message: job.error ?? "", retry: action))
            await reload()
        }
    }

    private func stateLabel(_ state: JobRecord.State) -> String {
        state.displayLabel
    }

    @ViewBuilder
    private func stateIcon(_ state: JobRecord.State) -> some View {
        switch state {
        case .done:
            Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        case .failed:
            Image(systemName: "xmark.circle.fill").foregroundStyle(.red)
        case .canceled:
            Image(systemName: "minus.circle").foregroundStyle(.secondary)
        case .queued:
            Image(systemName: "clock").foregroundStyle(.secondary)
        default:
            ProgressView().controlSize(.small)
        }
    }
}
