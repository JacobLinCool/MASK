import AppKit
import MilkTranscribeCore
import MilkTranscribeData
import SwiftUI

struct RecordingDetailView: View {
    @Environment(AppModel.self) private var model
    let recording: RecordingRecord

    @State private var segments: [SegmentRecord] = []
    @State private var clusters: [SpeakerClusterRecord] = []
    @State private var collections: [CollectionRecord] = []
    @State private var playback = PlaybackModel()
    @State private var peaks: PeaksData?
    @State private var editingSegment: SegmentRecord?
    @State private var namingCluster: SpeakerClusterRecord?
    @State private var newPersonName = ""
    /// 人工新增語者：非 nil 時跳出命名對話框，建立後把這句搬進新語者
    @State private var newSpeakerForSegment: SegmentRecord?
    @State private var newSpeakerName = ""
    /// 人工替語者改名
    @State private var renamingCluster: SpeakerClusterRecord?
    @State private var renameLabel = ""
    @State private var confirmingDelete = false
    @State private var confirmingRetranscribe = false
    @State private var confirmingClearPostprocess = false
    /// 「重新處理並捨棄人工編修」的確認（文字層，可從處理歷程救回）
    @State private var confirmingPostprocessOverwrite = false
    /// 「重跑語者辨識並捨棄人工結果」的確認（語者層，**不可還原**）
    @State private var confirmingIdentifyOverwrite = false
    @State private var showingArtifactHistory = false
    @State private var artifacts: [TextArtifactRecord] = []
    @State private var activeArtifactId: String?
    /// 人工修改片段時間
    @State private var editingTiming: SegmentRecord?
    /// 這段錄音的人工痕跡——破壞性選單的 disabled 狀態與確認框的數字都靠它。
    @State private var footprint: PipelineWriteRepository.ManualFootprint?
    /// 逐字稿指紋。**不可以做成 computed property**：它會逐 byte 掃過每段
    /// displayText，而播放中 body 每 33ms 就重算一次。
    @State private var fingerprint: String?
    /// 使用者手動切換的泳道模式；nil＝依標注進度自動選。
    @State private var laneModeOverride: SpeakerLaneMode?
    /// 首次載入完成前不顯示「尚無轉錄內容」，避免每次打開都閃一下假空狀態。
    @State private var hasLoaded = false

    // body 拆成好幾層是為了讓型別檢查器跑得完——整條 modifier chain 疊在一起會
    // 直接超時（"unable to type-check this expression in reasonable time"）。
    var body: some View {
        @Bindable var model = model
        let root =
            mainStack
            .navigationTitle(recording.title)
            .navigationSubtitle(subtitle)
            .toolbar { toolbarContent }
            .inspector(isPresented: $model.summaryVisible) {
                SummaryDrawer(recording: recording, currentFingerprint: fingerprint)
                    .inspectorColumnWidth(min: 260, ideal: 320, max: 420)
            }
        speakerAlerts(destructiveDialogs(sheets(root)))
            // 選單列的播放指令經由 focusedSceneValue 拿到目前錄音的播放器
            .focusedSceneValue(\.playback, playback)
            .task(id: taskKey) { await loadEverything() }
            .onChange(of: segments) { fingerprint = computeFingerprint() }
            .onChange(of: recording.id) { laneModeOverride = nil }
            .onDisappear { playback.stop() }
    }

    @ViewBuilder
    private var mainStack: some View {
        VStack(spacing: 0) {
            if let failure = model.currentFailure {
                FailureBanner(failure: failure)
            }
            Group {
                if let job = model.currentJob, isTranscriptionJob(job.kind) {
                    // 轉錄類任務會整份重建 segments，全版面進度蓋掉舊內容是對的
                    TranscribingView(
                        job: job,
                        jobId: model.jobForRecording[recording.id])
                } else {
                    // 其他任務（辨識／後處理／匯出／摘要）不動逐字稿：
                    // 內容照常可讀可播，進度只佔一條細列。
                    if let job = model.currentJob {
                        JobProgressHeader(
                            job: job,
                            jobId: model.jobForRecording[recording.id])
                    }
                    if segments.isEmpty {
                        if hasLoaded {
                            ContentUnavailableView {
                                Label("尚無轉錄內容", systemImage: "text.bubble")
                            } description: {
                                Text("此錄音還沒有完成的轉錄，可以重新執行轉錄來產生逐字稿")
                            } actions: {
                                Button("重新轉錄") { startRetranscribe() }
                                    .disabled(model.currentJob != nil)
                            }
                        } else {
                            // 首次載入完成前不顯示「尚無」——那是一閃而過的假空狀態
                            Color.clear
                        }
                    } else {
                        content
                    }
                }
            }
        }
        // 空白鍵播放掛在內容區的 key press 而不是 bare key equivalent——
        // 後者會在 performKeyEquivalent 搶走同視窗搜尋欄的空白鍵輸入。
        .focusable()
        .focusEffectDisabled()
        .onKeyPress(.space) {
            guard playback.duration > 0 else { return .ignored }
            playback.togglePlayback()
            return .handled
        }
    }

    /// 轉錄類任務會重建整份 segments；其他任務不動逐字稿，內容應照常顯示。
    private func isTranscriptionJob(_ kind: JobRecord.Kind) -> Bool {
        kind == .transcribeFile || kind == .retranscribe
    }

    /// 重新轉錄入口：還沒有逐字稿時沒有東西可毀，直接跑（與 FailureBanner 的
    /// `isDestructive(hasTranscript:)` 同一判準）；已有逐字稿才需要破壞性確認。
    private func startRetranscribe() {
        if recording.activeTranscriptId == nil {
            Task { await model.retranscribe(recording) }
        } else {
            confirmingRetranscribe = true
        }
    }

    private func loadEverything() async {
        segments = await model.segments(for: recording)
        hasLoaded = true
        await reloadArtifacts()
        clusters = await model.speakers(for: recording.id)
        do {
            collections = try await model.services.listCollections()
        } catch {
            model.errorMessage = String(
                localized: "讀取場景失敗：\(error.localizedDescription)")
        }
        await reloadFootprint()
        // 轉錄類任務進行中音訊檔可能還沒就緒；其他任務不動音訊，照常可播。
        let transcribing = model.currentJob.map { isTranscriptionJob($0.kind) } ?? false
        if playback.duration == 0, !transcribing {
            loadAudio()
        }
    }

    private func sheets(_ content: some View) -> some View {
        content
            .sheet(isPresented: $showingArtifactHistory) {
                TextArtifactHistorySheet(
                    artifacts: artifacts,
                    activeArtifactId: activeArtifactId,
                    canRun: model.currentJob == nil,
                    onSelect: { artifact in
                        Task {
                            await model.selectTextArtifact(artifact, for: recording)
                            await reloadTranscriptAndArtifacts()
                        }
                    },
                    // 處理歷程是**還原** UI，這條路徑永遠是 .preserve；
                    // 破壞性動作不放在這裡。
                    onRerun: { artifact in
                        Task {
                            await model.runPostprocess(
                                recording: recording,
                                chain: model.automaticPostProcessConfiguration.chain,
                                sourceArtifactId: artifact.id,
                                manualOverride: .preserve)
                            showingArtifactHistory = false
                        }
                    })
            }
            .sheet(item: $editingSegment) { segment in
                EditSegmentSheet(segment: segment) { newText in
                    // nil＝儲存失敗：sheet 留著，使用者打的字才不會消失
                    guard let updated = await model.saveSegmentEdit(
                        segment: segment, text: newText)
                    else { return false }
                    segments = updated
                    await reloadArtifacts()
                    await reloadFootprint()
                    return true
                }
            }
            .sheet(item: $editingTiming) { segment in
                EditSegmentTimingSheet(
                    segment: segment,
                    durationSeconds: recording.durationSeconds
                ) { start, end in
                    guard await model.saveSegmentTiming(
                        segment: segment, startTime: start, endTime: end,
                        recording: recording)
                    else { return false }
                    await reload()
                    return true
                }
            }
    }

    private func destructiveDialogs(_ content: some View) -> some View {
        content
            .confirmationDialog(
                "刪除「\(recording.title)」？",
                isPresented: $confirmingDelete,
                titleVisibility: .visible
            ) {
                Button("刪除錄音", role: .destructive) {
                    Task { await model.deleteRecording(recording) }
                }
                Button("取消", role: .cancel) {}
            } message: {
                Text(deleteRecordingMessage(for: recording))
            }
            .confirmationDialog(
                "重新轉錄「\(recording.title)」？",
                isPresented: $confirmingRetranscribe,
                titleVisibility: .visible
            ) {
                Button("重新轉錄", role: .destructive) {
                    Task { await model.retranscribe(recording) }
                }
                Button("取消", role: .cancel) {}
            } message: {
                Text("整條 pipeline 會從頭重跑：現有逐字稿、你人工編修過的文字、整份「逐字稿處理歷程」以及語者分群與指派都會被刪除，無法還原。人物與聲紋保留，新結果會自動再比對。")
            }
            .confirmationDialog(
                "回到原始轉錄？",
                isPresented: $confirmingClearPostprocess,
                titleVisibility: .visible
            ) {
                // 兩個動作鈕，讓使用者自己決定人工編修的去留。
                // 「保留」是安全值；「一起清除」才是破壞性動作。
                Button("保留人工編修") {
                    Task {
                        await model.runPostprocess(
                            recording: recording, chain: [], manualOverride: .preserve)
                    }
                }
                Button("連人工編修一起清除", role: .destructive) {
                    Task {
                        await model.runPostprocess(
                            recording: recording, chain: [], manualOverride: .overwrite)
                    }
                }
                Button("取消", role: .cancel) {}
            } message: {
                Text(clearPostprocessMessage)
            }
            .confirmationDialog(
                "重新處理並捨棄人工編修？",
                isPresented: $confirmingPostprocessOverwrite,
                titleVisibility: .visible
            ) {
                Button("捨棄人工編修並重新處理", role: .destructive) {
                    Task {
                        await model.runPostprocess(
                            recording: recording,
                            chain: model.automaticPostProcessConfiguration.chain,
                            manualOverride: .overwrite)
                    }
                }
                Button("取消", role: .cancel) {}
            } message: {
                Text(postprocessOverwriteMessage)
            }
            .confirmationDialog(
                "重跑語者辨識並捨棄人工結果？",
                isPresented: $confirmingIdentifyOverwrite,
                titleVisibility: .visible
            ) {
                Button("捨棄人工結果並重跑", role: .destructive) {
                    Task { await model.reidentify(recording, manualOverride: .overwrite) }
                }
                Button("取消", role: .cancel) {}
            } message: {
                Text(identifyOverwriteMessage)
            }
    }

    private func speakerAlerts(_ content: some View) -> some View {
        content
            .alert("新增人物並指派", isPresented: namingClusterBinding) {
                TextField("人物名稱", text: $newPersonName)
                Button("取消", role: .cancel) { namingCluster = nil }
                Button("建立") {
                    let name = newPersonName.trimmingCharacters(
                        in: .whitespacesAndNewlines)
                    if let cluster = namingCluster, !name.isEmpty {
                        Task {
                            await model.assignSpeaker(
                                clusterId: cluster.id, recordingId: recording.id,
                                personId: nil, newPersonName: name)
                            clusters = await model.speakers(
                                for: recording.id, refresh: true)
                            await reloadFootprint()
                        }
                    }
                    namingCluster = nil
                }
                .disabled(
                    newPersonName.trimmingCharacters(
                        in: .whitespacesAndNewlines).isEmpty)
            } message: {
                Text("此語者的聲紋會記錄到新人物，之後的錄音可自動辨識。")
            }
            .alert("新增語者", isPresented: newSpeakerBinding) {
                TextField("語者名稱（例如：訪客）", text: $newSpeakerName)
                Button("取消", role: .cancel) { newSpeakerForSegment = nil }
                Button("建立並指派") {
                    if let segment = newSpeakerForSegment,
                        !newSpeakerName.trimmingCharacters(
                            in: .whitespacesAndNewlines).isEmpty
                    {
                        let name = newSpeakerName.trimmingCharacters(
                            in: .whitespacesAndNewlines)
                        Task {
                            if let cluster = await model.addSpeaker(
                                recordingId: recording.id, label: name)
                            {
                                await model.setSegmentSpeaker(
                                    segmentId: segment.id, clusterId: cluster.id,
                                    recording: recording)
                            }
                            await reload()
                        }
                    }
                    newSpeakerForSegment = nil
                }
                .disabled(
                    newSpeakerName.trimmingCharacters(
                        in: .whitespacesAndNewlines).isEmpty)
            } message: {
                Text("模型漏掉某位語者時可手動新增，並把這句話指派給他。")
            }
            .alert("替語者改名", isPresented: renamingBinding) {
                TextField("名稱", text: $renameLabel)
                Button("取消", role: .cancel) { renamingCluster = nil }
                Button("還原自動標籤") {
                    if let cluster = renamingCluster {
                        Task {
                            await model.renameSpeaker(
                                clusterId: cluster.id, label: nil,
                                recordingId: recording.id)
                            await reload()
                        }
                    }
                    renamingCluster = nil
                }
                Button("儲存") {
                    if let cluster = renamingCluster {
                        let label = renameLabel.trimmingCharacters(
                            in: .whitespacesAndNewlines)
                        Task {
                            await model.renameSpeaker(
                                clusterId: cluster.id, label: label,
                                recordingId: recording.id)
                            await reload()
                        }
                    }
                    renamingCluster = nil
                }
                .disabled(
                    renameLabel.trimmingCharacters(
                        in: .whitespacesAndNewlines).isEmpty)
            } message: {
                Text("改名只影響顯示，重跑辨識不會覆寫（除非你明確選擇捨棄人工結果）。")
            }
    }

    private var newSpeakerBinding: Binding<Bool> {
        Binding(
            get: { newSpeakerForSegment != nil },
            set: { if !$0 { newSpeakerForSegment = nil } })
    }

    private var renamingBinding: Binding<Bool> {
        Binding(
            get: { renamingCluster != nil },
            set: { if !$0 { renamingCluster = nil } })
    }

    /// 人工編修後重讀逐字稿與語者。
    private func reload() async {
        segments = await model.segments(for: recording, refresh: true)
        clusters = await model.speakers(for: recording.id, refresh: true)
        await reloadArtifacts()
        await reloadFootprint()
    }

    private func reloadArtifacts() async {
        guard recording.activeTranscriptId != nil else {
            artifacts = []
            activeArtifactId = nil
            return
        }
        artifacts = await model.textArtifacts(for: recording)
        // UI 不直接碰 repository：走 MilkTranscribeServices facade，API 與 app 才會一致。
        activeArtifactId = await model.activeArtifactId(for: recording)
    }

    private func reloadFootprint() async {
        footprint = await model.manualFootprint(for: recording)
    }

    private func reloadTranscriptAndArtifacts() async {
        segments = await model.segments(for: recording, refresh: true)
        await reloadArtifacts()
        await reloadFootprint()
    }

    /// 音訊與波形分開 try：波形只是輔助顯示，讀不到不該讓整段錄音不能播。
    private func loadAudio() {
        let urls: (audio: URL, peaks: URL)
        do {
            urls = try model.services.managedAudioURLs(recordingId: recording.id)
        } catch {
            model.errorMessage = String(
                localized: "無法讀取錄音音訊：\(error.localizedDescription)")
            return
        }
        do {
            try playback.load(url: urls.audio)
        } catch {
            model.errorMessage = String(
                localized: "無法讀取錄音音訊：\(error.localizedDescription)")
            return
        }
        do {
            peaks = try PeaksData(contentsOf: urls.peaks)
        } catch {
            peaks = nil
            model.errorMessage = String(
                localized: "無法讀取錄音波形；音訊仍可播放：\(error.localizedDescription)")
        }
    }

    private func computeFingerprint() -> String? {
        guard let transcriptId = recording.activeTranscriptId, !segments.isEmpty else {
            return nil
        }
        return Summarizer.fingerprint(transcriptId: transcriptId, segments: segments)
    }

    private var content: some View {
        VStack(spacing: 0) {
            VStack(spacing: 8) {
                TimelinePane(
                    recording: recording, segments: segments, clusters: clusters,
                    personColors: personColors, laneMode: effectiveLaneMode,
                    playback: playback, peaks: peaks)
                playbackBar
                if !clusters.isEmpty {
                    speakerPanel
                } else {
                    unidentifiedPrompt
                }
            }
            .padding([.horizontal, .top], 12)
            .padding(.bottom, 6)

            Divider()

            SegmentListView(
                segments: segments,
                speakerNames: segmentSpeakerNames,
                speakerColorKeys: segmentSpeakerColorKeys,
                clusters: clusters,
                // playback 整包傳下去：高亮哪一句必然跟著播放頭每 33ms 變，
                // 在這一層讀 currentTime 會把整個 body（含逐字稿指紋、工具列、
                // 時間軸）一起拖進每幀重建。
                playback: playback,
                onEdit: { editingSegment = $0 },
                onEditTiming: { editingTiming = $0 },
                onSetSpeaker: { segment, clusterId in
                    Task {
                        await model.setSegmentSpeaker(
                            segmentId: segment.id, clusterId: clusterId, recording: recording)
                        await reload()
                    }
                },
                onResolveSuggestion: { segment, accept in
                    Task {
                        await model.resolveSegmentSuggestion(
                            segmentId: segment.id, accept: accept, recording: recording)
                        await reload()
                    }
                },
                onAddSpeaker: { segment in
                    newSpeakerForSegment = segment
                    newSpeakerName = ""
                },
                // 非轉錄任務進行中內容照常顯示，但編修動作要鎖住（可讀可播即可）
                editingDisabled: model.currentJob != nil
            )
        }
    }

    /// 尚未辨識語者的引導：有逐字稿但沒 cluster（多為舊版轉錄），提示按辨識才能指派人物。
    private var unidentifiedPrompt: some View {
        HStack(spacing: 8) {
            Image(systemName: "person.crop.circle.badge.questionmark")
                .foregroundStyle(.secondary)
            Text("尚未辨識語者——先辨識才能把語者標成人物")
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Button {
                Task { await model.reidentify(recording) }
            } label: {
                Label("辨識語者", systemImage: "sparkles")
            }
            .controlSize(.small)
            .disabled(model.currentJob != nil)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .frame(maxWidth: .infinity)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
    }

    /// 語者面板：每 cluster 一張卡，點開指派人物。
    private var speakerPanel: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(clusters) { cluster in
                    Menu {
                        ForEach(model.persons) { person in
                            Button(person.name) {
                                Task {
                                    await model.assignSpeaker(
                                        clusterId: cluster.id, recordingId: recording.id,
                                        personId: person.id, newPersonName: nil)
                                    clusters = await model.speakers(
                                        for: recording.id, refresh: true)
                                    // 指派會把 assignmentMethod 寫成 manual，
                                    // 也就是 footprint 從此有人工痕跡。不重讀的話
                                    // 「重跑語者辨識並捨棄人工結果…」會一直是灰的
                                    // （它的啟用條件正是 hasSpeakerEdits），
                                    // 使用者得離開這段錄音再回來才會恢復。
                                    await reloadFootprint()
                                }
                            }
                        }
                        if !model.persons.isEmpty { Divider() }
                        Button("新增人物…") {
                            newPersonName = ""
                            namingCluster = cluster
                        }
                        Divider()
                        Button("替語者改名…") {
                            renameLabel = cluster.effectiveLabel
                            renamingCluster = cluster
                        }
                        if cluster.personId != nil {
                            Divider()
                            Button("解除指派", role: .destructive) {
                                Task {
                                    await model.unassignSpeaker(
                                        clusterId: cluster.id, recordingId: recording.id)
                                    clusters = await model.speakers(
                                        for: recording.id, refresh: true)
                                    // 解除指派同樣寫入 manual（刻意的：解除本身是人工決定，
                                    // 不該被下一次自動辨識再指派回去），footprint 也要跟著重讀。
                                    await reloadFootprint()
                                }
                            }
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(clusterColor(cluster))
                                .frame(width: 9, height: 9)
                            Text(clusterTitle(cluster))
                                .font(.callout)
                            Text(TranscriptExporter.clockTime(cluster.totalSeconds))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            assignmentBadge(cluster)
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(.quaternary.opacity(0.5), in: Capsule())
                    }
                    .buttonStyle(.plain)
                    // 任務進行中不得改指派：人工寫入會和辨識任務的清理互相踩踏
                    .disabled(model.currentJob != nil)
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel(clusterTitle(cluster))
                    .accessibilityValue(
                        "\(TranscriptExporter.clockTime(cluster.totalSeconds))，\(assignmentDescription(cluster))"
                    )
                }
            }
        }
    }

    private func clusterTitle(_ cluster: SpeakerClusterRecord) -> String {
        model.personName(cluster.personId) ?? cluster.effectiveLabel
    }

    private func clusterColor(_ cluster: SpeakerClusterRecord) -> Color {
        // 用繼承自 MOSS 的 displayLabel（S0x）配色，與逐字稿／時間軸同一套顏色
        SpeakerPalette.color(for: cluster.displayLabel)
    }

    private func assignmentDescription(_ cluster: SpeakerClusterRecord) -> String {
        switch cluster.assignmentMethod {
        case .manual:
            return String(localized: "人工確認")
        case .auto:
            return String(
                format: String(localized: "自動辨識（相似度 %.2f）"),
                cluster.assignmentConfidence ?? 0)
        case .suggested:
            return String(localized: "建議人選，尚待確認")
        case nil:
            return String(localized: "未知語者")
        }
    }

    @ViewBuilder
    private func assignmentBadge(_ cluster: SpeakerClusterRecord) -> some View {
        switch cluster.assignmentMethod {
        case .manual:
            Image(systemName: "checkmark.seal.fill")
                .font(.caption2)
                .foregroundStyle(.green)
                .help("人工確認")
        case .auto:
            Image(systemName: "checkmark.circle")
                .font(.caption2)
                .foregroundStyle(.blue)
                .help(
                    String(
                        format: String(localized: "自動辨識（相似度 %.2f）"),
                        cluster.assignmentConfidence ?? 0))
        case .suggested:
            Image(systemName: "questionmark.circle")
                .font(.caption2)
                .foregroundStyle(.orange)
                .help("建議人選，點擊確認")
        case nil:
            Image(systemName: "person.fill.questionmark")
                .font(.caption2)
                .foregroundStyle(.secondary)
                .help("未知語者，點擊指派")
        }
    }

    /// segment.clusterId → 顯示名稱（人物名優先）。
    private var segmentSpeakerNames: [String: String] {
        var map: [String: String] = [:]
        for cluster in clusters {
            map[cluster.id] = model.personName(cluster.personId) ?? cluster.effectiveLabel
        }
        return map
    }

    /// segment.clusterId → 配色 key（cluster 繼承自 MOSS 的 S0x）。
    /// 人工把某句搬到別的語者之後，顯示的名字會換，顏色也必須跟著換；
    /// 直接用 `segment.localSpeakerLabel` 配色會讓名字與顏色對不起來。
    private var segmentSpeakerColorKeys: [String: String] {
        var map: [String: String] = [:]
        for cluster in clusters {
            map[cluster.id] = cluster.displayLabel
        }
        return map
    }

    private var namingClusterBinding: Binding<Bool> {
        Binding(
            get: { namingCluster != nil },
            set: { if !$0 { namingCluster = nil } }
        )
    }

    private var playbackBar: some View {
        HStack(spacing: 12) {
            // 空白鍵播放改由內容區的 .onKeyPress 與選單列指令處理——
            // bare key equivalent 會搶走同視窗搜尋欄的空白鍵。
            Button {
                playback.togglePlayback()
            } label: {
                Image(systemName: playback.isPlaying ? "pause.fill" : "play.fill")
                    .frame(width: 18)
            }
            .accessibilityLabel(playback.isPlaying ? "暫停" : "播放")

            // 時間文字獨立成子視圖：整個 body 都跟著 currentTime 每 33ms 重建的話，
            // 連 currentFingerprint 這種要掃過全部逐字稿的計算也會每幀跑一次。
            PlaybackTimeLabel(
                playback: playback, durationSeconds: recording.durationSeconds)

            PlaybackScrubber(
                playback: playback,
                durationSeconds: recording.durationSeconds)
                .frame(minWidth: 120, idealWidth: 220)

            Picker("泳道", selection: laneModeBinding) {
                Text("依標注").tag(SpeakerLaneMode.annotated)
                Text("原始").tag(SpeakerLaneMode.raw)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
            .disabled(clusters.isEmpty)
            .help("依標注：同一人物合併成一條泳道。原始：每個轉錄分段的語者各一條（分段轉錄時各段編號互不相通）。")
        }
    }

    /// 泳道模式：手動切換優先；否則全部語者標注完＝依標注，
    /// 還在標注階段＝原始（即時錄音例外——每 turn 一塊，原始泳道會爆量）。
    private var effectiveLaneMode: SpeakerLaneMode {
        if let laneModeOverride { return laneModeOverride }
        guard !clusters.isEmpty else { return .raw }
        let fullyAnnotated = clusters.allSatisfy {
            $0.personId != nil && $0.assignmentMethod != .suggested
        }
        if fullyAnnotated { return .annotated }
        return recording.sourceType == .live ? .annotated : .raw
    }

    private var laneModeBinding: Binding<SpeakerLaneMode> {
        Binding(
            get: { effectiveLaneMode },
            set: { laneModeOverride = $0 }
        )
    }

    private var personColors: [String: Color] {
        var map: [String: Color] = [:]
        for person in model.persons {
            if let hex = person.colorHex, let color = Color(hex: hex) {
                map[person.id] = color
            }
        }
        return map
    }

    @ToolbarContentBuilder
    private var toolbarContent: some ToolbarContent {
        ToolbarItemGroup(placement: .primaryAction) {
            Button {
                model.summaryVisible.toggle()
            } label: {
                Label("摘要", systemImage: "sparkles.rectangle.stack")
            }
            .labelStyle(.titleAndIcon)
            .disabled(segments.isEmpty)
            .help("生成會議紀錄、重點摘要或每人觀點")

            Menu {
                Menu {
                    ForEach(ExportFormat.allCases, id: \.rawValue) { format in
                        Button(format.rawValue.uppercased()) {
                            exportViaPanel(format: format)
                        }
                    }
                } label: {
                    Label("匯出逐字稿", systemImage: "square.and.arrow.up")
                }
                .disabled(segments.isEmpty)

                Menu {
                    ForEach(orderedCollections) { collection in
                        Button(sceneDisplayName(collection)) {
                            // nil 即預設場景是資料層慣例：挑預設場景時存 nil，
                            // 才不會出現「無場景」與預設場景兩個行為相同的選項。
                            Task {
                                await setCollection(
                                    collection.isDefault ? nil : collection.id)
                            }
                        }
                    }
                } label: {
                    Label(sceneMenuTitle, systemImage: "square.stack.3d.up")
                }

                Divider()

                // 這條路徑是 `.preserve`：人工結果原封保留，所以**不需要**確認框。
                // 原本這個動作會靜默蓋掉人工編修，現在它是安全動作。
                Button {
                    Task { await model.reidentify(recording, manualOverride: .preserve) }
                } label: {
                    Label(
                        clusters.isEmpty ? "辨識語者" : "重新辨識語者（保留人工結果）",
                        systemImage: "person.crop.circle.badge.questionmark")
                }
                .disabled(segments.isEmpty || model.currentJob != nil)

                Button("重跑語者辨識並捨棄人工結果…", role: .destructive) {
                    confirmingIdentifyOverwrite = true
                }
                .disabled(
                    segments.isEmpty
                        || model.currentJob != nil
                        || footprint?.hasSpeakerEdits != true)

                Button {
                    startRetranscribe()
                } label: {
                    // 已有逐字稿才會先跳確認框，也才需要 HIG 的「…」；
                    // 沒有逐字稿時直接執行（沒有東西可毀）。
                    Label(
                        recording.activeTranscriptId == nil ? "重新轉錄" : "重新轉錄…",
                        systemImage: "arrow.trianglehead.2.counterclockwise")
                }
                .disabled(model.currentJob != nil)

                Menu {
                    Button {
                        Task {
                            await reloadArtifacts()
                            showingArtifactHistory = true
                        }
                    } label: {
                        Label(
                            "處理歷程…",
                            systemImage: "point.3.connected.trianglepath.dotted")
                    }
                    .disabled(segments.isEmpty)

                    Button {
                        Task {
                            await model.runPostprocess(
                                recording: recording,
                                chain: model.automaticPostProcessConfiguration.chain,
                                manualOverride: .preserve)
                        }
                    } label: {
                        Label("依自動設定重新處理（保留人工編修）", systemImage: "arrow.clockwise")
                    }
                    .disabled(
                        segments.isEmpty
                            || model.currentJob != nil
                            || model.automaticPostProcessConfiguration.chain.isEmpty)

                    Button("重新處理並捨棄人工編修…", role: .destructive) {
                        confirmingPostprocessOverwrite = true
                    }
                    .disabled(
                        segments.isEmpty
                            || model.currentJob != nil
                            || model.automaticPostProcessConfiguration.chain.isEmpty
                            || footprint?.hasTextEdits != true)

                    SettingsLink {
                        Label("自動後處理設定…", systemImage: "gearshape")
                    }

                    Divider()

                    Button("回到原始轉錄…", role: .destructive) {
                        confirmingClearPostprocess = true
                    }
                    .disabled(segments.isEmpty || model.currentJob != nil)
                } label: {
                    Label("逐字稿處理", systemImage: "wand.and.stars")
                }

                Divider()

                Button(role: .destructive) {
                    confirmingDelete = true
                } label: {
                    Label("刪除錄音…", systemImage: "trash")
                }
                .disabled(model.currentJob != nil)
            } label: {
                Label("更多", systemImage: "ellipsis.circle")
            }
            .labelStyle(.titleAndIcon)
            .help("匯出、場景、重新處理與刪除")
        }
    }

    // MARK: - 衍生資料

    private var taskKey: String {
        "\(recording.activeTranscriptId ?? "-")|\(model.currentJob == nil)"
    }

    /// 預設場景排最前，與「場景」頁一致。
    private var orderedCollections: [CollectionRecord] {
        collections.filter(\.isDefault) + collections.filter { !$0.isDefault }
    }

    private var sceneMenuTitle: String {
        // collectionId == nil＝預設場景（資料層慣例），不是「沒有場景」。
        if recording.collectionId == nil {
            return String(
                format: String(localized: "場景：%@"),
                String(localized: "預設場景"))
        }
        guard let collection = collections.first(where: { $0.id == recording.collectionId })
        else {
            // collections 還沒載入完成時的過渡標題
            return String(localized: "設定場景")
        }
        return String(
            format: String(localized: "場景：%@"),
            sceneDisplayName(collection))
    }

    /// 「回到原始轉錄」的說明。有人工編修時要講清楚兩個按鈕的差別。
    private var clearPostprocessMessage: String {
        let base = String(
            localized: "目前顯示會切回模型原始輸出；後處理與人工編修版本仍完整保留在處理歷程，可隨時切回或從任一版本重做。")
        guard let footprint, footprint.hasTextEdits else { return base }
        return base + "\n\n"
            + String.localizedStringWithFormat(
                String(localized: "你有 %lld 句人工編修過的文字。「保留人工編修」會把它們疊回原始轉錄上；「連人工編修一起清除」會讓它們從目前版本消失（但仍留在處理歷程，可以切回）。"),
                footprint.editedSegmentCount)
    }

    /// 文字層的破壞性確認。**必須**寫明還救得回來，那是原則 (1) 對使用者的承諾。
    private var postprocessOverwriteMessage: String {
        let count = footprint?.editedSegmentCount ?? 0
        return String.localizedStringWithFormat(
            String(localized: "你人工編修過的 %lld 句文字會被自動處理結果取代。\n\n捨棄的版本仍完整保留在「逐字稿處理歷程」，隨時可以切回。語者指派與人工改過的語者名稱不受影響。"),
            count)
    }

    /// 語者層的破壞性確認。與文字層的唯一實質差異就是「無法還原」——不可省略。
    private var identifyOverwriteMessage: String {
        var lines: [String] = []
        if let footprint {
            if footprint.manualSpeakerSegmentCount > 0 {
                lines.append(
                    String.localizedStringWithFormat(
                        String(localized: "・%lld 句人工指定的語者"),
                        footprint.manualSpeakerSegmentCount))
            }
            if footprint.manualClusterCount > 0 {
                lines.append(
                    String.localizedStringWithFormat(
                        String(localized: "・%lld 個人工新增或確認過的語者"),
                        footprint.manualClusterCount))
            }
            if footprint.renamedClusterCount > 0 {
                lines.append(
                    String.localizedStringWithFormat(
                        String(localized: "・%lld 個人工改過的語者名稱"),
                        footprint.renamedClusterCount))
            }
        }
        lines.append(String(localized: "・語者與人物的人工指派關係"))
        return String(localized: "會清除且無法還原（語者結果沒有版本歷程）：") + "\n"
            + lines.joined(separator: "\n") + "\n\n"
            + String(localized: "保留：人物本身、聲紋樣本、逐字稿文字與其人工編修。")
    }

    private var subtitle: String {
        var parts = [TranscriptExporter.clockTime(recording.durationSeconds)]
        if !segments.isEmpty {
            parts.append(String.localizedStringWithFormat(
                String(localized: "%lld 段"), segments.count))
        }
        // 全部標注完＝實際人物數；否則以標籤聯集近似（分段轉錄的 cluster 數會高估）
        let assignedPersons = Set(
            clusters.compactMap { $0.assignmentMethod != .suggested ? $0.personId : nil })
        let fullyAnnotated =
            !clusters.isEmpty
            && clusters.allSatisfy { $0.personId != nil && $0.assignmentMethod != .suggested }
        let speakerCount =
            fullyAnnotated
            ? assignedPersons.count
            : Set(segments.compactMap(\.localSpeakerLabel)).count
        if speakerCount > 0 {
            parts.append(String.localizedStringWithFormat(
                String(localized: "%lld 位語者"), speakerCount))
        }
        return parts.joined(separator: "・")
    }

    private func setCollection(_ collectionId: String?) async {
        do {
            try await model.services.setRecordingCollection(
                recordingId: recording.id, collectionId: collectionId)
        } catch {
            model.errorMessage = String(
                localized: "變更錄音場景失敗：\(error.localizedDescription)")
        }
        await model.reloadRecordings()
    }

    private func exportViaPanel(format: ExportFormat) {
        let rows = TranscriptExporter.rows(
            from: segments, layer: .current, speakerNames: segmentSpeakerNames)
        let data = TranscriptExporter.export(
            format: format, title: recording.title,
            durationSeconds: recording.durationSeconds, segments: rows)
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(recording.title).\(format.rawValue)"
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            do {
                try data.write(to: url)
            } catch {
                // 磁碟已滿、目標唯讀、外接碟被拔掉——這些都必須讓使用者知道
                Task { @MainActor in
                    model.errorMessage = String(
                        localized: "匯出失敗：\(error.localizedDescription)")
                }
            }
        }
    }
}

// MARK: - 刪除錄音文案

/// 刪除錄音確認框的說明；RootView 的 sidebar 刪除共用同一份，兩處不可各寫各的。
/// 即時錄音沒有「原始檔」——受管音訊就是唯一一份，文案必須照實說。
func deleteRecordingMessage(for recording: RecordingRecord) -> String {
    switch recording.sourceType {
    case .live:
        return String(
            localized: "這是即時錄音，這是唯一的音訊檔：音訊、逐字稿與摘要刪除後無法復原；人物與聲紋保留。")
    case .file:
        return String(
            localized: "音訊副本、逐字稿與摘要會一併刪除；已建立的人物與聲紋保留。原始音訊檔不受影響。")
    }
}

// MARK: - 任務失敗橫幅

/// 任務失敗後的可行動提示。錄音頁本身照常可用（工具列不再被鎖住），
/// 使用者可以直接重試，或關掉橫幅自己處理。
struct FailureBanner: View {
    @Environment(AppModel.self) private var model
    let failure: AppModel.FailedJob
    @State private var expanded = false
    @State private var confirmingRetry = false

    /// 重跑會不會毀掉既有逐字稿（含人工編修）
    private var retryIsDestructive: Bool {
        let hasTranscript = model.recordings
            .first { $0.id == failure.recordingId }?.activeTranscriptId != nil
        return failure.retry?.isDestructive(hasTranscript: hasTranscript) ?? false
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(failure.kind.label)失敗")
                        .font(.callout.weight(.medium))
                    Text(failure.message)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(expanded ? nil : 2)
                        .textSelection(.enabled)
                }
                Spacer(minLength: 8)
                if failure.message.count > 80 {
                    Button(expanded ? "收合" : "詳情") { expanded.toggle() }
                        .buttonStyle(.link)
                        .font(.caption)
                }
                if failure.retry != nil {
                    Button(retryIsDestructive ? "重試…" : "重試") {
                        if retryIsDestructive {
                            confirmingRetry = true
                        } else {
                            Task { await model.retryFailedJob(failure) }
                        }
                    }
                }
                Button {
                    model.dismissFailure(recordingId: failure.recordingId)
                } label: {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.borderless)
                .frame(minWidth: 20, minHeight: 20)
                .accessibilityLabel("關閉失敗通知")
                .help("關閉（「任務」頁仍保留這筆紀錄）")
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.orange.opacity(0.12))
        .overlay(alignment: .bottom) { Divider() }
        .confirmationDialog(
            "再跑一次這個破壞性任務？",
            isPresented: $confirmingRetry,
            titleVisibility: .visible
        ) {
            Button(retryLabel, role: .destructive) {
                Task { await model.retryFailedJob(failure) }
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text(retryMessage)
        }
    }

    /// 三種破壞性重跑毀掉的東西不同，文案不可共用。
    private var retryLabel: String {
        switch failure.retry {
        case .identify: return String(localized: "重跑並捨棄人工語者結果")
        case .postprocess: return String(localized: "重跑並捨棄人工編修")
        case .retranscribe, .none: return String(localized: "重新轉錄")
        }
    }

    private var retryMessage: String {
        switch failure.retry {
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
}

// MARK: - 任務進度

/// 任務進度列。TranscribingView（轉錄全版面）的表頭；辨識／後處理等
/// 不重建逐字稿的任務則單獨用它當細條進度，讓內容照常顯示。
private struct JobProgressHeader: View {
    @Environment(AppModel.self) private var model
    let job: AppModel.JobProgress
    /// 進行中的 jobId——停止鈕靠它定位任務。
    var jobId: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(stageTitle)
                    .font(.headline)
                Spacer()
                if let detail = job.detail {
                    Text(detail)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if let jobId {
                    if model.cancelingJobs.contains(jobId) {
                        Text("停止中…")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        // 停止不是破壞性動作，不需要二次確認。但要說清楚：
                        // 已經寫進去的結果不會因為停止而回復。
                        Button("停止") {
                            Task { await model.cancelJob(id: jobId) }
                        }
                        .controlSize(.small)
                        .help("停止這個任務。已經寫入的結果不會被回復。")
                    }
                }
            }
            ProgressView(value: job.fraction)
            // 失敗的任務會離開 activeJobs 並改由 FailureBanner 呈現，
            // 所以這裡不再需要錯誤欄位。
        }
        .padding()
        .background(.bar)
    }

    private var stageTitle: String {
        switch job.state {
        case .queued: return String(localized: "排隊中")
        case .decoding: return String(localized: "解碼音訊中")
        case .transcribing:
            return String(
                format: String(localized: "轉錄中 %.0f%%"), job.fraction * 100)
        case .embedding: return String(localized: "高精度語者分析中")
        case .identifying: return String(localized: "辨識語者中")
        case .postprocessing: return String(localized: "後處理中")
        case .failed: return String(localized: "任務失敗")
        // done/canceled 只在終態通知與移出 activeJobs 之間短暫可見；
        // 用共用的在地化標籤，不可漏出 rawValue。
        case .done, .canceled: return job.state.displayLabel
        }
    }
}

// MARK: - 轉錄進行中

struct TranscribingView: View {
    let job: AppModel.JobProgress
    /// 進行中的 jobId——停止鈕靠它定位任務。
    var jobId: String?

    var body: some View {
        VStack(spacing: 0) {
            JobProgressHeader(job: job, jobId: jobId)

            if job.partialSegments.isEmpty {
                Spacer()
                ProgressView("模型處理中…")
                Spacer()
            } else {
                ScrollViewReader { proxy in
                    List {
                        ForEach(Array(job.partialSegments.enumerated()), id: \.offset) {
                            index, segment in
                            SegmentRowView(
                                start: segment.start,
                                speaker: segment.speakerLabel,
                                text: segment.text,
                                isCurrent: false
                            )
                            .id(index)
                        }
                    }
                    .onChange(of: job.partialSegments.count) {
                        proxy.scrollTo(job.partialSegments.count - 1, anchor: .bottom)
                    }
                }
            }
        }
    }
}

// MARK: - Segment 列表

private struct SegmentListView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let segments: [SegmentRecord]
    var speakerNames: [String: String] = [:]
    /// segment.clusterId → 配色用的標籤。人工改過語者之後名字換了，
    /// 顏色也必須跟著換，所以配色 key 要跟著 cluster 走而不是原始的 S0x。
    var speakerColorKeys: [String: String] = [:]
    /// 可指派的語者（本錄音的 clusters），供右鍵改語者
    var clusters: [SpeakerClusterRecord] = []
    let playback: PlaybackModel
    let onEdit: (SegmentRecord) -> Void
    var onEditTiming: ((SegmentRecord) -> Void)?
    var onSetSpeaker: ((SegmentRecord, String?) -> Void)?
    var onResolveSuggestion: ((SegmentRecord, Bool) -> Void)?
    var onAddSpeaker: ((SegmentRecord) -> Void)?
    /// 任務進行中鎖住編修動作（跳播與閱讀不受影響）。
    var editingDisabled = false
    @State private var selectedSegmentId: String?

    private func label(_ cluster: SpeakerClusterRecord) -> String {
        speakerNames[cluster.id] ?? cluster.effectiveLabel
    }

    private var selectedSegment: SegmentRecord? {
        segments.first { $0.id == selectedSegmentId }
    }

    /// 播放頭落在哪一段（二分搜尋；segments 已按時間排序）。
    ///
    /// 刻意住在這個子 view：`playback.currentTime` 每 33ms 更新一次，讀它的 view
    /// 就得跟著重建。放在 `RecordingDetailView` 會把 toolbar、fingerprint、TimelinePane
    /// 全部拖進每秒 30 次的重建——**不要**把它搬回外層，也不要在外層讀 `currentTime`。
    ///
    /// 播放頭停在兩段之間（靜音）時仍高亮前一段：段落之間本來就有空隙，
    /// 讓高亮消失只會讓列表閃爍。
    private var currentIndex: Int? {
        guard !segments.isEmpty else { return nil }
        let time = playback.currentTime
        var low = 0
        var high = segments.count - 1
        var result: Int?
        while low <= high {
            let mid = (low + high) / 2
            if segments[mid].startTime <= time {
                result = mid
                low = mid + 1
            } else {
                high = mid - 1
            }
        }
        return result
    }

    private func onSeek(_ time: Double) {
        playback.seek(to: time)
    }

    var body: some View {
        let currentIndex = currentIndex
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Text("逐字稿")
                    .font(.headline)
                Text("\(segments.count) 段")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    if let selectedSegment { onEdit(selectedSegment) }
                } label: {
                    Label("編輯片段", systemImage: "pencil")
                }
                .controlSize(.small)
                .disabled(selectedSegment == nil || editingDisabled)

                Menu {
                    if let selectedSegment {
                        segmentActions(selectedSegment)
                    }
                } label: {
                    Label("片段動作", systemImage: "ellipsis.circle")
                }
                .controlSize(.small)
                .disabled(selectedSegment == nil)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(.bar)

            ScrollViewReader { proxy in
                List(selection: $selectedSegmentId) {
                    ForEach(Array(segments.enumerated()), id: \.element.id) {
                        index, segment in
                        SegmentRowView(
                            start: segment.startTime,
                            speaker: segment.clusterId.flatMap { speakerNames[$0] }
                                ?? segment.localSpeakerLabel,
                            colorKey: segment.clusterId.flatMap { speakerColorKeys[$0] }
                                ?? segment.localSpeakerLabel,
                            text: segment.displayText,
                            isCurrent: index == currentIndex,
                            isEdited: segment.textCurrentIsEdited,
                            speakerManual: segment.clusterAssignedBy == .manual,
                            hasSuggestion: segment.hasOpenSuggestion
                        )
                        .id(segment.id)
                        .tag(segment.id)
                        .contentShape(Rectangle())
                        .onTapGesture(count: 2) {
                            if !editingDisabled { onEdit(segment) }
                        }
                        .accessibilityAction {
                            selectedSegmentId = segment.id
                            onSeek(segment.startTime)
                        }
                        .accessibilityAction(named: "編輯文字") {
                            guard !editingDisabled else { return }
                            selectedSegmentId = segment.id
                            onEdit(segment)
                        }
                        .contextMenu {
                            segmentActions(segment)
                        }
                    }
                }
                .onChange(of: selectedSegmentId) { _, id in
                    guard let id,
                        let segment = segments.first(where: { $0.id == id })
                    else { return }
                    onSeek(segment.startTime)
                }
                .onChange(of: currentIndex) { _, newIndex in
                    guard playback.isPlaying, let newIndex,
                        segments.indices.contains(newIndex)
                    else { return }
                    if reduceMotion {
                        proxy.scrollTo(segments[newIndex].id, anchor: .center)
                    } else {
                        withAnimation(.easeInOut(duration: 0.2)) {
                            proxy.scrollTo(segments[newIndex].id, anchor: .center)
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func segmentActions(_ segment: SegmentRecord) -> some View {
        Button("編輯文字") { onEdit(segment) }
            .disabled(editingDisabled)
        if let onEditTiming {
            Button("調整時間範圍…") { onEditTiming(segment) }
                .disabled(editingDisabled)
        }
        Button("跳到此處播放") { onSeek(segment.startTime) }
        if let onSetSpeaker, !clusters.isEmpty {
            Divider()
            Menu("改為語者") {
                ForEach(clusters) { cluster in
                    Button {
                        onSetSpeaker(segment, cluster.id)
                    } label: {
                        if cluster.id == segment.clusterId {
                            Label(label(cluster), systemImage: "checkmark")
                        } else {
                            Text(label(cluster))
                        }
                    }
                }
                if let onAddSpeaker {
                    Divider()
                    Button("新增語者…") { onAddSpeaker(segment) }
                }
                if segment.clusterId != nil {
                    Divider()
                    Button("解除指派", role: .destructive) {
                        onSetSpeaker(segment, nil)
                    }
                }
            }
            .disabled(editingDisabled)
        }
        if segment.hasOpenSuggestion, let onResolveSuggestion,
            let suggested = segment.suggestedClusterId,
            let cluster = clusters.first(where: { $0.id == suggested })
        {
            Divider()
            Button("採用建議：\(label(cluster))") {
                onResolveSuggestion(segment, true)
            }
            .disabled(editingDisabled)
            Button("維持目前語者") {
                onResolveSuggestion(segment, false)
            }
            .disabled(editingDisabled)
        }
    }
}

/// 可由滑鼠、鍵盤、VoiceOver 與 Switch Control 操作的播放位置。
/// TimelinePane 的點擊跳播只是視覺快捷方式，核心操作不能只靠手勢。
private struct PlaybackScrubber: View {
    let playback: PlaybackModel
    let durationSeconds: Double

    var body: some View {
        Slider(
            value: Binding(
                get: { playback.currentTime },
                set: { playback.seek(to: $0) }),
            in: 0...max(durationSeconds, 0.01)
        )
        .accessibilityLabel("播放位置")
        .accessibilityValue(
            "\(TranscriptExporter.clockTime(playback.currentTime)) / \(TranscriptExporter.clockTime(durationSeconds))"
        )
        .accessibilityAdjustableAction { direction in
            let delta = direction == .increment ? 5.0 : -5.0
            playback.seek(to: playback.currentTime + delta)
        }
    }
}

/// 播放位置文字。只讀 `playback.currentTime`，讓整頁不必跟著每 33ms 重建。
private struct PlaybackTimeLabel: View {
    let playback: PlaybackModel
    let durationSeconds: Double

    var body: some View {
        Text(
            "\(TranscriptExporter.clockTime(playback.currentTime)) / \(TranscriptExporter.clockTime(durationSeconds))"
        )
        .font(.caption.monospacedDigit())
        .foregroundStyle(.secondary)
    }
}

struct SegmentRowView: View {
    let start: Double
    let speaker: String?
    var colorKey: String?
    let text: String
    var isCurrent = false
    var isEdited = false
    var speakerManual = false
    var hasSuggestion = false

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Text(TranscriptExporter.clockTime(start))
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 52, alignment: .trailing)
            HStack(spacing: 3) {
                Text(speaker ?? "S??")
                    .font(.caption.bold())
                if speakerManual {
                    Image(systemName: "hand.raised.fill")
                        .font(.caption2)
                        .help("語者由人工指定，重跑辨識不會改動")
                        .accessibilityLabel("語者由人工指定")
                }
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(
                SpeakerPalette.color(for: colorKey ?? speaker).opacity(0.18), in: Capsule()
            )
            // 名字用 .primary：palette 色的小字在淺色模式對比不到 4.5:1，
            // 語者的色彩區辨交給膠囊底色。
            .foregroundStyle(.primary)
            Text(text)
                .textSelection(.enabled)
            if hasSuggestion {
                Image(systemName: "questionmark.circle.fill")
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .help("系統建議改成其他語者——右鍵可採用或維持")
                    .accessibilityLabel("有語者建議待確認")
            }
            if isEdited {
                Image(systemName: "pencil")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .help("已人工編修")
                    .accessibilityLabel("已人工編修")
            }
        }
        .padding(.vertical, 2)
        .padding(.horizontal, 4)
        .background(
            isCurrent ? AnyShapeStyle(.selection.opacity(0.25)) : AnyShapeStyle(.clear),
            in: RoundedRectangle(cornerRadius: 4))
    }
}

// MARK: - 編輯 sheet

private struct EditSegmentSheet: View {
    let segment: SegmentRecord
    /// 回傳是否儲存成功。失敗時 sheet 留著，使用者打的字不會消失。
    let onSave: (String?) async -> Bool

    @Environment(\.dismiss) private var dismiss
    @State private var text: String = ""
    @State private var saving = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("編輯片段 \(TranscriptExporter.clockTime(segment.startTime))")
                .font(.headline)
            if segment.textCurrent != segment.textRaw {
                Text("原文：\(segment.textRaw)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(3)
            }
            TextEditor(text: $text)
                .font(.body)
                .frame(minHeight: 100)
                .overlay(
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(.quaternary))
            HStack {
                // 不標 destructive：還原後這次編修仍留在處理歷程，完全可逆
                Button("還原為未編修") {
                    save(nil)
                }
                .disabled(!segment.textCurrentIsEdited || saving)
                Spacer()
                Button("取消") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("儲存") {
                    save(text)
                }
                .keyboardShortcut(.defaultAction)
                .disabled(
                    saving
                        || text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 480)
        .onAppear { text = segment.displayText }
    }

    /// 只在儲存成功時關閉；失敗時 sheet 與輸入都留著（錯誤由全域 alert 呈現）。
    private func save(_ text: String?) {
        Task {
            saving = true
            defer { saving = false }
            if await onSave(text) { dismiss() }
        }
    }
}

// MARK: - 片段時間編輯

/// 人工修正片段的時間範圍。模型斷句偶爾會早切／晚切，沒有這個入口就只能靠 HTTP API 改。
private struct EditSegmentTimingSheet: View {
    let segment: SegmentRecord
    let durationSeconds: Double
    /// 回傳是否儲存成功。失敗時 sheet 留著，使用者輸入的時間不會消失。
    let onSave: (Double, Double) async -> Bool

    @Environment(\.dismiss) private var dismiss
    @State private var startText = ""
    @State private var endText = ""
    @State private var saving = false

    private var parsed: (start: Double, end: Double)? {
        guard let start = Self.parseTime(startText),
            let end = Self.parseTime(endText),
            start >= 0, end > start, end <= durationSeconds
        else { return nil }
        return (start, end)
    }

    private var validationMessage: String? {
        guard parsed == nil else { return nil }
        return String(
            format: String(
                localized: "請輸入時間，可用秒數（如 4052.37）或時鐘格式（如 1:07:32.50）；結束時間須大於開始時間且不可超過錄音全長 %@。"),
            TranscriptExporter.clockTime(durationSeconds))
    }

    /// 接受純秒數（4052.37）與時鐘格式（ss、mm:ss、h:mm:ss，秒可帶小數）——
    /// 整個 app 都用時鐘時間顯示，只有這裡逼使用者心算換成秒數是自找錯誤。
    private static func parseTime(_ raw: String) -> Double? {
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return nil }
        let parts = trimmed.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count <= 3 else { return nil }
        if parts.count == 1 {
            guard let value = Double(parts[0]), value.isFinite else { return nil }
            return value
        }
        var total = 0.0
        for (index, part) in parts.enumerated() {
            if index == parts.count - 1 {
                // 秒：可帶小數；多段格式下必須 < 60
                guard let value = Double(part), value.isFinite,
                    value >= 0, value < 60
                else { return nil }
                total = total * 60 + value
            } else {
                guard let value = Int(part), value >= 0 else { return nil }
                // 中段（h:mm:ss 的分）必須 < 60；最前段（時或分）不設上限
                if index > 0, value >= 60 { return nil }
                total = total * 60 + Double(value)
            }
        }
        return total
    }

    /// h:mm:ss.ff（帶小數）。`clockTime` 會截掉小數——拿它預填的話，
    /// 原封不動按下儲存就默默丟失次秒精度。
    private static func clockText(_ seconds: Double) -> String {
        let totalCentis = Int((seconds * 100).rounded())
        let centis = totalCentis % 100
        let total = totalCentis / 100
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        let base =
            h > 0
            ? String(format: "%d:%02d:%02d", h, m, s)
            : String(format: "%d:%02d", m, s)
        return String(format: "%@.%02d", base, centis)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("調整片段時間").font(.headline)
            Text(segment.displayText)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(3)
            HStack(spacing: 12) {
                LabeledContent(String(localized: "開始")) {
                    TextField("0:00.00", text: $startText)
                        .frame(width: 90)
                        .multilineTextAlignment(.trailing)
                }
                LabeledContent(String(localized: "結束")) {
                    TextField("0:00.00", text: $endText)
                        .frame(width: 90)
                        .multilineTextAlignment(.trailing)
                }
            }
            Text(
                String(
                    format: String(localized: "錄音全長 %@"),
                    TranscriptExporter.clockTime(durationSeconds))
            )
            .font(.caption)
            .foregroundStyle(.secondary)
            if let validationMessage {
                Text(validationMessage)
                    .font(.caption)
                    .foregroundStyle(.red)
            }
            HStack {
                Spacer()
                Button("取消") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("儲存") {
                    guard let parsed else { return }
                    // 只在儲存成功時關閉；失敗時 sheet 與輸入都留著
                    Task {
                        saving = true
                        defer { saving = false }
                        if await onSave(parsed.start, parsed.end) { dismiss() }
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(parsed == nil || saving)
            }
        }
        .padding(20)
        .frame(width: 420)
        .onAppear {
            startText = Self.clockText(segment.startTime)
            endText = Self.clockText(segment.endTime)
        }
    }
}

private struct TextArtifactHistorySheet: View {
    let artifacts: [TextArtifactRecord]
    let activeArtifactId: String?
    let canRun: Bool
    let onSelect: (TextArtifactRecord) -> Void
    let onRerun: (TextArtifactRecord) -> Void

    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List(artifacts) { artifact in
                VStack(alignment: .leading, spacing: 7) {
                    HStack {
                        Image(systemName: icon(for: artifact))
                            .foregroundStyle(
                                artifact.id == activeArtifactId
                                    ? Color.accentColor : Color.secondary)
                        Text(artifact.label)
                            .font(.headline)
                        if artifact.id == activeArtifactId {
                            Text("目前版本")
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(.tint.opacity(0.14), in: Capsule())
                        }
                        Spacer()
                        Text(artifact.createdAt, style: .relative)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Text(provenance(for: artifact))
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                    if artifact.scope == .segmentSet {
                        HStack {
                            Button("設為目前版本") {
                                onSelect(artifact)
                            }
                            .disabled(artifact.id == activeArtifactId)
                            Button("從這版重新處理") {
                                onRerun(artifact)
                            }
                            .disabled(!canRun)
                        }
                        .buttonStyle(.borderless)
                    }
                }
                .padding(.vertical, 5)
            }
            .overlay {
                if artifacts.isEmpty {
                    ContentUnavailableView(
                        "沒有處理歷程",
                        systemImage:
                            "clock.arrow.trianglehead.counterclockwise.rotate.90")
                }
            }
            .navigationTitle("逐字稿處理歷程")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
        }
        .frame(minWidth: 620, minHeight: 420)
    }

    private func icon(for artifact: TextArtifactRecord) -> String {
        switch artifact.kind {
        case .transcript: "waveform"
        case .processed: "wand.and.stars"
        case .humanEdit: "pencil"
        case .translation: "character.bubble"
        case .summary: "doc.text"
        case .external: "arrow.up.right.square"
        }
    }

    private func provenance(for artifact: TextArtifactRecord) -> String {
        var values = [artifact.processorId, artifact.processorRevision]
        if let modelId = artifact.modelId { values.append(modelId) }
        return values.joined(separator: " · ")
    }
}
