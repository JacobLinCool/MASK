import AppKit
import MaskCore
import MaskData
import SwiftUI

struct RecordingDetailView: View {
    @Environment(AppModel.self) private var model
    let recording: RecordingRecord

    @State private var segments: [SegmentRecord] = []
    @State private var clusters: [SpeakerClusterRecord] = []
    @State private var collections: [CollectionRecord] = []
    @State private var playback = PlaybackModel()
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
    /// 使用者手動切換的泳道模式；nil＝依標注進度自動選。
    @State private var laneModeOverride: SpeakerLaneMode?

    var body: some View {
        @Bindable var model = model
        Group {
            if let job = model.currentJob {
                TranscribingView(job: job)
            } else if segments.isEmpty {
                ContentUnavailableView(
                    "尚無轉錄內容", systemImage: "text.bubble",
                    description: Text("此錄音還沒有完成的轉錄"))
            } else {
                content
            }
        }
        .navigationTitle(recording.title)
        .navigationSubtitle(subtitle)
        .toolbar { toolbarContent }
        .inspector(isPresented: $model.summaryVisible) {
            SummaryDrawer(recording: recording, currentFingerprint: currentFingerprint)
                .inspectorColumnWidth(min: 260, ideal: 320, max: 420)
        }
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
            Text("音訊副本、逐字稿與摘要會一併刪除；已建立的人物與聲紋保留。原始音訊檔不受影響。")
        }
        .task(id: taskKey) {
            segments = await model.segments(for: recording)
            clusters = await model.speakers(for: recording.id)
            collections = (try? await model.services.collections.list()) ?? []
            if let path = recording.storedAudioPath, playback.duration == 0 {
                playback.load(url: URL(fileURLWithPath: path))
            }
        }
        .alert("新增人物並指派", isPresented: namingClusterBinding) {
            TextField("人物名稱", text: $newPersonName)
            Button("取消", role: .cancel) { namingCluster = nil }
            Button("建立") {
                if let cluster = namingCluster, !newPersonName.isEmpty {
                    Task {
                        await model.assignSpeaker(
                            clusterId: cluster.id, recordingId: recording.id,
                            personId: nil, newPersonName: newPersonName)
                        clusters = await model.speakers(for: recording.id, refresh: true)
                    }
                }
                namingCluster = nil
            }
        } message: {
            Text("此語者的聲紋會記錄到新人物，之後的錄音可自動辨識。")
        }
        .alert("新增語者", isPresented: newSpeakerBinding) {
            TextField("語者名稱（例如：訪客）", text: $newSpeakerName)
            Button("取消", role: .cancel) { newSpeakerForSegment = nil }
            Button("建立並指派") {
                if let segment = newSpeakerForSegment,
                    !newSpeakerName.trimmingCharacters(in: .whitespaces).isEmpty
                {
                    let name = newSpeakerName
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
                            clusterId: cluster.id, label: nil, recordingId: recording.id)
                        await reload()
                    }
                }
                renamingCluster = nil
            }
            Button("儲存") {
                if let cluster = renamingCluster {
                    let label = renameLabel
                    Task {
                        await model.renameSpeaker(
                            clusterId: cluster.id, label: label, recordingId: recording.id)
                        await reload()
                    }
                }
                renamingCluster = nil
            }
        } message: {
            Text("改名只影響顯示，重跑辨識不會覆寫。")
        }
        .onChange(of: recording.id) { laneModeOverride = nil }
        .onDisappear { playback.stop() }
        .sheet(item: $editingSegment) { segment in
            EditSegmentSheet(segment: segment) { newText in
                Task {
                    segments = await model.saveSegmentEdit(
                        segment: segment, textEdited: newText)
                }
            }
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
    }

    private var content: some View {
        VStack(spacing: 0) {
            VStack(spacing: 8) {
                TimelinePane(
                    recording: recording, segments: segments, clusters: clusters,
                    personColors: personColors, laneMode: effectiveLaneMode,
                    playback: playback)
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
                clusters: clusters,
                currentIndex: currentSegmentIndex,
                isPlaying: playback.isPlaying,
                onSeek: { playback.seek(to: $0) },
                onEdit: { editingSegment = $0 },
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
                }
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

    private var namingClusterBinding: Binding<Bool> {
        Binding(
            get: { namingCluster != nil },
            set: { if !$0 { namingCluster = nil } }
        )
    }

    private var playbackBar: some View {
        HStack(spacing: 12) {
            Button {
                playback.togglePlayback()
            } label: {
                Image(systemName: playback.isPlaying ? "pause.fill" : "play.fill")
                    .frame(width: 18)
            }
            .keyboardShortcut(.space, modifiers: [])

            Text(
                "\(TranscriptExporter.clockTime(playback.currentTime)) / \(TranscriptExporter.clockTime(recording.durationSeconds))"
            )
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)

            Spacer(minLength: 0)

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
        ToolbarItem {
            Menu {
                Button("（無）") {
                    Task { await setCollection(nil) }
                }
                ForEach(collections) { collection in
                    Button(collection.name) {
                        Task { await setCollection(collection.id) }
                    }
                }
            } label: {
                Label(
                    collections.first { $0.id == recording.collectionId }?.name
                        ?? String(localized: "場景"),
                    systemImage: "square.stack.3d.up")
            }
            .help("掛上場景後，語者辨識優先比對場景成員（場景會自動記住出現過的人）")
        }
        ToolbarItem {
            Menu {
                ForEach(ExportFormat.allCases, id: \.rawValue) { format in
                    Button(format.rawValue.uppercased()) {
                        exportViaPanel(format: format)
                    }
                }
            } label: {
                Label("匯出", systemImage: "square.and.arrow.up")
            }
            .disabled(segments.isEmpty)
        }
        ToolbarItem {
            Button {
                model.summaryVisible.toggle()
            } label: {
                Label("摘要", systemImage: "sparkles.rectangle.stack")
            }
            .disabled(segments.isEmpty)
            .help("生成會議紀錄／重點摘要／每人觀點")
        }
        ToolbarItem {
            Button {
                confirmingRetranscribe = true
            } label: {
                Label("重新轉錄", systemImage: "arrow.trianglehead.2.counterclockwise")
            }
            .disabled(model.currentJob != nil)
            .help("用目前引擎從頭重新轉錄；逐字稿與語者標注會全部重置（人物與聲紋保留）")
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
                Text("整條 pipeline 會從頭重跑：現有逐字稿（含人工編修的文字）、語者分群與指派都會重置。人物與聲紋保留，新結果會自動再比對。")
            }
        }
        ToolbarItem {
            Button {
                Task { await model.reidentify(recording) }
            } label: {
                Label("重新辨識語者", systemImage: "person.crop.circle.badge.questionmark")
            }
            .disabled(segments.isEmpty || model.currentJob != nil)
            .help(
                clusters.isEmpty
                    ? String(localized: "此錄音尚未辨識語者，點此執行高精度離線分析並比對人物")
                    : String(localized: "重新執行完整語者分析與人物比對（會覆寫自動指派，人工指派保留）"))
        }
        ToolbarItem {
            Menu {
                Button("套用預設（簡轉繁＋盤古之白）") {
                    Task {
                        await model.runPostprocess(
                            recording: recording, chain: PostProcessRegistry.defaultChain)
                    }
                }
                Button("預設＋智慧格式化（本地 LLM）") {
                    Task {
                        await model.runPostprocess(
                            recording: recording,
                            chain: PostProcessRegistry.defaultChain + ["fm_format"])
                    }
                }
                .disabled(!PostProcessRegistry.isSmartFormatAvailable)
                Divider()
                Button("清除後處理結果", role: .destructive) {
                    Task {
                        await model.runPostprocess(recording: recording, chain: [])
                    }
                }
            } label: {
                Label("後處理", systemImage: "wand.and.stars")
            }
            .disabled(segments.isEmpty || model.currentJob != nil)
        }
        ToolbarItem {
            Button(role: .destructive) {
                confirmingDelete = true
            } label: {
                Label("刪除錄音", systemImage: "trash")
            }
            .disabled(model.currentJob != nil)
        }
    }

    // MARK: - 衍生資料

    private var taskKey: String {
        "\(recording.activeTranscriptId ?? "-")|\(model.currentJob == nil)"
    }

    private var currentFingerprint: String? {
        guard let transcriptId = recording.activeTranscriptId, !segments.isEmpty else {
            return nil
        }
        return Summarizer.fingerprint(transcriptId: transcriptId, segments: segments)
    }

    private var currentSegmentIndex: Int? {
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
        if let result, time <= segments[result].endTime + 0.75 {
            return result
        }
        return result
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
        guard var updated = try? await model.services.recordings.fetch(id: recording.id) else {
            return
        }
        updated.collectionId = collectionId
        try? await model.services.recordings.update(updated)
        await model.reloadRecordings()
    }

    private func exportViaPanel(format: ExportFormat) {
        let rows = TranscriptExporter.rows(
            from: segments, layer: .edited, speakerNames: segmentSpeakerNames)
        let data = TranscriptExporter.export(
            format: format, title: recording.title,
            durationSeconds: recording.durationSeconds, segments: rows)
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(recording.title).\(format.rawValue)"
        panel.begin { response in
            if response == .OK, let url = panel.url {
                try? data.write(to: url)
            }
        }
    }
}

// MARK: - 轉錄進行中

struct TranscribingView: View {
    let job: AppModel.JobProgress

    var body: some View {
        VStack(spacing: 0) {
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
                }
                ProgressView(value: job.fraction)
                if let error = job.errorMessage {
                    Text(error)
                        .font(.callout)
                        .foregroundStyle(.red)
                }
            }
            .padding()
            .background(.bar)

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
        default: return job.state.rawValue
        }
    }
}

// MARK: - Segment 列表

private struct SegmentListView: View {
    let segments: [SegmentRecord]
    var speakerNames: [String: String] = [:]
    /// 可指派的語者（本錄音的 clusters），供右鍵改語者
    var clusters: [SpeakerClusterRecord] = []
    let currentIndex: Int?
    let isPlaying: Bool
    let onSeek: (Double) -> Void
    let onEdit: (SegmentRecord) -> Void
    var onSetSpeaker: ((SegmentRecord, String?) -> Void)?
    var onResolveSuggestion: ((SegmentRecord, Bool) -> Void)?
    var onAddSpeaker: ((SegmentRecord) -> Void)?

    private func label(_ cluster: SpeakerClusterRecord) -> String {
        speakerNames[cluster.id] ?? cluster.effectiveLabel
    }

    var body: some View {
        ScrollViewReader { proxy in
            List(Array(segments.enumerated()), id: \.element.id) { index, segment in
                SegmentRowView(
                    start: segment.startTime,
                    speaker: segment.clusterId.flatMap { speakerNames[$0] }
                        ?? segment.localSpeakerLabel,
                    colorKey: segment.localSpeakerLabel,
                    text: segment.displayText,
                    isCurrent: index == currentIndex,
                    isEdited: segment.textEdited != nil,
                    speakerManual: segment.clusterAssignedBy == .manual,
                    hasSuggestion: segment.hasOpenSuggestion
                )
                .id(segment.id)
                .contentShape(Rectangle())
                .onTapGesture(count: 2) { onEdit(segment) }
                .onTapGesture { onSeek(segment.startTime) }
                .contextMenu {
                    Button("編輯文字") { onEdit(segment) }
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
                    }
                    if segment.hasOpenSuggestion, let onResolveSuggestion,
                        let suggested = segment.suggestedClusterId,
                        let cluster = clusters.first(where: { $0.id == suggested })
                    {
                        Divider()
                        Button("採用建議：\(label(cluster))") {
                            onResolveSuggestion(segment, true)
                        }
                        Button("維持目前語者") { onResolveSuggestion(segment, false) }
                    }
                }
            }
            .onChange(of: currentIndex) {
                guard isPlaying, let currentIndex else { return }
                withAnimation(.easeInOut(duration: 0.2)) {
                    proxy.scrollTo(segments[currentIndex].id, anchor: .center)
                }
            }
        }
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
                        .font(.system(size: 7))
                        .help("語者由人工指定，重跑辨識不會改動")
                }
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(
                SpeakerPalette.color(for: colorKey ?? speaker).opacity(0.18), in: Capsule()
            )
            .foregroundStyle(SpeakerPalette.color(for: colorKey ?? speaker))
            Text(text)
                .textSelection(.enabled)
            if hasSuggestion {
                Image(systemName: "questionmark.circle.fill")
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .help("系統建議改成其他語者——右鍵可採用或維持")
            }
            if isEdited {
                Image(systemName: "pencil")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .help("已人工編修")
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
    let onSave: (String?) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var text: String = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("編輯片段 \(TranscriptExporter.clockTime(segment.startTime))")
                .font(.headline)
            if segment.textProcessed != nil {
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
                Button("還原為未編修", role: .destructive) {
                    onSave(nil)
                    dismiss()
                }
                .disabled(segment.textEdited == nil)
                Spacer()
                Button("取消") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("儲存") {
                    onSave(text)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(text.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 480)
        .onAppear { text = segment.displayText }
    }
}
