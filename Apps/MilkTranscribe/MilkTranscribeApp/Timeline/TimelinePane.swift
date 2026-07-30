import MilkTranscribeData
import SwiftUI

/// 語者泳道的顯示模式。
/// 檔案切塊轉錄時每塊的 S0x 是獨立語者（塊間編號不通用），因此提供兩種視角。
enum SpeakerLaneMode: String, CaseIterable {
    /// 依標注：已指派同一人物的分段合併成一條泳道（人物持久色）。
    case annotated
    /// 原始：每（chunk, localLabel)一條泳道，忠實呈現轉錄輸出。
    case raw
}

/// 時間軸：波形＋語者泳道＋播放頭。點擊跳播；捏合、⌘＋／⌘− 或右下角按鈕縮放。
/// 幾何：內容寬 = duration × pointsPerSecond；zoom=0 表示「符合視寬」。
struct TimelinePane: View {
    let recording: RecordingRecord
    let segments: [SegmentRecord]
    let clusters: [SpeakerClusterRecord]
    /// personId → 人物持久配色（依標注模式的泳道色）
    let personColors: [String: Color]
    let laneMode: SpeakerLaneMode
    let playback: PlaybackModel
    let peaks: PeaksData?

    @State private var pointsPerSecond: Double = 0  // 0 = fit width
    @State private var magnifyBase: Double?
    /// 泳道配置的快取。**不可以做成 computed property**——它會在每次 body 更新時
    /// 重建整組 dictionary 與顏色陣列，而播放中 body 每 33ms 就更新一次。
    @State private var layout = LaneLayout()
    /// 面板寬度的鏡像：縮放按鈕掛在 GeometryReader 外層（accessibilityHidden 之後），
    /// 但 fit 縮放底線需要視寬才能算。
    @State private var paneWidth: CGFloat = 0
    /// 滑鼠目前懸停的泳道索引（nil＝不在泳道上）。
    @State private var hoveredLane: Int?

    private let waveformHeight: CGFloat = 64
    /// 泳道區可見高度上限：超過改為泳道區內部垂直捲動，
    /// 面板不會把播放列與逐字稿推出視窗外。
    private let maxLanesVisibleHeight: CGFloat = 160

    /// 泳道配置：每條泳道一個顏色＋名稱＋每個 segment 的泳道索引（與 segments 對齊）。
    fileprivate struct LaneLayout: Equatable {
        var colors: [Color] = []
        var names: [String] = []
        var assignment: [Int?] = []
        var count: Int { max(colors.count, 1) }
    }

    /// 只有這些輸入變了才需要重算泳道。刻意不含 `playback` 與縮放。
    private struct LayoutInputs: Equatable {
        var mode: SpeakerLaneMode
        var segments: [SegmentRecord]
        var clusters: [SpeakerClusterRecord]
        var personColors: [String: Color]
    }

    private var layoutInputs: LayoutInputs {
        LayoutInputs(
            mode: laneMode, segments: segments, clusters: clusters,
            personColors: personColors)
    }

    private func computeLayout() -> LaneLayout {
        switch laneMode {
        case .raw: rawLayout
        case .annotated: annotatedLayout
        }
    }

    /// 原始模式：一（chunk, label）一條，chunk 升冪排列（時間順序、樓梯狀）。
    private var rawLayout: LaneLayout {
        var layout = LaneLayout()
        var keys: [(chunk: Int, label: String)] = []
        var seen = Set<String>()
        for segment in segments {
            guard let label = segment.localSpeakerLabel else { continue }
            if seen.insert("\(segment.chunkIndex)|\(label)").inserted {
                keys.append((segment.chunkIndex, label))
            }
        }
        keys.sort { ($0.chunk, $0.label) < ($1.chunk, $1.label) }
        var laneIndex: [String: Int] = [:]
        // 塊間編號不通用：多塊時名稱帶塊序（與 cluster displayLabel 的「S01·2」同形）
        let multiChunk = Set(keys.map { $0.chunk }).count > 1
        for (index, key) in keys.enumerated() {
            laneIndex["\(key.chunk)|\(key.label)"] = index
            layout.colors.append(SpeakerPalette.color(for: key.label))
            layout.names.append(multiChunk ? "\(key.label)·\(key.chunk + 1)" : key.label)
        }
        layout.assignment = segments.map { segment in
            segment.localSpeakerLabel.flatMap { laneIndex["\(segment.chunkIndex)|\($0)"] }
        }
        return layout
    }

    /// 依標注模式：同一人物（manual/auto）的 cluster 共用一條泳道，
    /// 未指派與 suggested cluster 各自一條；沒掛 cluster 的殘段集中到灰色泳道。
    private var annotatedLayout: LaneLayout {
        var layout = LaneLayout()
        var laneOfCluster: [String: Int] = [:]
        var laneOfPerson: [String: Int] = [:]
        for cluster in clusters {  // 已按 totalSeconds 降冪
            if let personId = cluster.personId, cluster.assignmentMethod != .suggested {
                if let lane = laneOfPerson[personId] {
                    laneOfCluster[cluster.id] = lane
                } else {
                    let lane = layout.colors.count
                    laneOfPerson[personId] = lane
                    laneOfCluster[cluster.id] = lane
                    layout.colors.append(
                        personColors[personId]
                            ?? SpeakerPalette.color(for: cluster.displayLabel))
                    // 人物名不在本 view 的輸入內；用時長最長 cluster 的
                    // effectiveLabel（人工改名優先），與語者面板的 fallback 一致。
                    layout.names.append(cluster.effectiveLabel)
                }
            } else {
                laneOfCluster[cluster.id] = layout.colors.count
                layout.colors.append(SpeakerPalette.color(for: cluster.displayLabel))
                layout.names.append(cluster.effectiveLabel)
            }
        }
        var orphanLane: Int?
        var assignment: [Int?] = []
        for segment in segments {
            guard segment.localSpeakerLabel != nil else {
                assignment.append(nil)
                continue
            }
            if let clusterId = segment.clusterId, let lane = laneOfCluster[clusterId] {
                assignment.append(lane)
            } else {
                if orphanLane == nil {
                    orphanLane = layout.colors.count
                    layout.colors.append(.gray)
                    layout.names.append(String(localized: "未歸屬"))
                }
                assignment.append(orphanLane)
            }
        }
        layout.assignment = assignment
        return layout
    }

    /// 泳道多（原始模式的長錄音）時壓縮高度。6pt 底線保住可讀性，所以總高
    /// **沒有**上限——可見高度的封頂由 body 的 `maxLanesVisibleHeight`＋垂直捲動負責。
    private func laneHeight(laneCount: Int) -> CGFloat {
        max(6, min(14, maxLanesVisibleHeight / CGFloat(max(laneCount, 1))))
    }

    var body: some View {
        let laneHeight = laneHeight(laneCount: layout.count)
        let lanesHeight = laneHeight * CGFloat(layout.count)
        // 泳道總高超過上限時內部垂直捲動：面板高度封頂，
        // 播放列（含泳道模式切換器）與逐字稿永遠留在畫面內。
        let lanesVisibleHeight = min(lanesHeight, maxLanesVisibleHeight)

        GeometryReader { geometry in
            let viewWidth = geometry.size.width
            let fitPPS = viewWidth / max(recording.durationSeconds, 1)
            // 夾回 fit 底線：@State 的縮放值在視窗變寬後可能小於新的 fitPPS，
            // 不夾的話畫布依 contentWidth＝viewWidth 的比例縮放、播放頭與
            // 點擊跳播卻仍用舊值，位置會彼此脫鉤。
            let pps = max(pointsPerSecond > 0 ? pointsPerSecond : fitPPS, fitPPS)
            let contentWidth = max(viewWidth, recording.durationSeconds * pps)

            ScrollView(.horizontal, showsIndicators: true) {
                ZStack(alignment: .topLeading) {
                    VStack(spacing: 2) {
                        WaveformCanvas(
                            peaks: peaks,
                            durationSeconds: recording.durationSeconds,
                            height: waveformHeight
                        )
                        .frame(width: contentWidth, height: waveformHeight)

                        ScrollView(.vertical, showsIndicators: true) {
                            SpeakerLanesCanvas(
                                segments: segments,
                                laneAssignment: layout.assignment,
                                laneColors: layout.colors,
                                durationSeconds: recording.durationSeconds,
                                laneHeight: laneHeight
                            )
                            .equatable()
                            .frame(width: contentWidth, height: lanesHeight)
                            // 掛在捲動內容上：座標永遠是泳道內容座標，
                            // 垂直捲動後 y → 泳道索引的換算仍正確。
                            .onContinuousHover { phase in
                                switch phase {
                                case .active(let location):
                                    let lane = Int(location.y / laneHeight)
                                    hoveredLane =
                                        layout.names.indices.contains(lane) ? lane : nil
                                case .ended:
                                    hoveredLane = nil
                                }
                            }
                        }
                        .frame(width: contentWidth, height: lanesVisibleHeight)
                    }

                    // 播放頭獨立成子視圖：它是唯一需要每 33ms 更新的東西，
                    // 留在這一層會讓整個 Canvas 跟著每幀重繪。
                    // 它掛在垂直捲動之外，因此涵蓋的是可見面板高度。
                    PlayheadOverlay(playback: playback, pointsPerSecond: pps)
                }
                .frame(width: contentWidth)
                .contentShape(Rectangle())
                .onTapGesture { location in
                    playback.seek(to: location.x / pps)
                }
            }
            .gesture(
                MagnifyGesture()
                    .onChanged { value in
                        if magnifyBase == nil { magnifyBase = pps }
                        if let base = magnifyBase {
                            pointsPerSecond = min(
                                200, max(fitPPS, base * value.magnification))
                        }
                    }
                    .onEnded { _ in magnifyBase = nil }
            )
        }
        .onGeometryChange(for: CGFloat.self) { proxy in
            proxy.size.width
        } action: { width in
            paneWidth = width
        }
        .frame(height: waveformHeight + 2 + lanesVisibleHeight)
        .background(.quaternary.opacity(0.3))
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay(alignment: .topLeading) { laneLabels(laneHeight: laneHeight) }
        .overlay(alignment: .topTrailing) { hoveredLaneName }
        // 波形與泳道是視覺總覽；可操作的等價入口由播放列的 Slider 提供，
        // 避免 VoiceOver 停在一個只能用點擊／捏合、卻沒有可執行動作的 Canvas。
        .accessibilityHidden(true)
        // 縮放按鈕在 accessibilityHidden **之後**掛上：它們是可操作控制項，
        // 必須留在輔助技術看得到的地方。
        .overlay(alignment: .bottomTrailing) { zoomControls }
        .task(id: layoutInputs) { layout = computeLayout() }
    }

    /// 泳道文字標籤：顏色之外的第二個身分線索（8 色循環會撞色，色弱使用者
    /// 也分不出相近色）。固定在面板左緣、不隨橫向縮放捲動跑掉；只在
    /// laneHeight ≥ 9 時畫——此時泳道總高必 ≤ 可見上限，不會有垂直捲動，
    /// 固定位置不會與內容脫節。
    @ViewBuilder
    private func laneLabels(laneHeight: CGFloat) -> some View {
        if laneHeight >= 9, !layout.names.isEmpty {
            VStack(alignment: .leading, spacing: 0) {
                ForEach(layout.names.indices, id: \.self) { index in
                    Text(layout.names[index])
                        .font(.system(size: min(laneHeight - 2, 9)))
                        .lineLimit(1)
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 3)
                        .background(.background.opacity(0.6), in: Capsule())
                        .frame(height: laneHeight, alignment: .leading)
                }
            }
            .padding(.leading, 3)
            .offset(y: waveformHeight + 2)
            .allowsHitTesting(false)
        }
    }

    /// 懸停泳道的名稱：泳道太密畫不下標籤時（laneHeight < 9）唯一的辨識途徑。
    @ViewBuilder
    private var hoveredLaneName: some View {
        if let lane = hoveredLane, layout.names.indices.contains(lane) {
            HStack(spacing: 4) {
                Circle()
                    .fill(layout.colors[lane])
                    .frame(width: 7, height: 7)
                Text(layout.names[lane])
                    .font(.caption2)
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(.thinMaterial, in: Capsule())
            .padding(6)
            .allowsHitTesting(false)
        }
    }

    /// fit 縮放底線（按鈕與捏合共用的下限）；視寬還沒量到時回 0。
    private var fitPointsPerSecond: Double {
        paneWidth > 0 ? paneWidth / max(recording.durationSeconds, 1) : 0
    }

    /// 縮放的非手勢入口：手勢不可以是唯一途徑（滑鼠與鍵盤使用者也要能縮放），
    /// 與捏合共用同一套 min(200, max(fitPPS, …)) 夾限。
    private var zoomControls: some View {
        HStack(spacing: 0) {
            Button {
                zoom(by: 1 / 1.5)
            } label: {
                Image(systemName: "minus.magnifyingglass")
            }
            .keyboardShortcut("-", modifiers: .command)
            .accessibilityLabel("縮小時間軸")
            .disabled(pointsPerSecond <= fitPointsPerSecond)

            Button {
                zoom(by: 1.5)
            } label: {
                Image(systemName: "plus.magnifyingglass")
            }
            // 「=」鍵＝不按 shift 的「+」，macOS 放大快捷鍵的慣例綁法
            .keyboardShortcut("=", modifiers: .command)
            .accessibilityLabel("放大時間軸")
            .disabled(
                fitPointsPerSecond <= 0
                    || max(pointsPerSecond, fitPointsPerSecond) >= 200)
        }
        .buttonStyle(.borderless)
        .controlSize(.small)
        .padding(2)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 5))
        .padding(6)
        .help("縮放時間軸（觸控板捏合，或 ⌘＋／⌘−）")
    }

    private func zoom(by factor: Double) {
        let fitPPS = fitPointsPerSecond
        guard fitPPS > 0 else { return }
        let current = max(pointsPerSecond > 0 ? pointsPerSecond : fitPPS, fitPPS)
        let next = min(200, max(fitPPS, current * factor))
        // 縮回貼齊視寬時存 0，維持「0 = fit width」語義：視窗之後改變大小仍自動貼齊
        pointsPerSecond = next <= fitPPS ? 0 : next
    }
}

/// 播放頭。只讀 `playback.currentTime`，所以每幀只重畫這一條線。
private struct PlayheadOverlay: View {
    let playback: PlaybackModel
    let pointsPerSecond: Double

    var body: some View {
        Rectangle()
            .fill(Color.red)
            .frame(width: 1.5)
            .frame(maxHeight: .infinity)
            .offset(x: playback.currentTime * pointsPerSecond)
    }
}

/// 波形：把 peaks buckets 聚合到每 2pt 一條 min/max 直線。
private struct WaveformCanvas: View {
    let peaks: PeaksData?
    let durationSeconds: Double
    let height: CGFloat

    var body: some View {
        Canvas { context, size in
            guard let peaks, durationSeconds > 0, size.width > 0 else { return }
            let midY = size.height / 2
            let step: CGFloat = 2
            let bucketsPerPoint = durationSeconds / PeaksData.secondsPerBucket / size.width

            var path = Path()
            var x: CGFloat = 0
            while x < size.width {
                let startBucket = Int(Double(x) * bucketsPerPoint)
                let endBucket = Int(Double(x + step) * bucketsPerPoint)
                let (minValue, maxValue) = peaks.aggregate(from: startBucket, to: endBucket)
                let topY = midY - CGFloat(maxValue) * midY
                let bottomY = midY - CGFloat(minValue) * midY
                path.move(to: CGPoint(x: x, y: topY))
                path.addLine(to: CGPoint(x: x, y: max(bottomY, topY + 1)))
                x += step
            }
            context.stroke(path, with: .color(.secondary), lineWidth: 1.2)
        }
    }
}

/// 語者泳道：依預先算好的 lane 指派畫色塊。
///
/// 刻意 conform `Equatable`：泳道內容與播放位置無關，
/// 讓 SwiftUI 在輸入沒變時直接跳過整個 Canvas 的重繪。
private struct SpeakerLanesCanvas: View, Equatable {
    let segments: [SegmentRecord]
    let laneAssignment: [Int?]
    let laneColors: [Color]
    let durationSeconds: Double
    let laneHeight: CGFloat

    var body: some View {
        Canvas { context, size in
            guard durationSeconds > 0 else { return }
            let scale = size.width / durationSeconds
            for (index, segment) in segments.enumerated() {
                guard index < laneAssignment.count, let lane = laneAssignment[index],
                    lane < laneColors.count
                else { continue }
                let rect = CGRect(
                    x: segment.startTime * scale,
                    y: CGFloat(lane) * laneHeight + 1,
                    width: max((segment.endTime - segment.startTime) * scale, 1),
                    height: max(laneHeight - 2, 1)
                )
                context.fill(
                    Path(roundedRect: rect, cornerRadius: 2),
                    with: .color(laneColors[lane].opacity(0.75)))
            }
        }
    }
}

/// 語者顏色（與列表 chip 一致）。標籤可能帶塊序後綴（S01·2），取 S 後的數字配色。
enum SpeakerPalette {
    static let colors: [Color] = [.blue, .orange, .green, .purple, .pink, .teal, .indigo, .brown]

    static func color(for label: String?) -> Color {
        guard let label else { return .gray }
        let digits = label.dropFirst().prefix(while: \.isNumber)
        guard let number = Int(digits) else { return .gray }
        return colors[(number - 1 + colors.count) % colors.count]
    }
}
