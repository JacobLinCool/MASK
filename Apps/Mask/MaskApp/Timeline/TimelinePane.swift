import MaskData
import SwiftUI

/// 語者泳道的顯示模式。
/// 檔案切塊轉錄時每塊的 S0x 是獨立語者（塊間編號不通用），因此提供兩種視角。
enum SpeakerLaneMode: String, CaseIterable {
    /// 依標注：已指派同一人物的分段合併成一條泳道（人物持久色）。
    case annotated
    /// 原始：每（chunk, localLabel)一條泳道，忠實呈現轉錄輸出。
    case raw
}

/// 時間軸：波形＋語者泳道＋播放頭。點擊跳播、捏合縮放。
/// 幾何：內容寬 = duration × pointsPerSecond；zoom=0 表示「符合視寬」。
struct TimelinePane: View {
    let recording: RecordingRecord
    let segments: [SegmentRecord]
    let clusters: [SpeakerClusterRecord]
    /// personId → 人物持久配色（依標注模式的泳道色）
    let personColors: [String: Color]
    let laneMode: SpeakerLaneMode
    let playback: PlaybackModel

    @State private var pointsPerSecond: Double = 0  // 0 = fit width
    @State private var magnifyBase: Double?

    private let waveformHeight: CGFloat = 64

    private var peaks: PeaksData? {
        recording.peaksPath.flatMap { PeaksData(contentsOf: URL(fileURLWithPath: $0)) }
    }

    /// 泳道配置：每條泳道一個顏色＋每個 segment 的泳道索引（與 segments 對齊）。
    private struct LaneLayout {
        var colors: [Color] = []
        var assignment: [Int?] = []
        var count: Int { max(colors.count, 1) }
    }

    private var laneLayout: LaneLayout {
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
        for (index, key) in keys.enumerated() {
            laneIndex["\(key.chunk)|\(key.label)"] = index
            layout.colors.append(SpeakerPalette.color(for: key.label))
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
                }
            } else {
                laneOfCluster[cluster.id] = layout.colors.count
                layout.colors.append(SpeakerPalette.color(for: cluster.displayLabel))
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
                }
                assignment.append(orphanLane)
            }
        }
        layout.assignment = assignment
        return layout
    }

    /// 泳道多（原始模式的長錄音）時壓縮高度，總高有上限。
    private func laneHeight(laneCount: Int) -> CGFloat {
        max(6, min(14, 160 / CGFloat(max(laneCount, 1))))
    }

    var body: some View {
        let layout = laneLayout
        let laneHeight = laneHeight(laneCount: layout.count)
        let lanesHeight = laneHeight * CGFloat(layout.count)

        GeometryReader { geometry in
            let viewWidth = geometry.size.width
            let fitPPS = viewWidth / max(recording.durationSeconds, 1)
            let pps = pointsPerSecond > 0 ? pointsPerSecond : fitPPS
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

                        SpeakerLanesCanvas(
                            segments: segments,
                            laneAssignment: layout.assignment,
                            laneColors: layout.colors,
                            durationSeconds: recording.durationSeconds,
                            laneHeight: laneHeight
                        )
                        .frame(width: contentWidth, height: lanesHeight)
                    }

                    // 播放頭
                    Rectangle()
                        .fill(Color.red)
                        .frame(width: 1.5)
                        .frame(maxHeight: .infinity)
                        .offset(x: playback.currentTime * pps)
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
        .frame(height: waveformHeight + 2 + lanesHeight)
        .background(.quaternary.opacity(0.3))
        .clipShape(RoundedRectangle(cornerRadius: 6))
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
private struct SpeakerLanesCanvas: View {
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
