import MaskData
import SwiftUI

/// 時間軸：波形＋語者泳道＋播放頭。點擊跳播、捏合縮放。
/// 幾何：內容寬 = duration × pointsPerSecond；zoom=0 表示「符合視寬」。
struct TimelinePane: View {
    let recording: RecordingRecord
    let segments: [SegmentRecord]
    let playback: PlaybackModel

    @State private var pointsPerSecond: Double = 0  // 0 = fit width
    @State private var magnifyBase: Double?

    private let waveformHeight: CGFloat = 64
    private let laneHeight: CGFloat = 14

    private var peaks: PeaksData? {
        recording.peaksPath.flatMap { PeaksData(contentsOf: URL(fileURLWithPath: $0)) }
    }

    private var speakerLabels: [String] {
        var seen: [String] = []
        for segment in segments {
            if let label = segment.localSpeakerLabel, !seen.contains(label) {
                seen.append(label)
            }
        }
        return seen.sorted()
    }

    var body: some View {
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
                            speakerLabels: speakerLabels,
                            durationSeconds: recording.durationSeconds,
                            laneHeight: laneHeight
                        )
                        .frame(
                            width: contentWidth,
                            height: max(laneHeight * CGFloat(max(speakerLabels.count, 1)), laneHeight))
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
        .frame(height: waveformHeight + 2 + max(laneHeight * CGFloat(max(speakerLabels.count, 1)), laneHeight))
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

/// 語者泳道：每位語者一條，段落畫色塊。
private struct SpeakerLanesCanvas: View {
    let segments: [SegmentRecord]
    let speakerLabels: [String]
    let durationSeconds: Double
    let laneHeight: CGFloat

    var body: some View {
        Canvas { context, size in
            guard durationSeconds > 0 else { return }
            let scale = size.width / durationSeconds
            for segment in segments {
                guard let label = segment.localSpeakerLabel,
                    let lane = speakerLabels.firstIndex(of: label)
                else { continue }
                let rect = CGRect(
                    x: segment.startTime * scale,
                    y: CGFloat(lane) * laneHeight + 1,
                    width: max((segment.endTime - segment.startTime) * scale, 1),
                    height: laneHeight - 2
                )
                context.fill(
                    Path(roundedRect: rect, cornerRadius: 2),
                    with: .color(SpeakerPalette.color(for: label).opacity(0.75)))
            }
        }
    }
}

/// 語者顏色（與列表 chip 一致）。
enum SpeakerPalette {
    static let colors: [Color] = [.blue, .orange, .green, .purple, .pink, .teal, .indigo, .brown]

    static func color(for label: String?) -> Color {
        guard let label, let number = Int(label.dropFirst()) else { return .gray }
        return colors[(number - 1 + colors.count) % colors.count]
    }
}
