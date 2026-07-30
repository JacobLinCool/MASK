import Charts
import MilkTranscribeCore
import MilkTranscribeData
import SwiftUI

/// 人物聲紋顏色（colorHex 優先，否則以 id 穩定配色）。
func personDisplayColor(_ person: PersonRecord) -> Color {
    if let hex = person.colorHex, let color = Color(hex: hex) { return color }
    // hashValue 每次啟動隨機 seed，要跨啟動穩定必須用確定性 digest；& Int.max 保證非負。
    let digest = person.id.unicodeScalars.reduce(0) { ($0 &* 31 &+ Int($1.value)) & Int.max }
    return SpeakerPalette.colors[digest % SpeakerPalette.colors.count]
}

/// 聲紋空間：人物 embeddings 的 3D PCA 散點圖。
/// 半透明小球＝該人物全部視窗聲紋、實心球＝入選的聲紋樣本、立方體＝centroid（比對代表點）。
struct EmbeddingSpaceView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss

    @State private var selectedIds: Set<String> = []
    @State private var result: EmbeddingSpaceResult?
    @State private var pose: Chart3DPose = .default
    @State private var isLoading = false
    @State private var loadError: String?
    @State private var reloadAttempt = 0

    /// 選取集或重試次數任一改變，`.task(id:)` 就取消前一個查詢——避免舊查詢後到蓋掉新選取。
    private struct ReloadKey: Equatable {
        var selection: Set<String>
        var attempt: Int
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("聲紋空間")
                .font(.title3.bold())

            // 人物多選 chips
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(model.persons) { person in
                        let isOn = selectedIds.contains(person.id)
                        Button {
                            if isOn {
                                selectedIds.remove(person.id)
                            } else {
                                selectedIds.insert(person.id)
                            }
                        } label: {
                            HStack(spacing: 5) {
                                Circle()
                                    .fill(personDisplayColor(person))
                                    .frame(width: 8, height: 8)
                                Text(person.name)
                                    .font(.callout)
                                Text("\(person.voiceprintCount)")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 4)
                            .background(
                                isOn
                                    ? AnyShapeStyle(personDisplayColor(person).opacity(0.22))
                                    : AnyShapeStyle(.quaternary.opacity(0.4)),
                                in: Capsule()
                            )
                            .overlay(
                                Capsule().strokeBorder(
                                    isOn ? personDisplayColor(person) : .clear, lineWidth: 1)
                            )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(person.name)
                        .accessibilityValue(
                            isOn
                                ? "已選取，\(person.voiceprintCount) 個聲紋樣本"
                                : "未選取，\(person.voiceprintCount) 個聲紋樣本")
                    }
                }
            }

            if isLoading {
                Spacer()
                ProgressView("計算 PCA 投影中…")
                    .frame(maxWidth: .infinity)
                Spacer()
            } else if let loadError {
                Spacer()
                ContentUnavailableView {
                    Label("計算聲紋空間失敗", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(loadError)
                } actions: {
                    Button("重試") { reloadAttempt += 1 }
                }
                Spacer()
            } else if let result, !result.series.isEmpty {
                chart(result)

                HStack(spacing: 14) {
                    legendItem(opacity: 0.25, label: String(localized: "全部視窗聲紋"))
                    legendItem(opacity: 1.0, label: String(localized: "入選聲紋樣本"))
                    HStack(spacing: 4) {
                        Image(systemName: "cube.fill")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Text("centroid（比對代表點）")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if result.varianceExplained.count == 3 {
                        Text(
                            String(
                                format: String(localized: "PCA 三軸保留 %.0f%% 變異"),
                                result.varianceExplained.reduce(0, +) * 100)
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                }
            } else {
                Spacer()
                ContentUnavailableView(
                    "沒有可視覺化的聲紋",
                    systemImage: "move.3d",
                    description: Text(
                        selectedIds.isEmpty
                            ? "選擇至少一位人物" : "所選人物還沒有聲紋（先在錄音裡指派語者）"))
                Spacer()
            }

            HStack {
                Button("重設視角", systemImage: "arrow.counterclockwise") {
                    pose = .default
                }
                Spacer()
                Button("關閉") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                    .accessibilityLabel("關閉聲紋空間")
            }
        }
        .padding(16)
        .frame(minWidth: 640, idealWidth: 760, minHeight: 480, idealHeight: 580)
        .task {
            selectedIds = Set(model.persons.map(\.id))
        }
        .task(id: ReloadKey(selection: selectedIds, attempt: reloadAttempt)) {
            await reload()
        }
    }

    /// 攤平成單層序列：Chart3D 的 content builder 對巢狀 ForEach＋let 的支援不明，
    /// 且 2D 的 .symbolSize 在 3D 執行期語意未定義（會讓點消失）——一律不用。
    private struct PlotPoint: Identifiable {
        var id: String
        var point: EmbeddingSpacePoint
        var color: Color
    }

    private func plotPoints(_ result: EmbeddingSpaceResult) -> [PlotPoint] {
        result.series.flatMap { series in
            let color = seriesColor(series)
            return series.points.map {
                PlotPoint(id: "\(series.id)|\($0.id)", point: $0, color: color)
            }
        }
    }

    private func chart(_ result: EmbeddingSpaceResult) -> some View {
        Chart3D {
            ForEach(plotPoints(result)) { item in
                if item.point.kind == .centroid {
                    PointMark(
                        x: .value("PC1", item.point.x),
                        y: .value("PC2", item.point.y),
                        z: .value("PC3", item.point.z)
                    )
                    .foregroundStyle(item.color)
                    .symbol(.cube)
                } else {
                    // 預設 sphere、預設大小——保證渲染；視窗/入選只用透明度區分
                    PointMark(
                        x: .value("PC1", item.point.x),
                        y: .value("PC2", item.point.y),
                        z: .value("PC3", item.point.z)
                    )
                    .foregroundStyle(
                        item.color.opacity(item.point.kind == .voiceprint ? 1.0 : 0.35))
                }
            }
        }
        .chart3DPose($pose)
        .chart3DCameraProjection(.perspective)
        .chartXAxisLabel("PC1")
        .chartYAxisLabel("PC2")
        .chartZAxisLabel("PC3")
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .accessibilityLabel("3D 聲紋空間圖")
        .accessibilityValue(
            String(
                format: String(localized: "%lld 位人物，PCA 三軸保留 %.0f%% 變異"),
                result.series.count,
                result.varianceExplained.reduce(0, +) * 100))
        .accessibilityChildren {
            ForEach(result.series, id: \.id) { series in
                Text(seriesName(series))
                    .accessibilityValue(seriesAccessibilityValue(series))
            }
        }
    }

    private func seriesName(_ series: EmbeddingSpaceSeries) -> String {
        model.persons.first { $0.id == series.id }?.name ?? series.id
    }

    private func seriesAccessibilityValue(
        _ series: EmbeddingSpaceSeries
    ) -> String {
        let windowCount = series.points.count { $0.kind != .centroid }
        let selectedCount = series.points.count { $0.kind == .voiceprint }
        return String.localizedStringWithFormat(
            String(localized: "%lld 個聲紋視窗，其中 %lld 個入選為樣本"),
            windowCount, selectedCount)
    }

    private func seriesColor(_ series: EmbeddingSpaceSeries) -> Color {
        if let person = model.persons.first(where: { $0.id == series.id }) {
            return personDisplayColor(person)
        }
        if let hex = series.colorHex, let color = Color(hex: hex) { return color }
        return .gray
    }

    private func legendItem(opacity: Double, label: String) -> some View {
        HStack(spacing: 4) {
            Circle()
                .fill(.secondary.opacity(opacity))
                .frame(width: 8, height: 8)
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private func reload() async {
        guard !selectedIds.isEmpty else {
            loadError = nil
            // 首次載入完成前不塞空結果，否則首載 spinner（isLoading = result == nil）會失效
            if result != nil {
                result = EmbeddingSpaceResult(series: [], varianceExplained: [])
            }
            return
        }
        isLoading = result == nil  // 首次全畫面 spinner；之後切人保留舊圖直接換
        loadError = nil
        // 被取消時 spinner 歸接手的新查詢管，晚歸的舊查詢不能關掉它
        defer { if !Task.isCancelled { isLoading = false } }
        do {
            let space = try await model.services.embeddingSpace(
                personIds: Array(selectedIds))
            guard !Task.isCancelled else { return }  // 被取消＝已有更新的選取在跑，別蓋
            result = space
        } catch is CancellationError {
            // 較新的選取取消了這次查詢，不是錯誤
        } catch {
            guard !Task.isCancelled else { return }
            // 就地顯示錯誤與重試，不走全域 alert
            loadError = error.localizedDescription
        }
    }
}
