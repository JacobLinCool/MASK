import Charts
import MilkTranscribeCore
import MilkTranscribeData
import SwiftUI

/// 統計面板：總覽卡片＋每人發言量長條圖＋collection 篩選。
struct StatsView: View {
    @Environment(AppModel.self) private var model

    @State private var overview: StatsOverview?
    @State private var personStats: [PersonStats] = []
    @State private var collections: [CollectionRecord] = []
    @State private var selectedCollectionId: String?
    @State private var isLoading = true
    @State private var loadError: String?
    @State private var reloadAttempt = 0

    /// 場景選擇或重試次數任一改變，`.task(id:)` 就取消前一次載入重跑。
    private struct ReloadKey: Equatable {
        var collectionId: String?
        var attempt: Int
    }

    var body: some View {
        Group {
            if isLoading {
                ProgressView("載入統計中…")
                    .controlSize(.large)
            } else if let loadError, overview == nil {
                // 首次載入失敗：就地顯示錯誤與重試，不偽裝成空狀態
                ContentUnavailableView {
                    Label("統計載入失敗", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(loadError)
                } actions: {
                    Button("重試") { reloadAttempt += 1 }
                }
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        if let overview {
                            overviewCards(overview)
                        }

                        HStack {
                            Text("每人發言量")
                                .font(.headline)
                            Spacer()
                            Picker("場景", selection: $selectedCollectionId) {
                                Text("全部").tag(String?.none)
                                ForEach(collections) { collection in
                                    Text(collection.name).tag(String?.some(collection.id))
                                }
                            }
                            .frame(maxWidth: 220)
                        }

                        if loadError != nil {
                            // 換場景載入失敗：畫面上還是前一次的資料，必須標出來
                            HStack(spacing: 8) {
                                Label(
                                    "統計載入失敗，顯示的是先前的資料",
                                    systemImage: "exclamationmark.triangle"
                                )
                                .foregroundStyle(.orange)
                                Button("重試") { reloadAttempt += 1 }
                                    .controlSize(.small)
                            }
                            .font(.callout)
                        }

                        if personStats.isEmpty {
                            if loadError == nil {
                                ContentUnavailableView(
                                    "尚無人物統計", systemImage: "chart.bar",
                                    description: Text("指派語者給人物後這裡會出現發言統計"))
                                    .frame(height: 200)
                            }
                        } else {
                            personChart
                            personTable
                        }
                    }
                    .padding(20)
                }
            }
        }
        .navigationTitle("統計")
        .task(id: ReloadKey(collectionId: selectedCollectionId, attempt: reloadAttempt)) {
            await reload()
        }
    }

    private func overviewCards(_ overview: StatsOverview) -> some View {
        HStack(spacing: 12) {
            statCard(
                String(localized: "轉錄總時長"),
                TranscriptExporter.clockTime(overview.totalDurationSeconds),
                systemImage: "clock")
            statCard(
                String(localized: "總字數"), "\(overview.totalCharCount)",
                systemImage: "character.cursor.ibeam")
            statCard(
                String(localized: "錄音數"), "\(overview.recordingCount)", systemImage: "waveform")
            statCard(
                String(localized: "人物數"), "\(overview.personCount)", systemImage: "person.2")
        }
    }

    private func statCard(_ title: String, _ value: String, systemImage: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(title, systemImage: systemImage)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.title2.bold().monospacedDigit())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityValue(value)
    }

    private var personChart: some View {
        Chart(personStats, id: \.personId) { stats in
            BarMark(
                x: .value("分鐘", stats.seconds / 60),
                y: .value("人物", stats.name)
            )
            .foregroundStyle(personColor(stats.personId))
            .accessibilityLabel(stats.name)
            .accessibilityValue(
                String(
                    format: String(localized: "發言時間 %@"),
                    TranscriptExporter.clockTime(stats.seconds)))
            .annotation(position: .trailing) {
                Text(TranscriptExporter.clockTime(stats.seconds))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .chartLegend(.hidden)
        .chartXAxisLabel("發言分鐘")
        .accessibilityLabel("每人發言量長條圖")
        .frame(height: max(120, CGFloat(personStats.count) * 44))
    }

    /// 與其他面板同一套人物配色（使用者的 colorHex 優先），不用 Charts 預設調色盤。
    private func personColor(_ personId: String) -> Color {
        model.persons.first { $0.id == personId }.map(personDisplayColor) ?? .gray
    }

    private var personTable: some View {
        VStack(spacing: 0) {
            ForEach(personStats, id: \.personId) { stats in
                HStack {
                    Text(stats.name)
                    Spacer()
                    Text(TranscriptExporter.clockTime(stats.seconds))
                        .monospacedDigit()
                        .frame(width: 80, alignment: .trailing)
                    Text("\(stats.charCount) 字")
                        .monospacedDigit()
                        .frame(width: 90, alignment: .trailing)
                    Text("\(stats.recordingCount) 錄音")
                        .frame(width: 70, alignment: .trailing)
                }
                .font(.callout)
                .padding(.vertical, 6)
                .accessibilityElement(children: .combine)
                Divider()
            }
        }
        .foregroundStyle(.secondary)
    }

    private func reload() async {
        isLoading = overview == nil
        loadError = nil
        // 被取消時 spinner 歸接手的新載入管，晚歸的舊載入不能關掉它
        defer { if !Task.isCancelled { isLoading = false } }
        // 長條圖配色要查 model.persons（colorHex 優先）；冷啟直接進統計頁時可能還沒載
        await model.reloadPersons()
        do {
            async let loadedOverview = model.services.statsOverview()
            async let loadedPersonStats = model.services.personStats(
                collectionId: selectedCollectionId)
            async let loadedCollections = model.services.listCollections()
            let (newOverview, newPersonStats, newCollections) = try await (
                loadedOverview, loadedPersonStats, loadedCollections
            )
            guard !Task.isCancelled else { return }  // 被取消＝已有更新的載入在跑，別蓋
            overview = newOverview
            personStats = newPersonStats
            collections = newCollections
        } catch is CancellationError {
            // 切換場景取消了前一次載入，不是錯誤
        } catch {
            guard !Task.isCancelled else { return }
            // 就地顯示錯誤與重試，不走全域 alert
            loadError = error.localizedDescription
        }
    }
}
