import Charts
import MaskCore
import MaskData
import SwiftUI

/// 統計面板：總覽卡片＋每人發言量長條圖＋collection 篩選。
struct StatsView: View {
    @Environment(AppModel.self) private var model

    @State private var overview: StatsOverview?
    @State private var personStats: [PersonStats] = []
    @State private var collections: [CollectionRecord] = []
    @State private var selectedCollectionId: String?

    var body: some View {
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

                if personStats.isEmpty {
                    ContentUnavailableView(
                        "尚無人物統計", systemImage: "chart.bar",
                        description: Text("指派語者給人物後這裡會出現發言統計"))
                        .frame(height: 200)
                } else {
                    personChart
                    personTable
                }
            }
            .padding(20)
        }
        .navigationTitle("統計")
        .task(id: selectedCollectionId) { await reload() }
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
    }

    private var personChart: some View {
        Chart(personStats, id: \.personId) { stats in
            BarMark(
                x: .value("分鐘", stats.seconds / 60),
                y: .value("人物", stats.name)
            )
            .foregroundStyle(by: .value("人物", stats.name))
            .annotation(position: .trailing) {
                Text(TranscriptExporter.clockTime(stats.seconds))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .chartLegend(.hidden)
        .chartXAxisLabel("發言分鐘")
        .frame(height: max(120, CGFloat(personStats.count) * 44))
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
                Divider()
            }
        }
        .foregroundStyle(.secondary)
    }

    private func reload() async {
        overview = try? await model.services.stats.overview()
        personStats =
            (try? await model.services.stats.personStats(
                collectionId: selectedCollectionId)) ?? []
        collections = (try? await model.services.collections.list()) ?? []
    }
}
