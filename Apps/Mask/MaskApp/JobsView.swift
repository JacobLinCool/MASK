import MaskData
import SwiftUI

/// 任務中心：所有 job（含外部 agent 透過 API 提交的）的狀態總覽。
struct JobsView: View {
    @Environment(AppModel.self) private var model
    @State private var jobs: [JobRecord] = []

    var body: some View {
        Group {
            if jobs.isEmpty {
                ContentUnavailableView("尚無任務", systemImage: "list.bullet.rectangle")
            } else {
                List(jobs) { job in
                    HStack(spacing: 10) {
                        stateIcon(job.state)
                            .frame(width: 20)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(kindLabel(job.kind))
                                    .font(.callout)
                                if let recordingId = job.recordingId,
                                    let recording = model.recordings.first(where: {
                                        $0.id == recordingId
                                    })
                                {
                                    Text(recording.title)
                                        .font(.callout)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                            }
                            HStack(spacing: 6) {
                                Text(job.createdAt, style: .relative)
                                if let error = job.error {
                                    Text(error)
                                        .foregroundStyle(.red)
                                        .lineLimit(1)
                                }
                            }
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if !job.state.isTerminal {
                            if let progress = model.activeJobs[job.id] {
                                ProgressView(value: progress.fraction)
                                    .frame(width: 100)
                            }
                            if job.state == .queued {
                                Button("取消") {
                                    Task {
                                        _ = try? await model.services.orchestrator
                                            .cancelQueued(jobId: job.id)
                                        await reload()
                                    }
                                }
                                .controlSize(.small)
                            }
                        } else {
                            Text(stateLabel(job.state))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 2)
                }
            }
        }
        .navigationTitle("任務")
        .toolbar {
            if jobs.contains(where: { $0.state.isTerminal }) {
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        Task {
                            _ = try? await model.services.jobs.deleteFinished()
                            await reload()
                        }
                    } label: {
                        Label("清除已完成", systemImage: "trash")
                    }
                    .help("清除所有已完成、失敗與取消的任務")
                }
            }
        }
        .task { await reload() }
        .onChange(of: model.activeJobs.count) {
            Task { await reload() }
        }
    }

    private func reload() async {
        jobs = (try? await model.services.jobs.list()) ?? []
    }

    private func kindLabel(_ kind: JobRecord.Kind) -> String {
        switch kind {
        case .transcribeFile: return String(localized: "轉錄")
        case .retranscribe: return String(localized: "重新轉錄")
        case .identify: return String(localized: "語者辨識")
        case .postprocess: return String(localized: "後處理")
        case .export: return String(localized: "匯出")
        case .summarize: return String(localized: "摘要")
        }
    }

    private func stateLabel(_ state: JobRecord.State) -> String {
        switch state {
        case .done: return String(localized: "完成")
        case .failed: return String(localized: "失敗")
        case .canceled: return String(localized: "已取消")
        default: return state.rawValue
        }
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
