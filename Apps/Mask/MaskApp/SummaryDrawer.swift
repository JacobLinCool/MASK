import AppKit
import MaskCore
import MaskData
import SwiftUI

/// 右側摘要抽屜：選模板 → 按需生成 → 快取顯示；逐字稿改過會標「已過期」。
struct SummaryDrawer: View {
    @Environment(AppModel.self) private var model
    let recording: RecordingRecord
    /// 目前逐字稿指紋（由 detail 視圖計算傳入）
    let currentFingerprint: String?

    @State private var selectedTemplate: SummaryTemplate = .tldr
    @State private var summaries: [String: SummaryRecord] = [:]
    @State private var isGenerating = false
    @State private var progressValue = 0.0
    @State private var progressText: String?
    @State private var errorMessage: String?

    private var current: SummaryRecord? { summaries[selectedTemplate.rawValue] }
    private var isStale: Bool {
        guard let current, let currentFingerprint else { return false }
        return current.transcriptFingerprint != currentFingerprint
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Picker("模板", selection: $selectedTemplate) {
                ForEach(SummaryTemplate.allCases) { template in
                    Text(template.displayName).tag(template)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            Text(selectedTemplate.detail)
                .font(.caption)
                .foregroundStyle(.secondary)

            if isGenerating {
                VStack(alignment: .leading, spacing: 6) {
                    ProgressView(value: progressValue)
                    Text(progressText ?? "生成中…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 8)
            } else if let current {
                HStack(spacing: 8) {
                    if isStale {
                        Label("逐字稿已更新，內容可能過期", systemImage: "exclamationmark.triangle")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    } else {
                        Text(current.createdAt, style: .relative)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        copyToClipboard(current.content)
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                    .help("複製 Markdown")
                    Button {
                        exportMarkdown(current)
                    } label: {
                        Image(systemName: "square.and.arrow.up")
                    }
                    .help("匯出 .md")
                    Button {
                        Task { await generate() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .help("重新生成")
                }
                .buttonStyle(.borderless)

                Divider()

                ScrollView {
                    SimpleMarkdownView(text: current.content)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.bottom, 12)
                }
            } else {
                Spacer()
                VStack(spacing: 10) {
                    Image(systemName: "sparkles.rectangle.stack")
                        .font(.system(size: 32))
                        .foregroundStyle(.secondary)
                    Text("還沒有「\(selectedTemplate.displayName)」")
                        .foregroundStyle(.secondary)
                    Button("生成") {
                        Task { await generate() }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!FoundationModelStep.isAvailable)
                    if !FoundationModelStep.isAvailable {
                        Text("需要啟用 Apple Intelligence")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity)
                Spacer()
            }

            if let errorMessage {
                Text(errorMessage)
                    .font(.caption)
                    .foregroundStyle(.red)
            }
        }
        .padding(12)
        .task { await reload() }
    }

    private func reload() async {
        let records = (try? await model.services.summaries.list(recordingId: recording.id)) ?? []
        summaries = Dictionary(uniqueKeysWithValues: records.map { ($0.template, $0) })
    }

    private func generate() async {
        errorMessage = nil
        isGenerating = true
        progressValue = 0
        progressText = "排隊中…"
        defer { isGenerating = false }
        do {
            let stream = await model.services.events.subscribe()
            let jobId = try await model.services.orchestrator.enqueueSummarize(
                recordingId: recording.id, template: selectedTemplate)
            for await event in stream {
                guard event.jobId == jobId else { continue }
                switch event {
                case .progress(_, let fraction, let detail):
                    progressValue = fraction
                    if let detail { progressText = detail }
                case .completed:
                    await reload()
                    return
                case .failed(_, let message):
                    errorMessage = message
                    return
                default:
                    continue
                }
            }
        } catch {
            errorMessage = (error as? LocalizedError)?.errorDescription ?? "\(error)"
        }
    }

    private func copyToClipboard(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    private func exportMarkdown(_ record: SummaryRecord) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue =
            "\(recording.title)-\(selectedTemplate.displayName).md"
        panel.begin { response in
            if response == .OK, let url = panel.url {
                try? Data(record.content.utf8).write(to: url)
            }
        }
    }
}

/// 極簡 Markdown 渲染：標題／條列／checkbox／行內樣式。
struct SimpleMarkdownView: View {
    let text: String

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(Array(text.split(separator: "\n", omittingEmptySubsequences: false).enumerated()),
                id: \.offset
            ) { _, rawLine in
                let line = String(rawLine)
                if line.hasPrefix("## ") {
                    Text(String(line.dropFirst(3)))
                        .font(.headline)
                        .padding(.top, 6)
                } else if line.hasPrefix("# ") {
                    Text(String(line.dropFirst(2)))
                        .font(.title3.bold())
                        .padding(.top, 6)
                } else if line.hasPrefix("- [ ] ") || line.hasPrefix("- [x] ") {
                    HStack(alignment: .top, spacing: 6) {
                        Image(
                            systemName: line.hasPrefix("- [x] ") ? "checkmark.square" : "square"
                        )
                        .foregroundStyle(.secondary)
                        .padding(.top, 2)
                        inlineText(String(line.dropFirst(6)))
                    }
                } else if line.hasPrefix("- ") {
                    HStack(alignment: .top, spacing: 6) {
                        Text("•").foregroundStyle(.secondary)
                        inlineText(String(line.dropFirst(2)))
                    }
                } else if !line.isEmpty {
                    inlineText(line)
                }
            }
        }
        .textSelection(.enabled)
    }

    private func inlineText(_ line: String) -> Text {
        if let attributed = try? AttributedString(markdown: line) {
            return Text(attributed)
        }
        return Text(line)
    }
}
