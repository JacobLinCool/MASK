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
    /// 最終彙整的串流文字（含 <think> 區塊）
    @State private var streamingText = ""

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
                    Text(progressText ?? String(localized: "生成中…"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 8)
                if !streamingText.isEmpty {
                    StreamingOutputView(text: streamingText)
                }
                Spacer(minLength: 0)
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
                    Text(current.engine)
                        .font(.caption2.bold())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(.quaternary, in: Capsule())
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
                    Button(
                        model.summaryProvider == .codex
                            ? String(localized: "使用 Codex 生成")
                            : String(localized: "生成")
                    ) {
                        Task { await generate() }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!model.canGenerateSummary)
                    Text(generationHint)
                        .font(.caption)
                        .foregroundStyle(.secondary)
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

    private var generationHint: String {
        switch model.summaryProvider {
        case .local:
            return String(localized: "本地模型深度生成（約 2–4 分鐘；首次會下載約 8.5GB）")
        case .codex:
            return String(localized: "開啟 Codex 並預填工作；請在 Codex 按下送出，進度會即時回到這裡")
        }
    }

    private func reload() async {
        let records = (try? await model.services.summaries.list(recordingId: recording.id)) ?? []
        summaries = Dictionary(uniqueKeysWithValues: records.map { ($0.template, $0) })

        // 抽屜重開／app 重啟後接上進行中的任務——避免看似沒在跑而重複按生成
        if !isGenerating,
            let active = await model.activeSummarizeJob(recordingId: recording.id)
        {
            if let template = SummaryTemplate(rawValue: active.payload ?? "") {
                selectedTemplate = template
            }
            isGenerating = true
            progressValue = active.progress
            progressText = String(localized: "生成中…")
            defer { isGenerating = false }
            await follow(jobId: active.id)
        }
    }

    private func generate() async {
        errorMessage = nil
        isGenerating = true
        progressValue = 0
        progressText = String(localized: "排隊中…")
        streamingText = ""
        defer { isGenerating = false }
        do {
            let jobId = try await model.generateSummary(
                recordingId: recording.id, template: selectedTemplate)
            await follow(jobId: jobId)
        } catch {
            errorMessage = (error as? LocalizedError)?.errorDescription ?? "\(error)"
        }
    }

    /// 跟隨任務事件到終態（訂閱後再確認一次終態，避免訂閱前就完成的競態）。
    private func follow(jobId: String) async {
        let stream = await model.services.events.subscribe()
        if let job = try? await model.services.jobs.fetch(id: jobId) {
            progressValue = job.progress
            if let stage = job.stage { progressText = stage }
            if job.state.isTerminal {
                if job.state == .failed { errorMessage = job.error }
                let records =
                    (try? await model.services.summaries.list(recordingId: recording.id)) ?? []
                summaries = Dictionary(uniqueKeysWithValues: records.map { ($0.template, $0) })
                return
            }
        }
        for await event in stream {
            guard event.jobId == jobId else { continue }
            switch event {
            case .progress(_, let fraction, let detail):
                progressValue = fraction
                if let detail { progressText = detail }
            case .summaryToken(_, let text):
                streamingText += text
            case .completed:
                let records =
                    (try? await model.services.summaries.list(recordingId: recording.id)) ?? []
                summaries = Dictionary(
                    uniqueKeysWithValues: records.map { ($0.template, $0) })
                streamingText = ""
                return
            case .failed(_, let message):
                errorMessage = message
                streamingText = ""
                return
            default:
                continue
            }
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

/// 生成中的串流輸出：<think> 思考區塊灰色顯示、答案部分即時渲染，自動捲到底。
private struct StreamingOutputView: View {
    let text: String

    // 兩種思考形態：完整 <think>…</think>，或隱式開頭（模板把 <think>
    // 放在 prompt 裡，輸出只出現 </think>——串流中段前無法分辨，
    // </think> 一到就整段回溯歸類為思考）。
    private var thinking: String? {
        if let end = text.range(of: "</think>") {
            var head = String(text[..<end.lowerBound])
            if let start = head.range(of: "<think>") {
                head = String(head[start.upperBound...])
            }
            let trimmed = head.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        if let start = text.range(of: "<think>") {
            return String(text[start.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return nil
    }

    private var answer: String {
        if let end = text.range(of: "</think>") {
            return String(text[end.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return text.contains("<think>")
            ? "" : text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    if let thinking, !thinking.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Label("思考中", systemImage: "brain")
                                .font(.caption.bold())
                                .foregroundStyle(.secondary)
                            Text(thinking)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .textSelection(.enabled)
                        }
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
                    }
                    if !answer.isEmpty {
                        SimpleMarkdownView(text: answer)
                    }
                    Color.clear.frame(height: 1).id("bottom")
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .onChange(of: text.count) {
                proxy.scrollTo("bottom", anchor: .bottom)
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
