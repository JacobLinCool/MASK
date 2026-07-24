import SwiftUI

/// 首次啟動的快速設定。收集使用者的名字與別稱 → 建立「我」這個人物，
/// 這些字會成為每段錄音預設的 hotword，讓模型第一次就把名字拼對。
/// 最後引導錄一段自我介紹，讓使用者立刻看到效果。
struct OnboardingView: View {
    @Environment(AppModel.self) private var model

    private enum Step { case profile, nudge }
    @State private var step: Step = .profile
    @State private var name = ""
    @State private var aliases: [String] = [""]
    @State private var working = false

    var body: some View {
        VStack(spacing: 0) {
            switch step {
            case .profile: profileStep
            case .nudge: nudgeStep
            }
        }
        .frame(width: 480)
        .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: Step 1 — 名字與別稱

    private var profileStep: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 8) {
                Image(systemName: "waveform.badge.mic")
                    .font(.system(size: 34))
                    .foregroundStyle(.tint)
                Text("歡迎使用 MASK")
                    .font(.title.bold())
                Text(
                    "MASK 在本機把錄音轉成逐字稿並辨識語者。先告訴我們你的名字和別人怎麼稱呼你——這些會成為辨識提示（hotword），讓模型一開始就把你的名字拼對。"
                )
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("你的名字")
                    .font(.headline)
                TextField("例如：林浩前", text: $name)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(advanceIfPossible)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("別人可能怎麼稱呼你")
                    .font(.headline)
                Text("別稱、綽號、英文名——這些較難拼的字最能看出效果")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                ForEach(aliases.indices, id: \.self) { index in
                    HStack(spacing: 6) {
                        TextField("別稱（可留空）", text: $aliases[index])
                            .textFieldStyle(.roundedBorder)
                        Button {
                            aliases.remove(at: index)
                            if aliases.isEmpty { aliases = [""] }
                        } label: {
                            Image(systemName: "minus.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .disabled(aliases.count == 1 && aliases[0].isEmpty)
                    }
                }
                Button {
                    aliases.append("")
                } label: {
                    Label("新增別稱", systemImage: "plus.circle")
                        .font(.caption)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.tint)
            }

            HStack {
                Button("略過") {
                    Task {
                        await model.skipOnboarding()
                        model.showOnboarding = false
                    }
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                Spacer()
                Button("下一步") { advanceIfPossible() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || working)
            }
        }
        .padding(28)
    }

    private func advanceIfPossible() {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !working else { return }
        working = true
        Task {
            await model.completeOnboarding(name: trimmed, aliases: aliases)
            working = false
            step = .nudge
        }
    }

    // MARK: Step 2 — 立刻試錄

    private var nudgeStep: some View {
        VStack(spacing: 16) {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 40))
                .foregroundStyle(.green)
            Text("設定完成！")
                .font(.title2.bold())
            Text(
                "現在錄一段 10 秒自我介紹試試——說出你的名字，看看 MASK 是不是一次就把它拼對了。"
            )
            .font(.callout)
            .foregroundStyle(.secondary)
            .multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)

            HStack {
                Button("稍後再說") {
                    model.showOnboarding = false
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                Spacer()
                Button {
                    model.sidebarSelection = .live
                    model.showOnboarding = false
                } label: {
                    Label("開始錄音", systemImage: "mic.fill")
                }
                .keyboardShortcut(.defaultAction)
            }
            .padding(.top, 4)
        }
        .padding(28)
    }
}
