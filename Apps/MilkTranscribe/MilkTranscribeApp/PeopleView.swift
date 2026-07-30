import AppKit
import MilkTranscribeCore
import MilkTranscribeData
import SwiftUI

/// 人物管理：清單、編輯（名稱＋配色）、合併、刪除。
struct PeopleView: View {
    @Environment(AppModel.self) private var model
    @State private var editing: PersonRecord?
    @State private var showingEmbeddingSpace = false
    @State private var deletingPerson: PersonRecord?
    @State private var merging: MergePlan?
    @State private var selectedPersonId: String?
    @State private var personsLoadError: String?

    /// 合併是不可逆的：來源人物的聲紋與指派全部轉移後，來源本身被刪除。
    struct MergePlan: Identifiable {
        let source: PersonRecord
        let target: PersonRecord
        var id: String { "\(source.id)>\(target.id)" }
    }

    private var selectedPerson: PersonRecord? {
        model.persons.first { $0.id == selectedPersonId }
    }

    var body: some View {
        Group {
            if model.persons.isEmpty, let personsLoadError {
                // 載入失敗不能偽裝成「尚無人物」：就地重試，不走全域 alert。
                ContentUnavailableView {
                    Label("載入人物失敗", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(personsLoadError)
                } actions: {
                    Button("重試") { Task { await loadPersons() } }
                }
            } else if model.persons.isEmpty {
                ContentUnavailableView(
                    "尚無人物", systemImage: "person.2",
                    description: Text("在錄音的語者面板把語者指派給人物後會出現在這裡"))
            } else {
                List(model.persons, selection: $selectedPersonId) { person in
                    HStack {
                        Circle()
                            .fill(personColor(person))
                            .frame(width: 10, height: 10)
                        VStack(alignment: .leading) {
                            Text(person.name)
                            HStack(spacing: 6) {
                                Text("\(person.voiceprintCount) 個聲紋樣本")
                                if !person.aliases.isEmpty {
                                    Text(
                                        String(
                                            format: String(localized: "別稱：%@"),
                                            person.aliases.joined(separator: "、")))
                                    .lineLimit(1)
                                }
                            }
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                    .tag(person.id)
                    .contentShape(Rectangle())
                    .onTapGesture(count: 2) { editing = person }
                    .accessibilityAction(named: "編輯人物") {
                        editing = person
                    }
                    .contextMenu {
                        Button("編輯人物…") {
                            editing = person
                        }
                        Menu("合併到…") {
                            ForEach(model.persons.filter { $0.id != person.id }) { target in
                                Button(target.name) {
                                    merging = MergePlan(source: person, target: target)
                                }
                            }
                        }
                        Divider()
                        Button("刪除人物…", role: .destructive) {
                            deletingPerson = person
                        }
                    }
                }
            }
        }
        .navigationTitle("人物")
        .toolbar {
            ToolbarItemGroup {
                Button {
                    if let selectedPerson { editing = selectedPerson }
                } label: {
                    Label("編輯人物", systemImage: "pencil")
                }
                .disabled(selectedPerson == nil)

                Menu {
                    if let selectedPerson {
                        Menu("合併到…") {
                            ForEach(model.persons.filter { $0.id != selectedPerson.id }) {
                                target in
                                Button(target.name) {
                                    merging = MergePlan(
                                        source: selectedPerson, target: target)
                                }
                            }
                        }
                        .disabled(model.persons.count < 2)
                        Button("刪除人物…", role: .destructive) {
                            deletingPerson = selectedPerson
                        }
                    }
                } label: {
                    Label("人物動作", systemImage: "ellipsis.circle")
                }
                .disabled(selectedPerson == nil)

                Button {
                    showingEmbeddingSpace = true
                } label: {
                    Label("聲紋空間", systemImage: "move.3d")
                }
                .disabled(model.persons.isEmpty)
                .help("3D 視覺化：比較人物聲紋 embedding 的分布")
            }
        }
        .sheet(isPresented: $showingEmbeddingSpace) {
            EmbeddingSpaceView()
        }
        .task { await loadPersons() }
        .confirmationDialog(
            deletingPerson.map { String(localized: "刪除「\($0.name)」？") } ?? "",
            isPresented: Binding(
                get: { deletingPerson != nil },
                set: { if !$0 { deletingPerson = nil } }),
            titleVisibility: .visible,
            presenting: deletingPerson
        ) { person in
            Button("刪除人物", role: .destructive) {
                Task {
                    do {
                        try await model.services.deletePerson(id: person.id)
                    } catch {
                        model.errorMessage = String(
                            localized: "刪除人物失敗：\(error.localizedDescription)")
                    }
                    await model.reloadPersons()
                    deletingPerson = nil
                }
            }
            Button("取消", role: .cancel) { deletingPerson = nil }
        } message: { person in
            // voiceprints 是 ON DELETE CASCADE、speaker_clusters.personId 是 SET NULL
            Text(
                "\(person.voiceprintCount) 個聲紋樣本會一併刪除，之後無法再自動認出這個人。各段錄音中指向他的語者會變回未指派；逐字稿與語者分群不受影響。此操作無法復原。"
            )
        }
        .confirmationDialog(
            merging.map { String(localized: "把「\($0.source.name)」合併到「\($0.target.name)」？") }
                ?? "",
            isPresented: Binding(
                get: { merging != nil },
                set: { if !$0 { merging = nil } }),
            titleVisibility: .visible,
            presenting: merging
        ) { plan in
            Button("合併", role: .destructive) {
                Task {
                    do {
                        try await model.services.mergePerson(
                            sourceId: plan.source.id, into: plan.target.id)
                    } catch {
                        model.errorMessage = String(
                            localized: "合併人物失敗：\(error.localizedDescription)")
                    }
                    await model.reloadPersons()
                    merging = nil
                }
            }
            Button("取消", role: .cancel) { merging = nil }
        } message: { plan in
            Text(
                "「\(plan.source.name)」的 \(plan.source.voiceprintCount) 個聲紋樣本與所有語者指派都會移到「\(plan.target.name)」，接著「\(plan.source.name)」會被刪除。此操作無法復原。"
            )
        }
        .sheet(item: $editing) { person in
            EditPersonSheet(person: person) { name, aliases, colorHex in
                var updated = person
                updated.name = name
                updated.aliases = aliases
                updated.colorHex = colorHex
                do {
                    _ = try await model.services.updatePersonProfile(updated)
                } catch {
                    model.errorMessage = String(
                        localized: "更新人物失敗：\(error.localizedDescription)")
                    throw error  // sheet 據此保持開啟，保住使用者輸入
                }
                await model.reloadPersons()
            }
        }
    }

    private func personColor(_ person: PersonRecord) -> Color {
        personDisplayColor(person)  // 與聲紋空間共用同一套配色
    }

    private func loadPersons() async {
        personsLoadError = await model.reloadPersonsReportingError()
    }
}

extension AppModel {
    /// PeopleView 的載入路徑：失敗時回傳錯誤描述而不是彈全域 alert，
    /// 讓面板能就地顯示重試，而不是把失敗渲染成「尚無人物」。
    func reloadPersonsReportingError() async -> String? {
        do {
            persons = try await services.listPersons()
            return nil
        } catch {
            return error.localizedDescription
        }
    }
}

/// 編輯人物：名稱＋別稱＋配色（palette 快選或自訂；新人物預設由系統自動配色）。
///
/// 別稱是 hotword 的主要來源。onboarding 打錯字之後如果這裡不能改，
/// 使用者就永遠只能靠 HTTP API 修——那直接違反「人改過的東西自己還能再改」。
private struct EditPersonSheet: View {
    let person: PersonRecord
    /// 失敗要 throw：sheet 只在成功時關閉，輸入不因儲存失敗而丟失。
    let onSave: (String, [String], String?) async throws -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var aliases: [AliasField] = []
    @State private var selectedHex: String?
    @State private var customColor: Color = .white
    @State private var isSaving = false

    /// `ForEach(indices, id: \.self)` ＋ `$array[index]` ＋ `remove(at:)` 是
    /// 已知的 index-out-of-range 崩潰組合：刪掉一列之後 SwiftUI 仍可能用舊索引
    /// 去讀 binding。給每一列一個穩定身分就沒有這個問題。
    struct AliasField: Identifiable, Equatable {
        let id = UUID()
        var text: String
    }

    /// VoiceOver 的配色名稱，順序對應 `PersonColorPalette.hexes` 的註解。
    private static let paletteColorNames: [String] = [
        String(localized: "藍"), String(localized: "橘"), String(localized: "綠"),
        String(localized: "紅"), String(localized: "紫"), String(localized: "青"),
        String(localized: "黃"), String(localized: "粉"), String(localized: "棕"),
        String(localized: "淺藍"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("編輯人物").font(.headline)

            TextField("名稱", text: $name)
                .textFieldStyle(.roundedBorder)

            VStack(alignment: .leading, spacing: 6) {
                Text("別稱")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Text("別名、綽號、英文名——這些字會成為錄音的辨識提示（hotword）")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                ForEach($aliases) { $alias in
                    HStack(spacing: 6) {
                        TextField("別稱", text: $alias.text)
                            .textFieldStyle(.roundedBorder)
                        Button {
                            aliases.removeAll { $0.id == alias.id }
                        } label: {
                            Image(systemName: "minus.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .frame(minWidth: 20, minHeight: 20)
                        .accessibilityLabel(
                            alias.text.isEmpty
                                ? String(localized: "移除空白別稱欄")
                                : String(
                                    format: String(localized: "移除別稱「%@」"), alias.text))
                    }
                }
                Button {
                    aliases.append(AliasField(text: ""))
                } label: {
                    Label("新增別稱", systemImage: "plus.circle")
                        .font(.caption)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.tint)
            }

            VStack(alignment: .leading, spacing: 8) {
                Text("配色")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack(spacing: 8) {
                    ForEach(
                        Array(MilkTranscribeCore.PersonColorPalette.hexes.enumerated()),
                        id: \.element
                    ) { index, hex in
                        let isSelected =
                            selectedHex?.uppercased() == hex.uppercased()
                        Button {
                            selectedHex = hex
                            if let color = Color(hex: hex) { customColor = color }
                        } label: {
                            Circle()
                                .fill(Color(hex: hex) ?? .gray)
                                .frame(width: 22, height: 22)
                                .overlay(
                                    Circle().strokeBorder(
                                        isSelected ? Color.primary : .clear, lineWidth: 2)
                                )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(
                            index < Self.paletteColorNames.count
                                ? Self.paletteColorNames[index]
                                : String(format: String(localized: "配色 %lld"), index + 1))
                        .accessibilityValue(isSelected ? "已選取" : "未選取")
                    }
                }
                ColorPicker("自訂顏色", selection: $customColor, supportsOpacity: false)
                    .onChange(of: customColor) {
                        if let hex = customColor.hexString { selectedHex = hex }
                    }
            }

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("儲存") {
                    guard !isSaving else { return }  // defaultAction 快捷鍵可能重複觸發
                    let cleaned =
                        aliases
                        .map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { !$0.isEmpty }
                    let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
                    isSaving = true
                    Task {
                        do {
                            try await onSave(trimmedName, cleaned, selectedHex)
                            dismiss()
                        } catch {
                            // 保留輸入、sheet 不關；錯誤由呼叫端呈現（全域 alert）。
                        }
                        isSaving = false
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 380)
        .disabled(isSaving)  // 儲存中鎖住整張表單（含取消），避免重複送出或中途改值
        .onAppear {
            name = person.name
            aliases = person.aliases.map { AliasField(text: $0) }
            selectedHex = person.colorHex
            if let hex = person.colorHex, let color = Color(hex: hex) {
                customColor = color
            }
        }
    }
}

extension Color {
    /// sRGB "#RRGGBB"（ColorPicker 選色回存 DB 用）。
    var hexString: String? {
        guard let srgb = NSColor(self).usingColorSpace(.sRGB) else { return nil }
        let r = Int((srgb.redComponent * 255).rounded())
        let g = Int((srgb.greenComponent * 255).rounded())
        let b = Int((srgb.blueComponent * 255).rounded())
        return String(format: "#%02X%02X%02X", r, g, b)
    }
}

extension Color {
    init?(hex: String) {
        var value: UInt64 = 0
        let cleaned = hex.trimmingCharacters(in: CharacterSet(charactersIn: "#"))
        guard cleaned.count == 6, Scanner(string: cleaned).scanHexInt64(&value) else {
            return nil
        }
        self.init(
            red: Double((value >> 16) & 0xFF) / 255,
            green: Double((value >> 8) & 0xFF) / 255,
            blue: Double(value & 0xFF) / 255)
    }
}
