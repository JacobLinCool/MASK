import AppKit
import MaskCore
import MaskData
import SwiftUI

/// 人物管理：清單、編輯（名稱＋配色）、合併、刪除。
struct PeopleView: View {
    @Environment(AppModel.self) private var model
    @State private var editing: PersonRecord?
    @State private var showingEmbeddingSpace = false

    var body: some View {
        Group {
            if model.persons.isEmpty {
                ContentUnavailableView(
                    "尚無人物", systemImage: "person.2",
                    description: Text("在錄音的語者面板把 cluster 指派給人物後會出現在這裡"))
            } else {
                List(model.persons) { person in
                    HStack {
                        Circle()
                            .fill(personColor(person))
                            .frame(width: 10, height: 10)
                        VStack(alignment: .leading) {
                            Text(person.name)
                            Text("\(person.voiceprintCount) 個聲紋樣本")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                    .contentShape(Rectangle())
                    .onTapGesture(count: 2) { editing = person }
                    .contextMenu {
                        Button("編輯名稱與配色…") {
                            editing = person
                        }
                        Menu("合併到…") {
                            ForEach(model.persons.filter { $0.id != person.id }) { target in
                                Button(target.name) {
                                    Task {
                                        try? await model.services.identity.mergePersons(
                                            from: person.id, into: target.id)
                                        await model.reloadPersons()
                                    }
                                }
                            }
                        }
                        Divider()
                        Button("刪除", role: .destructive) {
                            Task {
                                try? await model.services.persons.delete(id: person.id)
                                await model.reloadPersons()
                            }
                        }
                    }
                }
            }
        }
        .navigationTitle("人物")
        .toolbar {
            ToolbarItem {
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
        .task { await model.reloadPersons() }
        .sheet(item: $editing) { person in
            EditPersonSheet(person: person) { name, colorHex in
                Task {
                    var updated = person
                    updated.name = name
                    updated.colorHex = colorHex
                    try? await model.services.persons.update(updated)
                    await model.reloadPersons()
                }
            }
        }
    }

    private func personColor(_ person: PersonRecord) -> Color {
        personDisplayColor(person)  // 與聲紋空間共用同一套配色
    }
}

/// 編輯人物：名稱＋配色（palette 快選或自訂；新人物預設由系統自動配色）。
private struct EditPersonSheet: View {
    let person: PersonRecord
    let onSave: (String, String?) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var selectedHex: String?
    @State private var customColor: Color = .white

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("編輯人物").font(.headline)

            TextField("名稱", text: $name)
                .textFieldStyle(.roundedBorder)

            VStack(alignment: .leading, spacing: 8) {
                Text("配色")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack(spacing: 8) {
                    ForEach(MaskCore.PersonColorPalette.hexes, id: \.self) { hex in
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
                    onSave(name, selectedHex)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(name.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 380)
        .onAppear {
            name = person.name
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
