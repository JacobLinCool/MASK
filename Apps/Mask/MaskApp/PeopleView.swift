import MaskData
import SwiftUI

/// 人物管理：清單、改名、合併、刪除。
struct PeopleView: View {
    @Environment(AppModel.self) private var model
    @State private var renaming: PersonRecord?
    @State private var newName = ""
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
                    .contextMenu {
                        Button("重新命名") {
                            renaming = person
                            newName = person.name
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
        .sheet(item: $renaming) { person in
            VStack(alignment: .leading, spacing: 12) {
                Text("重新命名").font(.headline)
                TextField("名稱", text: $newName)
                    .textFieldStyle(.roundedBorder)
                HStack {
                    Spacer()
                    Button("取消") { renaming = nil }
                    Button("儲存") {
                        Task {
                            var updated = person
                            updated.name = newName
                            try? await model.services.persons.update(updated)
                            await model.reloadPersons()
                            renaming = nil
                        }
                    }
                    .keyboardShortcut(.defaultAction)
                    .disabled(newName.isEmpty)
                }
            }
            .padding(20)
            .frame(width: 320)
        }
    }

    private func personColor(_ person: PersonRecord) -> Color {
        personDisplayColor(person)  // 與聲紋空間共用同一套配色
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
