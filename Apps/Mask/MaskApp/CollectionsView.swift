import MaskCore
import MaskData
import SwiftUI

/// Collection 管理：群組人物（同團隊），語者辨識時限縮候選、統計歸屬。
struct CollectionsView: View {
    @Environment(AppModel.self) private var model

    @State private var collections: [CollectionRecord] = []
    @State private var stats: [String: CollectionStats] = [:]
    @State private var memberIds: [String: [String]] = [:]
    @State private var creating = false
    @State private var newName = ""

    var body: some View {
        Group {
            if collections.isEmpty {
                ContentUnavailableView(
                    "尚無 Collection", systemImage: "folder.badge.person.crop",
                    description: Text("建立群組（例如同一個團隊），把人物加入後，掛在該群組的錄音辨識語者時只比對群組成員，更準確"))
            } else {
                List {
                    ForEach(collections) { collection in
                        Section(collection.name) {
                            if let stat = stats[collection.id] {
                                Text(
                                    "\(stat.recordingCount) 錄音・\(TranscriptExporter.clockTime(stat.totalSeconds))・\(stat.totalCharCount) 字"
                                )
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            }
                            ForEach(model.persons) { person in
                                Toggle(
                                    person.name,
                                    isOn: memberBinding(
                                        collectionId: collection.id, personId: person.id)
                                )
                            }
                            Button("刪除 Collection", role: .destructive) {
                                Task {
                                    try? await model.services.collections.delete(
                                        id: collection.id)
                                    await reload()
                                }
                            }
                            .font(.caption)
                        }
                    }
                }
            }
        }
        .navigationTitle("Collections")
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    newName = ""
                    creating = true
                } label: {
                    Label("新增 Collection", systemImage: "folder.badge.plus")
                }
            }
        }
        .alert("新增 Collection", isPresented: $creating) {
            TextField("名稱（例如：產品團隊）", text: $newName)
            Button("取消", role: .cancel) {}
            Button("建立") {
                Task {
                    guard !newName.isEmpty else { return }
                    try? await model.services.collections.insert(
                        CollectionRecord(name: newName))
                    await reload()
                }
            }
        }
        .task { await reload() }
    }

    private func memberBinding(collectionId: String, personId: String) -> Binding<Bool> {
        Binding(
            get: { memberIds[collectionId]?.contains(personId) ?? false },
            set: { included in
                Task {
                    var members = memberIds[collectionId] ?? []
                    if included {
                        if !members.contains(personId) { members.append(personId) }
                    } else {
                        members.removeAll { $0 == personId }
                    }
                    try? await model.services.collections.setMembers(
                        collectionId: collectionId, personIds: members)
                    memberIds[collectionId] = members
                }
            }
        )
    }

    private func reload() async {
        collections = (try? await model.services.collections.list()) ?? []
        await model.reloadPersons()
        let allStats = (try? await model.services.stats.collectionStats()) ?? []
        stats = Dictionary(uniqueKeysWithValues: allStats.map { ($0.collectionId, $0) })
        for collection in collections {
            memberIds[collection.id] =
                (try? await model.services.collections.memberIds(collectionId: collection.id))
                ?? []
        }
    }
}
