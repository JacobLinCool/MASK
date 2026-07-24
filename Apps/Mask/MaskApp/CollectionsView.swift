import MaskCore
import MaskData
import SwiftUI

/// 預設場景顯示為在地化名稱（DB 存的是 "Personal"）；一般場景顯示使用者取的名字。
func sceneDisplayName(_ scene: CollectionRecord) -> String {
    scene.isDefault ? String(localized: "預設場景") : scene.name
}

/// 場景管理。場景＝反覆發生的情境（每週會議、某門課、Podcast 系列）：
/// 場景擁有錄音；成員（人物）從錄音自動長出來，也可預先加入。
/// 辨識時候選＝衍生成員∪預加成員，空場景 fallback 全部人物。
struct CollectionsView: View {
    @Environment(AppModel.self) private var model

    @State private var scenes: [CollectionRecord] = []
    @State private var selectedId: String?
    @State private var creating = false
    @State private var newName = ""

    var body: some View {
        Group {
            if scenes.isEmpty {
                ContentUnavailableView(
                    "尚無場景", systemImage: "square.stack.3d.up",
                    description: Text(
                        "場景是反覆發生的情境（每週會議、某門課、Podcast）。把錄音放進場景，場景會自動記住出現過的人物，辨識語者時優先比對他們。"
                    ))
            } else {
                HStack(spacing: 0) {
                    List(selection: $selectedId) {
                        ForEach(scenes) { scene in
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 5) {
                                    if scene.isDefault {
                                        Image(systemName: "star.fill")
                                            .font(.caption2)
                                            .foregroundStyle(.tint)
                                    }
                                    Text(sceneDisplayName(scene))
                                }
                                Text("\(recordingCount(scene.id)) 段錄音")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            .tag(scene.id)
                        }
                    }
                    .frame(width: 200)
                    Divider()
                    if let scene = scenes.first(where: { $0.id == selectedId }) {
                        SceneDetailView(scene: scene) {
                            await reload()
                        }
                        .id(scene.id)
                    } else {
                        ContentUnavailableView(
                            "選擇場景", systemImage: "square.stack.3d.up",
                            description: Text("左側選一個場景查看成員與錄音"))
                    }
                }
            }
        }
        .navigationTitle("場景")
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    newName = ""
                    creating = true
                } label: {
                    // 場景專屬圖示，與工具列上「轉錄音訊檔」的通用加號區隔
                    Label("新增場景", systemImage: "rectangle.stack.badge.plus")
                }
            }
        }
        .alert("新增場景", isPresented: $creating) {
            TextField("名稱（例如：每週產品會議）", text: $newName)
            Button("取消", role: .cancel) {}
            Button("建立") {
                Task {
                    guard !newName.isEmpty else { return }
                    let scene = CollectionRecord(name: newName)
                    try? await model.services.collections.insert(scene)
                    await reload()
                    selectedId = scene.id
                }
            }
        } message: {
            Text("場景會自動記住出現過的人物；第一段錄音會用全部人物辨識")
        }
        .task {
            await reload()
            if selectedId == nil { selectedId = scenes.first?.id }
        }
    }

    private func recordingCount(_ sceneId: String) -> Int {
        model.recordings.count { $0.collectionId == sceneId }
    }

    private func reload() async {
        let all = (try? await model.services.collections.list()) ?? []
        // 預設場景永遠排最前
        scenes = all.sorted { ($0.isDefault ? 0 : 1, $0.name) < ($1.isDefault ? 0 : 1, $1.name) }
        await model.reloadRecordings()
        await model.reloadPersons()
    }
}

// MARK: - 場景詳情

private struct SceneDetailView: View {
    @Environment(AppModel.self) private var model
    let scene: CollectionRecord
    let onChanged: () async -> Void

    @State private var appearing: [CollectionRepository.AppearingMember] = []
    @State private var preAddedIds: [String] = []
    @State private var renaming = false
    @State private var renameText = ""
    @State private var confirmingDelete = false

    private var recordings: [RecordingRecord] {
        model.recordings.filter { $0.collectionId == scene.id }
    }

    private var appearingIds: Set<String> { Set(appearing.map(\.personId)) }
    /// 只預加、還沒出現過的人
    private var preAddedOnly: [String] {
        preAddedIds.filter { !appearingIds.contains($0) }
    }
    /// 還能被預加的人
    private var addablePersons: [PersonRecord] {
        model.persons.filter {
            !appearingIds.contains($0.id) && !preAddedIds.contains($0.id)
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                header
                membersSection
                Divider()
                SceneVocabularySection(sceneId: scene.id)
                Divider()
                recordingsSection
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .task(id: scene.id) { await reloadDetail() }
        .alert("重新命名場景", isPresented: $renaming) {
            TextField("名稱", text: $renameText)
            Button("取消", role: .cancel) {}
            Button("儲存") {
                Task {
                    guard !renameText.isEmpty else { return }
                    var updated = scene
                    updated.name = renameText
                    try? await model.services.collections.update(updated)
                    await onChanged()
                }
            }
        }
        .confirmationDialog(
            "刪除場景「\(scene.name)」？", isPresented: $confirmingDelete,
            titleVisibility: .visible
        ) {
            Button("刪除場景", role: .destructive) {
                Task {
                    try? await model.services.collections.delete(id: scene.id)
                    await onChanged()
                }
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text("錄音與人物都會保留，只解除歸屬關係。")
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 4) {
                Text(sceneDisplayName(scene))
                    .font(.title2.bold())
                if scene.isDefault {
                    Text("所有未歸入其他場景的錄音都屬於這裡。這裡的詞彙表對每段錄音都生效。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Text(
                    "\(recordings.count) 段錄音・\(TranscriptExporter.clockTime(recordings.reduce(0) { $0 + $1.durationSeconds }))"
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            Spacer()
            // 預設場景不可重新命名/刪除
            if !scene.isDefault {
                Button {
                    renameText = scene.name
                    renaming = true
                } label: {
                    Image(systemName: "pencil")
                }
                .help("重新命名")
                Button(role: .destructive) {
                    confirmingDelete = true
                } label: {
                    Image(systemName: "trash")
                }
                .help("刪除場景（錄音與人物保留）")
            }
        }
        .buttonStyle(.borderless)
    }

    // MARK: 成員

    private var membersSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("成員")
                    .font(.headline)
                Spacer()
                if !addablePersons.isEmpty {
                    Menu {
                        ForEach(addablePersons) { person in
                            Button(person.name) {
                                Task { await preAdd(person.id) }
                            }
                        }
                    } label: {
                        Label("預先加入", systemImage: "person.badge.plus")
                            .font(.caption)
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                    .help("預先加入預期會出現的人（出現過的人會自動成為成員）")
                }
            }

            if appearing.isEmpty && preAddedOnly.isEmpty {
                Text("還沒有成員——把錄音放進場景並指派語者後，人物會自動出現在這裡")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 150), alignment: .leading)],
                    alignment: .leading, spacing: 8
                ) {
                    ForEach(appearing, id: \.personId) { member in
                        if let person = person(member.personId) {
                            memberChip(
                                person: person,
                                caption: String(localized: "出現於 \(member.recordingCount) 段錄音"),
                                removable: false)
                        }
                    }
                    ForEach(preAddedOnly, id: \.self) { personId in
                        if let person = person(personId) {
                            memberChip(
                                person: person, caption: String(localized: "預先加入"),
                                removable: true)
                        }
                    }
                }
            }
        }
    }

    private func memberChip(
        person: PersonRecord, caption: String, removable: Bool
    ) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(personDisplayColor(person))
                .frame(width: 9, height: 9)
            VStack(alignment: .leading, spacing: 0) {
                Text(person.name)
                    .font(.callout)
                Text(caption)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            if removable {
                Button {
                    Task { await removePreAdded(person.id) }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help("移除預加（出現過的成員無法移除）")
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 7))
    }

    // MARK: 錄音

    private var recordingsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("錄音")
                    .font(.headline)
                Spacer()
                let candidates = model.recordings.filter { $0.collectionId != scene.id }
                if !candidates.isEmpty {
                    Menu {
                        ForEach(candidates) { recording in
                            Button(recording.title) {
                                Task { await setCollection(recording, to: scene.id) }
                            }
                        }
                    } label: {
                        Label("加入錄音", systemImage: "plus")
                            .font(.caption)
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }
            }

            if recordings.isEmpty {
                Text("還沒有錄音——從上方「加入錄音」或在錄音頁掛上此場景")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                VStack(spacing: 4) {
                    ForEach(recordings) { recording in
                        HStack {
                            Image(systemName: recording.sourceType == .live
                                ? "mic.fill" : "doc.fill")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Text(recording.title)
                            Spacer()
                            Text(TranscriptExporter.clockTime(recording.durationSeconds))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(
                            .quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 7)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture {
                            model.sidebarSelection = .recording(recording.id)
                        }
                        .contextMenu {
                            Button("開啟錄音") {
                                model.sidebarSelection = .recording(recording.id)
                            }
                            Button("移出場景", role: .destructive) {
                                Task { await setCollection(recording, to: nil) }
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - 操作

    private func person(_ id: String) -> PersonRecord? {
        model.persons.first { $0.id == id }
    }

    private func reloadDetail() async {
        appearing =
            (try? await model.services.collections.appearingCounts(collectionId: scene.id))
            ?? []
        preAddedIds =
            (try? await model.services.collections.memberIds(collectionId: scene.id)) ?? []
    }

    private func preAdd(_ personId: String) async {
        var ids = preAddedIds
        if !ids.contains(personId) { ids.append(personId) }
        try? await model.services.collections.setMembers(
            collectionId: scene.id, personIds: ids)
        await reloadDetail()
    }

    private func removePreAdded(_ personId: String) async {
        let ids = preAddedIds.filter { $0 != personId }
        try? await model.services.collections.setMembers(
            collectionId: scene.id, personIds: ids)
        await reloadDetail()
    }

    private func setCollection(_ recording: RecordingRecord, to sceneId: String?) async {
        guard var updated = try? await model.services.recordings.fetch(id: recording.id)
        else { return }
        updated.collectionId = sceneId
        try? await model.services.recordings.update(updated)
        await model.reloadRecordings()
        await reloadDetail()
    }
}

// MARK: - 場景詞彙表（hotword）

/// 每個場景的 hotword 詞彙表。可放無限筆，但只有「啟用集」（釘選的＋最新的，補到上限）
/// 會餵給模型；超出的保留但變灰，需要時可釘選拉回啟用集。
private struct SceneVocabularySection: View {
    @Environment(AppModel.self) private var model
    let sceneId: String

    @State private var terms: [CollectionVocabularyRecord] = []
    @State private var newTerm = ""

    private var split:
        (active: [CollectionVocabularyRecord], overflow: [CollectionVocabularyRecord])
    {
        VocabularyActiveSet.split(terms)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Text("詞彙表")
                    .font(.headline)
                Text("辨識提示（hotword）")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text("啟用 \(split.active.count) / \(VocabularyActiveSet.defaultCap)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Text("加入常出現的名字、術語、產品名——轉錄時餵給模型，讓它拼對這些字。")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            HStack {
                TextField("新增詞彙（例如：易用性評估）", text: $newTerm)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { Task { await add() } }
                Button("加入") { Task { await add() } }
                    .disabled(newTerm.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            if terms.isEmpty {
                Text("還沒有詞彙——加入的名字/術語會在下次轉錄時生效")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                chipGrid(split.active, dimmed: false)
                if !split.overflow.isEmpty {
                    Text("超出啟用上限——目前不會餵給模型，需要時可釘選拉回")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .padding(.top, 2)
                    chipGrid(split.overflow, dimmed: true)
                }
            }
        }
        .task(id: sceneId) { await reload() }
    }

    private func chipGrid(_ items: [CollectionVocabularyRecord], dimmed: Bool) -> some View {
        LazyVGrid(
            columns: [GridItem(.adaptive(minimum: 130), alignment: .leading)],
            alignment: .leading, spacing: 8
        ) {
            ForEach(items) { term in
                termChip(term)
            }
        }
        .opacity(dimmed ? 0.5 : 1)
    }

    private func termChip(_ term: CollectionVocabularyRecord) -> some View {
        HStack(spacing: 5) {
            Button {
                Task { await togglePin(term) }
            } label: {
                Image(systemName: term.pinned ? "pin.fill" : "pin")
                    .font(.caption2)
                    .foregroundStyle(term.pinned ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
            }
            .buttonStyle(.plain)
            .help(term.pinned ? "取消釘選" : "釘選（永遠啟用）")

            Text(term.term)
                .font(.callout)
                .lineLimit(1)

            Button {
                Task { await remove(term) }
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("刪除")
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(
            (term.pinned ? AnyShapeStyle(.tint.opacity(0.14)) : AnyShapeStyle(.quaternary.opacity(0.5))),
            in: RoundedRectangle(cornerRadius: 7))
    }

    // MARK: 操作

    private func reload() async {
        terms = (try? await model.services.vocabulary.list(collectionId: sceneId)) ?? []
    }

    private func add() async {
        let trimmed = newTerm.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        _ = try? await model.services.vocabulary.add(collectionId: sceneId, term: trimmed)
        newTerm = ""
        await reload()
    }

    private func togglePin(_ term: CollectionVocabularyRecord) async {
        try? await model.services.vocabulary.setPinned(id: term.id, pinned: !term.pinned)
        await reload()
    }

    private func remove(_ term: CollectionVocabularyRecord) async {
        try? await model.services.vocabulary.delete(id: term.id)
        await reload()
    }
}
