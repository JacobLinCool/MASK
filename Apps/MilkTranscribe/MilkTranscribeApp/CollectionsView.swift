import MilkTranscribeCore
import MilkTranscribeData
import SwiftUI

/// 預設場景顯示為在地化名稱（DB 存的是 "Personal"）；一般場景顯示使用者取的名字。
func sceneDisplayName(_ scene: CollectionRecord) -> String {
    scene.isDefault ? String(localized: "預設場景") : scene.name
}

/// 後端定義 collectionId == nil ＝ 預設場景（HotwordPromptBuilder 同款 coalesce）。
/// UI 的歸屬判斷必須跟著這個定義，嚴格相等會讓預設場景永遠顯示 0 段錄音。
func recordingBelongs(_ recording: RecordingRecord, to scene: CollectionRecord) -> Bool {
    recording.collectionId == scene.id
        || (scene.isDefault && recording.collectionId == nil)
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
    @State private var hasLoaded = false
    @State private var loadError: String?

    var body: some View {
        Group {
            if !hasLoaded {
                // 本機 GRDB 首載極快；留白即可，避免假的「尚無場景」或 spinner 閃現
                Color.clear
            } else if scenes.isEmpty {
                // 預設場景開機必 seed（ensureDefaultScene），列表為空只可能是載入失敗
                ContentUnavailableView {
                    Label("無法載入場景", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(loadError ?? "")
                } actions: {
                    Button("重試") { Task { await reload() } }
                }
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
                                Text("\(recordingCount(scene)) 段錄音")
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
                    // 不清 newName：建立失敗時保留草稿，重開對話框不用重打
                    creating = true
                } label: {
                    // 場景專屬圖示，與工具列上「轉錄音訊檔」的通用加號區隔
                    Label("新增場景", systemImage: "rectangle.stack.badge.plus")
                }
            }
        }
        .alert("新增場景", isPresented: $creating) {
            TextField("名稱（例如：每週產品會議）", text: $newName)
            Button("取消", role: .cancel) { newName = "" }
            Button("建立") {
                Task {
                    do {
                        let scene = try await model.services.createCollection(
                            name: newName.trimmingCharacters(
                                in: .whitespacesAndNewlines))
                        // 只在成功時清空草稿
                        newName = ""
                        await reload()
                        selectedId = scene.id
                    } catch {
                        model.errorMessage = String(
                            localized: "新增場景失敗：\(error.localizedDescription)")
                    }
                }
            }
            .disabled(
                newName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        } message: {
            Text("場景會自動記住出現過的人物；第一段錄音會用全部人物辨識")
        }
        .task {
            await reload()
        }
    }

    private func recordingCount(_ scene: CollectionRecord) -> Int {
        model.recordings.count { recordingBelongs($0, to: scene) }
    }

    private func reload() async {
        do {
            let all = try await model.services.listCollections()
            // 預設場景永遠排最前
            scenes = all.sorted {
                ($0.isDefault ? 0 : 1, $0.name)
                    < ($1.isDefault ? 0 : 1, $1.name)
            }
            loadError = nil
        } catch {
            loadError = error.localizedDescription
            // 首載失敗由本頁的重試畫面接手；已有可顯示的列表時才走全域警示
            if !scenes.isEmpty {
                model.errorMessage = String(
                    localized: "讀取場景失敗：\(error.localizedDescription)")
            }
        }
        hasLoaded = true
        await model.reloadRecordings()
        await model.reloadPersons()
        // 刪除場景後 selectedId 會懸空；排序預設場景在前，回落到預設場景
        if selectedId == nil || !scenes.contains(where: { $0.id == selectedId }) {
            selectedId = scenes.first?.id
        }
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
    /// 重新命名失敗時的草稿；重開對話框優先於 scene.name 回填，避免重打
    @State private var lastFailedRename: String?
    @State private var confirmingDelete = false
    /// 刪除確認對話框要陳述的詞彙表筆數；拿不到就顯示無數字版本
    @State private var deleteVocabCount: Int?

    private var recordings: [RecordingRecord] {
        model.recordings.filter { recordingBelongs($0, to: scene) }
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
            Button("取消", role: .cancel) { lastFailedRename = nil }
            Button("儲存") {
                Task {
                    // .alert 按下按鈕即關閉、無法跨 await 撐開，
                    // 失敗時只能靠草稿讓重開的對話框回填
                    do {
                        try await model.services.renameCollection(
                            id: scene.id,
                            name: renameText.trimmingCharacters(
                                in: .whitespacesAndNewlines))
                        lastFailedRename = nil
                    } catch {
                        lastFailedRename = renameText
                        model.errorMessage = String(
                            localized: "重新命名場景失敗：\(error.localizedDescription)")
                    }
                    await onChanged()
                }
            }
            .disabled(
                renameText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .confirmationDialog(
            "刪除場景「\(scene.name)」？", isPresented: $confirmingDelete,
            titleVisibility: .visible
        ) {
            Button("刪除場景", role: .destructive) {
                Task {
                    // 預設場景刪不得（server 會丟錯）。靜默吞掉的話按鈕看起來
                    // 沒反應，使用者只會一直按。
                    do {
                        try await model.services.deleteCollection(id: scene.id)
                    } catch {
                        model.errorMessage = String(
                            localized: "刪除場景失敗：\(error.localizedDescription)")
                    }
                    await onChanged()
                }
            }
            Button("取消", role: .cancel) {}
        } message: {
            // 詞彙表與預先加入名單是 ON DELETE CASCADE 且沒有 lineage，
            // 文案必須明講不可還原（CLAUDE.md 可還原性不對稱規則）
            if let count = deleteVocabCount {
                Text("錄音會回到預設場景，人物不受影響；此場景的詞彙表（\(count) 筆）與預先加入名單會一併刪除，無法還原。")
            } else {
                Text("錄音會回到預設場景，人物不受影響；此場景的詞彙表與預先加入名單會一併刪除，無法還原。")
            }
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
                    renameText = lastFailedRename ?? scene.name
                    renaming = true
                } label: {
                    Image(systemName: "pencil")
                }
                .help("重新命名")
                .accessibilityLabel("重新命名場景")
                Button(role: .destructive) {
                    Task {
                        deleteVocabCount = try? await model.services
                            .vocabularyTerms(collectionId: scene.id).count
                        confirmingDelete = true
                    }
                } label: {
                    Image(systemName: "trash")
                }
                .help("刪除場景（詞彙表與預先加入名單將一併刪除）")
                .accessibilityLabel("刪除場景")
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
                .frame(minWidth: 20, minHeight: 20)
                .help("移除預加（出現過的成員無法移除）")
                .accessibilityLabel("從場景移除 \(person.name)")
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
                let candidates = model.recordings.filter { !recordingBelongs($0, to: scene) }
                if !candidates.isEmpty {
                    Menu {
                        // model.recordings 已是 createdAt DESC，開頭即最新
                        ForEach(candidates.prefix(20)) { recording in
                            Button {
                                Task { await setCollection(recording, to: scene.id) }
                            } label: {
                                Text(recording.title)
                                // 同名匯入靠日期＋長度區分
                                Text(
                                    verbatim:
                                        "\(recording.createdAt.formatted(date: .abbreviated, time: .shortened))・\(TranscriptExporter.clockTime(recording.durationSeconds))"
                                )
                            }
                        }
                        if candidates.count > 20 {
                            Divider()
                            Text("僅顯示最近 20 段——更早的錄音請在錄音頁掛上場景")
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
                        HStack(spacing: 6) {
                            Button {
                                model.sidebarSelection = .recording(recording.id)
                            } label: {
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
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("開啟錄音 \(recording.title)")

                            // 預設場景移出＝寫回 nil，仍屬預設場景——假移除，不提供
                            if !scene.isDefault {
                                Button(role: .destructive) {
                                    Task { await setCollection(recording, to: nil) }
                                } label: {
                                    Image(systemName: "minus.circle")
                                }
                                .buttonStyle(.borderless)
                                .frame(minWidth: 20, minHeight: 20)
                                .help("移出場景")
                                .accessibilityLabel("將 \(recording.title) 移出場景")
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(
                            .quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 7)
                        )
                        .contextMenu {
                            Button("開啟錄音") {
                                model.sidebarSelection = .recording(recording.id)
                            }
                            if !scene.isDefault {
                                Button("移出場景", role: .destructive) {
                                    Task { await setCollection(recording, to: nil) }
                                }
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
        do {
            appearing = try await model.services.collectionAppearingMembers(
                collectionId: scene.id)
            preAddedIds = try await model.services.collectionMemberIds(
                collectionId: scene.id)
        } catch {
            model.errorMessage = String(
                localized: "讀取場景內容失敗：\(error.localizedDescription)")
        }
    }

    private func preAdd(_ personId: String) async {
        do {
            try await model.services.addCollectionMember(
                collectionId: scene.id, personId: personId)
        } catch {
            model.errorMessage = String(
                localized: "加入場景成員失敗：\(error.localizedDescription)")
        }
        await reloadDetail()
    }

    private func removePreAdded(_ personId: String) async {
        do {
            try await model.services.removeCollectionMember(
                collectionId: scene.id, personId: personId)
        } catch {
            model.errorMessage = String(
                localized: "移除場景成員失敗：\(error.localizedDescription)")
        }
        await reloadDetail()
    }

    private func setCollection(_ recording: RecordingRecord, to sceneId: String?) async {
        do {
            try await model.services.setRecordingCollection(
                recordingId: recording.id, collectionId: sceneId)
        } catch {
            model.errorMessage = String(
                localized: "變更錄音場景失敗：\(error.localizedDescription)")
        }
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
    /// 最近刪除的詞——刪除沒有 lineage，靠這個提供一次性復原
    @State private var lastRemoved: CollectionVocabularyRecord?
    @State private var undoDismissTask: Task<Void, Never>?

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

            if let removed = lastRemoved {
                HStack(spacing: 6) {
                    Text("已刪除「\(removed.term)」")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("復原") { Task { await restore(removed) } }
                        .buttonStyle(.link)
                        .font(.caption)
                }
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
        FlowLayout(spacing: 8) {
            ForEach(items) { term in
                termChip(term)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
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
            .frame(minWidth: 20, minHeight: 20)
            .help(term.pinned ? "取消釘選" : "釘選（永遠啟用）")
            .accessibilityLabel(
                term.pinned ? "取消釘選 \(term.term)" : "釘選 \(term.term)")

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
            .frame(minWidth: 20, minHeight: 20)
            .help("刪除")
            .accessibilityLabel("刪除詞彙 \(term.term)")
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(
            (term.pinned ? AnyShapeStyle(.tint.opacity(0.14)) : AnyShapeStyle(.quaternary.opacity(0.5))),
            in: RoundedRectangle(cornerRadius: 7))
    }

    // MARK: 操作

    private func reload() async {
        do {
            terms = try await model.services.vocabularyTerms(
                collectionId: sceneId)
        } catch {
            model.errorMessage = String(
                localized: "讀取詞彙表失敗：\(error.localizedDescription)")
        }
    }

    private func add() async {
        let trimmed = newTerm.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        do {
            _ = try await model.services.addVocabularyTerm(
                collectionId: sceneId, term: trimmed)
            newTerm = ""
        } catch {
            // 詞彙表是 hotword 的來源，加不進去卻沒有回饋的話，
            // 使用者只會發現「模型還是拼錯」而查不出原因。
            model.errorMessage = String(
                localized: "新增詞彙失敗：\(error.localizedDescription)")
        }
        await reload()
    }

    private func togglePin(_ term: CollectionVocabularyRecord) async {
        do {
            try await model.services.setVocabularyTermPinned(
                id: term.id, pinned: !term.pinned)
        } catch {
            model.errorMessage = String(
                localized: "更新詞彙失敗：\(error.localizedDescription)")
        }
        await reload()
    }

    private func remove(_ term: CollectionVocabularyRecord) async {
        do {
            try await model.services.deleteVocabularyTerm(id: term.id)
            lastRemoved = term
            undoDismissTask?.cancel()
            undoDismissTask = Task {
                try? await Task.sleep(for: .seconds(6))
                if !Task.isCancelled { lastRemoved = nil }
            }
        } catch {
            model.errorMessage = String(
                localized: "刪除詞彙失敗：\(error.localizedDescription)")
        }
        await reload()
    }

    /// 復原刪除：addVocabularyTerm 冪等、帶回原本的釘選狀態。
    /// 重新加入會取得新 id/addedAt，非釘選詞會排回啟用集最前——可接受。
    private func restore(_ term: CollectionVocabularyRecord) async {
        undoDismissTask?.cancel()
        lastRemoved = nil
        do {
            _ = try await model.services.addVocabularyTerm(
                collectionId: sceneId, term: term.term, pinned: term.pinned)
        } catch {
            model.errorMessage = String(
                localized: "復原詞彙失敗：\(error.localizedDescription)")
        }
        await reload()
    }
}
