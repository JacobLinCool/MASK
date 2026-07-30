import Foundation
import MilkTranscribeData

/// UI（SwiftUI）與 HTTP server 的共同入口——前後分離的真正邊界。
/// 兩邊都打這個 facade，共用同一個 orchestrator／event bus／資料庫。
public struct MilkTranscribeServices: Sendable {
    public let database: AppDatabase
    public let recordings: RecordingRepository
    public let transcripts: TranscriptRepository
    public let artifacts: ArtifactRepository
    public let jobs: JobRepository
    public let stats: StatsRepository
    public let settings: SettingsRepository
    public let persons: PersonRepository
    public let speakers: SpeakerRepository
    public let collections: CollectionRepository
    public let vocabulary: VocabularyRepository
    public let summaries: SummaryRepository
    /// 破壞性重跑的確認對話框需要「人工痕跡」的真實數字，而那組謂詞必須與
    /// `.preserve` 的保留條件共用同一份 SQL，所以由這個 repository 提供。
    public let pipelineWrites: PipelineWriteRepository
    public let codexSummaries: CodexSummaryBridge
    public let postProcess: PostProcessRegistry
    /// 摘要引擎是否可用（init 時評估；drawer 顯示用）
    public let summaryEngineAvailable: Bool
    public let identity: IdentityService
    public let events: JobEventBus
    public let orchestrator: JobOrchestrator
    public let dataDirectory: URL
    public let managedAudio: ManagedAudioStore
    /// Model-management lifecycles keyed independently from the execution
    /// backend. A transcription router must not be registered here because its
    /// selected remote state is not the local fallback model's state.
    public let computeBackends: [ComputeBackendRegistration]

    public init(
        database: AppDatabase,
        transcriptionBackend: any TranscriptionBackend,
        chunkPlanner: any ChunkPlanning = EnergyAwareChunkPlanner(),
        speakerEngine: (any SpeakerAttributionEngine)? = nil,
        summaryEngine: (any SummaryEngine)? = nil,
        computeBackends: [ComputeBackendRegistration] = [],
        dataDirectory: URL
    ) {
        let resolvedSummaryEngine: any SummaryEngine
        let postProcess: PostProcessRegistry
        if let summaryEngine {
            resolvedSummaryEngine = summaryEngine
            postProcess = PostProcessRegistry(textEngine: summaryEngine)
        } else {
            resolvedSummaryEngine = FoundationModelSummaryEngine()
            postProcess = PostProcessRegistry()
        }
        self.database = database
        self.recordings = RecordingRepository(database)
        self.transcripts = TranscriptRepository(database)
        self.artifacts = ArtifactRepository(database)
        self.jobs = JobRepository(database)
        self.stats = StatsRepository(database)
        self.settings = SettingsRepository(database)
        self.persons = PersonRepository(database)
        self.speakers = SpeakerRepository(database)
        self.collections = CollectionRepository(database)
        self.vocabulary = VocabularyRepository(database)
        self.summaries = SummaryRepository(database)
        self.pipelineWrites = PipelineWriteRepository(database)
        self.postProcess = postProcess
        self.summaryEngineAvailable = resolvedSummaryEngine.isAvailable
        self.identity = IdentityService(database)
        self.dataDirectory = dataDirectory
        self.managedAudio = ManagedAudioStore(dataDirectory: dataDirectory)
        precondition(
            Set(computeBackends.map(\.id)).count == computeBackends.count,
            "compute backend registration ids must be unique")
        self.computeBackends = computeBackends
        let bus = JobEventBus()
        self.events = bus
        self.codexSummaries = CodexSummaryBridge(
            database: database, bus: bus, postProcess: postProcess)
        self.orchestrator = JobOrchestrator(
            database: database,
            transcriptionBackend: transcriptionBackend,
            chunkPlanner: chunkPlanner,
            speakerEngine: speakerEngine,
            summaryEngine: resolvedSummaryEngine,
            postProcess: postProcess,
            dataDirectory: dataDirectory,
            bus: bus
        )
    }

    /// Runtime states keyed by stable model-management identity. This remains
    /// deterministic even when two backends report the same immutable modelId.
    public func computeBackendStates() async -> [String: BackendState] {
        await withTaskGroup(of: (String, BackendState).self) { group in
            for registration in computeBackends {
                group.addTask {
                    (
                        registration.id,
                        await registration.backend.state()
                    )
                }
            }
            var states: [String: BackendState] = [:]
            for await (id, state) in group {
                states[id] = state
            }
            return states
        }
    }

    /// Prepares every local model-management backend and any explicitly supplied
    /// runtime backend. Failures are isolated so the local fallback is still
    /// warmed when a remote health check fails.
    public func prepareComputeBackends(
        including runtimeBackends: [ComputeBackendRegistration] = [],
        onPreparing: (String) async -> Void = { _ in }
    ) async -> [ComputeBackendPreparationFailure] {
        var failures: [ComputeBackendPreparationFailure] = []
        for registration in computeBackends + runtimeBackends {
            await onPreparing(registration.id)
            let state = await registration.backend.state()
            do {
                try await registration.backend.prepare()
            } catch {
                failures.append(
                    ComputeBackendPreparationFailure(
                        id: registration.id,
                        modelId: state.modelId,
                        message: error.localizedDescription))
            }
        }
        return failures
    }

    public func releaseComputeBackends() async {
        for registration in computeBackends {
            await registration.backend.release()
        }
    }

    // MARK: - 人工編修（UI 與 API 共用同一條路）
    //
    // 規則：**隱含的自動流程 = preserve；明示且已確認的使用者動作 = 可以 overwrite。**
    //
    // - 任何隱含的自動流程（轉錄後的內建後處理、即時錄音存檔後的排程、重試）一律
    //   `.preserve`，人工結果原封保留；`.preserve` 的護欄在 SQL 層強制
    //   （`SpeakerClusterCleanup` 的三條保留條件、自動指派的 `clusterAssignedBy = 'auto'`
    //   guard、`completeSegmentStep` 的人工列繼承），不是靠應用層自律。
    // - 使用者主動按下「重跑並捨棄人工結果」本身就是人的動作，所以它**應該**能覆寫。
    //   因為破壞性，`.overwrite` 只能來自已在 UI 二次確認過的路徑，
    //   數字由 `manualFootprint(recordingId:)` 提供。
    // - 文字層的 `.overwrite` 可從處理歷程切回（artifact 永遠不刪）；
    //   語者層的 `.overwrite` **不可還原**。兩者的確認文案強度必須不同。

    /// 把單一句子改指派給另一個 cluster（clusterId 傳 nil＝解除指派）。
    public func setSegmentSpeaker(segmentId: String, clusterId: String?) async throws {
        guard try await transcripts.fetchSegment(id: segmentId) != nil else {
            throw MilkTranscribeError.notFound("segment \(segmentId)")
        }
        if let clusterId, try await speakers.fetchCluster(id: clusterId) == nil {
            throw MilkTranscribeError.notFound("cluster \(clusterId)")
        }
        try await speakers.assignSegment(segmentId: segmentId, clusterId: clusterId)
    }

    /// 接受／駁回系統對某句語者的提案，兩者都會把該句鎖成人工結果。
    public func resolveSegmentSuggestion(segmentId: String, accept: Bool) async throws {
        guard try await transcripts.fetchSegment(id: segmentId) != nil else {
            throw MilkTranscribeError.notFound("segment \(segmentId)")
        }
        if accept {
            try await speakers.acceptSuggestion(segmentId: segmentId)
        } else {
            try await speakers.rejectSuggestion(segmentId: segmentId)
        }
    }

    /// 人工修正片段時間邊界。
    public func setSegmentTiming(
        segmentId: String, startTime: Double, endTime: Double
    ) async throws {
        guard try await transcripts.fetchSegment(id: segmentId) != nil else {
            throw MilkTranscribeError.notFound("segment \(segmentId)")
        }
        try await transcripts.updateSegmentTiming(
            id: segmentId, startTime: startTime, endTime: endTime)
    }

    /// 人工替語者改名（傳 nil 還原成自動標籤）。
    public func renameSpeaker(clusterId: String, label: String?) async throws {
        guard try await speakers.fetchCluster(id: clusterId) != nil else {
            throw MilkTranscribeError.notFound("cluster \(clusterId)")
        }
        try await speakers.renameCluster(clusterId: clusterId, label: label)
    }

    /// 模型漏掉某位語者時，人工新增一個空的語者，之後可把句子搬進來。
    public func addSpeaker(
        recordingId: String, label: String
    ) async throws -> SpeakerClusterRecord {
        guard try await recordings.fetch(id: recordingId) != nil else {
            throw MilkTranscribeError.notFound("錄音 \(recordingId)")
        }
        let trimmed = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw MilkTranscribeError.invalidInput("語者名稱不可為空") }
        return try await speakers.createCluster(recordingId: recordingId, label: trimmed)
    }

    // MARK: - 場景與詞彙表

    @discardableResult
    public func ensureDefaultCollection() async throws -> CollectionRecord {
        try await collections.ensureDefaultScene()
    }

    /// 建立使用者場景。預設場景只能由啟動流程的 `ensureDefaultScene` 建立。
    @discardableResult
    public func createCollection(
        name: String, note: String? = nil
    ) async throws -> CollectionRecord {
        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedName.isEmpty else {
            throw MilkTranscribeError.invalidInput("場景名稱不可為空")
        }
        let trimmedNote = note?.trimmingCharacters(in: .whitespacesAndNewlines)
        let collection = CollectionRecord(
            name: trimmedName,
            note: trimmedNote.flatMap { $0.isEmpty ? nil : $0 })
        try await collections.insert(collection)
        return collection
    }

    /// 重新命名一般場景；預設場景的顯示名稱由 UI 在地化，不可寫回資料庫。
    public func renameCollection(id: String, name: String) async throws {
        guard var collection = try await collections.fetch(id: id) else {
            throw MilkTranscribeError.notFound("場景 \(id)")
        }
        guard !collection.isDefault, collection.id != CollectionRecord.defaultId else {
            throw MilkTranscribeError.invalidInput("預設場景不可重新命名")
        }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw MilkTranscribeError.invalidInput("場景名稱不可為空")
        }
        collection.name = trimmed
        try await collections.update(collection)
    }

    /// 刪除一般場景。錄音與人物由既有外鍵語意保留，只解除場景關係。
    public func deleteCollection(id: String) async throws {
        guard let collection = try await collections.fetch(id: id) else {
            throw MilkTranscribeError.notFound("場景 \(id)")
        }
        guard !collection.isDefault, collection.id != CollectionRecord.defaultId else {
            throw MilkTranscribeError.invalidInput("預設場景不可刪除")
        }
        try await collections.delete(id: id)
    }

    /// 把人物預先加入場景；重複加入是冪等操作。
    public func addCollectionMember(
        collectionId: String, personId: String
    ) async throws {
        try await requireCollection(id: collectionId)
        guard try await persons.fetch(id: personId) != nil else {
            throw MilkTranscribeError.notFound("人物 \(personId)")
        }
        try await collections.addMember(
            collectionId: collectionId, personId: personId)
    }

    /// 移除場景中「預先加入」的人物；人物本身與從錄音衍生的場景成員不受影響。
    public func removeCollectionMember(
        collectionId: String, personId: String
    ) async throws {
        try await requireCollection(id: collectionId)
        try await collections.removeMember(
            collectionId: collectionId, personId: personId)
    }

    /// 把錄音放入指定場景；`collectionId == nil` 表示回到預設場景。
    public func setRecordingCollection(
        recordingId: String, collectionId: String?
    ) async throws {
        if let collectionId {
            try await requireCollection(id: collectionId)
        }
        guard try await recordings.fetch(id: recordingId) != nil else {
            throw MilkTranscribeError.notFound("錄音 \(recordingId)")
        }
        try await recordings.setCollection(
            id: recordingId, collectionId: collectionId)
    }

    /// 加入場景 hotword；同一場景的既有詞彙由 repository 保持冪等。
    @discardableResult
    public func addVocabularyTerm(
        collectionId: String, term: String, pinned: Bool = false
    ) async throws -> CollectionVocabularyRecord {
        try await requireCollection(id: collectionId)
        let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw MilkTranscribeError.invalidInput("詞彙不可為空")
        }
        return try await vocabulary.add(
            collectionId: collectionId, term: trimmed, pinned: pinned)
    }

    public func setVocabularyTermPinned(id: String, pinned: Bool) async throws {
        try await requireVocabularyTerm(id: id)
        try await vocabulary.setPinned(id: id, pinned: pinned)
    }

    public func deleteVocabularyTerm(id: String) async throws {
        try await requireVocabularyTerm(id: id)
        try await vocabulary.delete(id: id)
    }

    // MARK: - 人物

    /// 更新人物可由使用者編輯的 profile 欄位，保留 aliases、聲紋與模型 metadata。
    public func updatePersonProfile(
        personId: String, name: String, colorHex: String?
    ) async throws {
        guard try await persons.fetch(id: personId) != nil else {
            throw MilkTranscribeError.notFound("人物 \(personId)")
        }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw MilkTranscribeError.invalidInput("人物名稱不可為空")
        }
        try await persons.updateProfile(
            id: personId, name: trimmed, colorHex: colorHex)
    }

    /// Replaces the complete editable person profile without accepting vector
    /// fields from an API/UI caller. This remains valid for migrated `legacy`
    /// centroids because their immutable provenance is preserved in-place.
    @discardableResult
    public func updatePersonProfile(
        _ profile: PersonRecord
    ) async throws -> PersonRecord {
        var sanitized = profile
        sanitized.name = profile.name.trimmingCharacters(
            in: .whitespacesAndNewlines)
        guard !sanitized.name.isEmpty else {
            throw MilkTranscribeError.invalidInput("人物名稱不可為空")
        }
        sanitized.note = profile.note?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if sanitized.note?.isEmpty == true {
            sanitized.note = nil
        }
        sanitized.aliases = profile.aliases
            .map {
                $0.trimmingCharacters(
                    in: .whitespacesAndNewlines)
            }
            .filter { !$0.isEmpty }
        guard try await persons.updateProfile(sanitized) else {
            throw MilkTranscribeError.notFound("人物 \(profile.id)")
        }
        guard let updated = try await persons.fetch(id: profile.id) else {
            throw MilkTranscribeError.notFound("人物 \(profile.id)")
        }
        return updated
    }

    public func deletePerson(id: String) async throws {
        guard try await persons.fetch(id: id) != nil else {
            throw MilkTranscribeError.notFound("人物 \(id)")
        }
        try await persons.delete(id: id)
    }

    /// 合併人物是不可逆的；來源的聲紋與指派移入目標後刪除來源。
    public func mergePerson(sourceId: String, into targetId: String) async throws {
        guard sourceId != targetId else {
            throw MilkTranscribeError.invalidInput("人物不可合併到自己")
        }
        try await identity.mergePersons(from: sourceId, into: targetId)
    }

    /// Creates or updates the profile representing the current user.
    @discardableResult
    public func upsertSelfPerson(
        name: String,
        aliases: [String]
    ) async throws -> (person: PersonRecord, created: Bool) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw MilkTranscribeError.invalidInput("人物名稱不可為空")
        }
        return try await persons.upsertSelf(name: trimmed, aliases: aliases)
    }

    @discardableResult
    public func assignSpeakerIdentity(
        clusterId: String,
        personId: String?,
        newPersonName: String?
    ) async throws -> String {
        try await identity.assign(
            clusterId: clusterId,
            personId: personId,
            newPersonName: newPersonName)
    }

    public func unassignSpeakerIdentity(clusterId: String) async throws {
        try await identity.unassign(clusterId: clusterId)
    }

    public func ensurePersonColors() async throws {
        try await identity.ensurePersonColors()
    }

    // MARK: - 重跑流程（UI 與 HTTP 共用同一條路，確認語義只有一處）

    /// 重跑後處理。
    ///
    /// `manualOverride` 預設 `.preserve`：人工編修的句子原封保留，自動結果只填補其餘部分。
    /// `.overwrite` 是破壞性的，呼叫前必須先用 `manualFootprint(recordingId:)` 取得數字、
    /// 在 UI 讓使用者明確確認；被捨棄的人工版本仍完整留在逐字稿處理歷程中，
    /// 可用 `selectTextArtifact(transcriptId:artifactId:)` 切回。
    @discardableResult
    public func runPostprocess(
        recordingId: String,
        chain: [String],
        sourceArtifactId: String? = nil,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws -> String {
        try await orchestrator.enqueuePostprocess(
            recordingId: recordingId,
            chain: chain,
            sourceArtifactId: sourceArtifactId,
            manualOverride: manualOverride)
    }

    /// 重跑語者辨識。
    ///
    /// `manualOverride: .overwrite` 會清掉這份錄音全部的人工語者結果
    /// （人工指定的語者、人工新增的 cluster、人工改過的名稱、cluster→人物的指派、
    /// 待處理的提案），而且**不可還原**——語者層沒有版本歷程。
    /// 人物本身、聲紋樣本、逐字稿文字與其人工編修不受影響。
    @discardableResult
    public func runIdentification(
        recordingId: String,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws -> String {
        try await orchestrator.enqueueIdentify(
            recordingId: recordingId,
            manualOverride: manualOverride)
    }

    /// 這份錄音目前有多少人工痕跡——破壞性確認對話框裡那些數字的**唯一**來源。
    /// 沒有它，確認框只能寫「可能會遺失一些東西」，那樣的確認框沒有意義。
    public func manualFootprint(
        recordingId: String
    ) async throws -> PipelineWriteRepository.ManualFootprint {
        try await pipelineWrites.manualFootprint(recordingId: recordingId)
    }

    // MARK: - 任務控制

    /// 取消任務——排隊中與執行中都吃。
    ///
    /// 這是使用者的明示動作，但**不具破壞性**：不回復任何已提交的寫入，也不碰任何
    /// 人工編修欄位，因此**不需要二次確認**（需要確認的是「重跑」）。
    /// 已經寫進去的結果不會因為取消而回復——例如重新轉錄走到落地之後才取消，
    /// 新逐字稿已經生效。
    ///
    /// `.cancellationRequested` 代表取消已送達但 task 還在收斂，呼叫端必須等終態事件
    /// （或 poll `job(id:)`）才知道最終狀態，不能立刻假設可以重新排程。
    @discardableResult
    public func cancelJob(id: String) async throws -> JobCancellationOutcome {
        try await orchestrator.cancel(jobId: id)
    }

    /// 這段錄音目前未完成的任務——給錄音頁／摘要抽屜的停止鈕定位 jobId 用。
    /// `kind` 給定時只找該類型（摘要抽屜傳 `.summarize`）。
    public func activeJob(
        recordingId: String,
        kind: JobRecord.Kind? = nil
    ) async throws -> JobRecord? {
        try await jobs.unfinished().first {
            $0.recordingId == recordingId
                && (kind == nil || $0.kind == kind)
        }
    }

    // MARK: - 遠端運算的資料外送告知

    /// 已被使用者確認過的遠端 host。
    ///
    /// 存 host 字串而不是布林是刻意的：使用者確認了 A 服務、之後把 URL 改成 B 服務，
    /// 布林值會讓 B 直接生效。
    public static let remoteEgressAcknowledgedHostKey =
        "compute.transcription.remote.egressAcknowledgedHost"

    /// 全部場景的外送告知（設定頁用）。
    public func remoteEgressDisclosure(
        for endpoint: RemoteEgressEndpoint
    ) async throws -> RemoteEgressDisclosure {
        try await RemoteEgressDisclosureBuilder(database: database)
            .disclosure(for: endpoint)
    }

    /// 單一場景的外送告知（錄音層級用）。`collectionId == nil` 解讀為預設場景。
    public func remoteEgressDisclosure(
        for endpoint: RemoteEgressEndpoint,
        collectionId: String?
    ) async throws -> RemoteEgressDisclosure {
        try await RemoteEgressDisclosureBuilder(database: database)
            .disclosure(for: endpoint, collectionId: collectionId)
    }

    public func remoteEgressAcknowledgedHost() async throws -> String? {
        try await settings.get(Self.remoteEgressAcknowledgedHostKey)
    }

    /// 記錄使用者已確認外送內容。
    ///
    /// 呼叫端規則（App lane 必須遵守）：
    /// 1. 啟用遠端轉錄之前必須先呼叫這裡。
    /// 2. 開機從 DB 還原設定時必須先 `remoteEgressIsAcknowledged(host:)`；沒過就
    ///    **不得**把 preferred backend 裝上去，並要設一個可見的錯誤讓使用者重新確認。
    ///    確認是給「人」的，不是給設定值的——隱含的還原流程不得替使用者做出「同意外送」
    ///    這個決定。
    /// 3. 換 host 即作廢（比對的是 host 字串）。
    /// 4. 停用遠端運算時**不清除**紀錄（只是暫時關掉，重開同一個 host 不必再問一次）；
    ///    要清除得明確呼叫 `clearRemoteEgressAcknowledgement()`。
    public func acknowledgeRemoteEgress(host: String) async throws {
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw MilkTranscribeError.invalidInput("遠端主機不可為空")
        }
        try await settings.set(
            Self.remoteEgressAcknowledgedHostKey, trimmed.lowercased())
    }

    public func clearRemoteEgressAcknowledgement() async throws {
        try await settings.set(Self.remoteEgressAcknowledgedHostKey, nil)
    }

    public func remoteEgressIsAcknowledged(host: String) async throws -> Bool {
        guard let acknowledged = try await remoteEgressAcknowledgedHost() else {
            return false
        }
        return acknowledged
            == host.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// 未確認就丟 `MilkTranscribeError.invalidInput`。
    public func requireRemoteEgressAcknowledgement(host: String) async throws {
        guard try await remoteEgressIsAcknowledged(host: host) else {
            throw MilkTranscribeError.invalidInput(
                "使用遠端運算前必須先確認會離開本機的資料內容（\(host)）")
        }
    }

    // MARK: - Settings and job maintenance

    public func setSetting(_ key: String, value: String?) async throws {
        try await settings.set(key, value)
    }

    public func setSettings(_ values: [String: String?]) async throws {
        try await settings.set(values)
    }

    public func setting(_ key: String) async throws -> String? {
        try await settings.get(key)
    }

    public func settingInt(
        _ key: String,
        default defaultValue: Int
    ) async throws -> Int {
        try await settings.int(key, default: defaultValue)
    }

    public func settingDouble(
        _ key: String,
        default defaultValue: Double
    ) async throws -> Double {
        try await settings.double(key, default: defaultValue)
    }

    @discardableResult
    public func deleteFinishedJobs() async throws -> Int {
        try await jobs.deleteFinished()
    }

    // MARK: - UI queries

    public func listRecordings(limit: Int = 200) async throws -> [RecordingRecord] {
        try await recordings.list(limit: limit)
    }

    public func listPersons(includeArchived: Bool = false) async throws -> [PersonRecord] {
        try await persons.list(includeArchived: includeArchived)
    }

    public func speakerClusters(recordingId: String) async throws -> [SpeakerClusterRecord] {
        try await speakers.clusters(recordingId: recordingId)
    }

    public func listJobs(limit: Int = 100) async throws -> [JobRecord] {
        try await jobs.list(limit: limit)
    }

    public func unfinishedJobs() async throws -> [JobRecord] {
        try await jobs.unfinished()
    }

    public func job(id: String) async throws -> JobRecord? {
        try await jobs.fetch(id: id)
    }

    public func transcriptSegments(
        transcriptId: String,
        offset: Int = 0,
        limit: Int? = nil
    ) async throws -> [SegmentRecord] {
        try await transcripts.segments(
            transcriptId: transcriptId,
            offset: offset,
            limit: limit)
    }

    public func listCollections() async throws -> [CollectionRecord] {
        try await collections.list()
    }

    public func collectionAppearingMembers(
        collectionId: String
    ) async throws -> [CollectionRepository.AppearingMember] {
        try await collections.appearingCounts(collectionId: collectionId)
    }

    public func collectionMemberIds(collectionId: String) async throws -> [String] {
        try await collections.memberIds(collectionId: collectionId)
    }

    public func vocabularyTerms(
        collectionId: String
    ) async throws -> [CollectionVocabularyRecord] {
        try await vocabulary.list(collectionId: collectionId)
    }

    public func statsOverview() async throws -> StatsOverview {
        try await stats.overview()
    }

    public func personStats(collectionId: String? = nil) async throws -> [PersonStats] {
        try await stats.personStats(collectionId: collectionId)
    }

    public func embeddingSpace(personIds: [String]) async throws -> EmbeddingSpaceResult {
        try await identity.embeddingSpace(personIds: personIds)
    }

    public func summaries(recordingId: String) async throws -> [SummaryRecord] {
        try await summaries.list(recordingId: recordingId)
    }

    public func managedAudioURLs(
        recordingId: String
    ) throws -> (audio: URL, peaks: URL) {
        (
            try managedAudio.resolve(AudioRef(recordingId: recordingId)),
            managedAudio.peaksURL(for: recordingId)
        )
    }

    // MARK: - 逐字稿人工文字

    /// 建立新的人工編修版本；`text == nil` 表示把該句還原成父版本文字。
    @discardableResult
    public func setSegmentText(
        segmentId: String,
        text: String?
    ) async throws -> TextArtifactRecord {
        guard try await transcripts.fetchSegment(id: segmentId) != nil else {
            throw MilkTranscribeError.notFound("segment \(segmentId)")
        }
        return try await artifacts.createHumanEdit(segmentId: segmentId, text: text)
    }

    /// 這份逐字稿的完整版本歷程（含被 `.overwrite` 捨棄的人工編修版本——
    /// artifact 永遠不刪，這是「人工結果永遠救得回來」的實作基礎）。
    public func textArtifacts(transcriptId: String) async throws -> [TextArtifactRecord] {
        try await artifacts.artifacts(transcriptId: transcriptId)
    }

    /// 目前啟用中的 segment-set artifact id（處理歷程的「目前版本」標記用）。
    public func activeArtifactId(transcriptId: String) async throws -> String? {
        guard let transcript = try await transcripts.fetchTranscript(id: transcriptId)
        else {
            throw MilkTranscribeError.notFound("transcript \(transcriptId)")
        }
        return transcript.activeArtifactId
    }

    public func textArtifact(id: String) async throws -> TextArtifactRecord? {
        try await artifacts.artifact(id: id)
    }

    /// 切到某個歷史版本。這也是 `.overwrite` 之後救回人工編修的唯一路徑：
    /// 切回去之後 `textCurrent` 與 `textCurrentIsEdited` 會完全復原，
    /// 下一次 `.preserve` 的 run 也會以它為基準保留人工列。
    public func selectTextArtifact(
        transcriptId: String,
        artifactId: String
    ) async throws {
        try await artifacts.setActive(
            transcriptId: transcriptId, artifactId: artifactId)
    }

    /// 這份逐字稿的處理歷程（每次 run 的 recipe／狀態／manualOverride）。
    public func processingRuns(
        transcriptId: String
    ) async throws -> [ProcessingRunRecord] {
        try await artifacts.runs(transcriptId: transcriptId)
    }

    // MARK: - 錄音刪除與檔案清掃（UI 與 API 共用同一條路）

    /// 刪除錄音：DB cascade（逐字稿／segments／clusters／摘要）＋磁碟上的音訊副本與 peaks。
    /// 人物與聲紋樣本刻意保留（跨錄音身分不受影響）。
    ///
    /// 刪除前先取消這份錄音尚未完成的任務：留著會讓一個正在跑的 pipeline 對著已經
    /// 不存在的錄音寫入，最後只是變成一則看不懂的失敗訊息。
    public func deleteRecording(id: String) async throws {
        guard try await recordings.fetch(id: id) != nil else {
            throw MilkTranscribeError.jobNotFound("錄音 \(id)")
        }
        for job in try await jobs.unfinished()
        where job.recordingId == id {
            _ = try? await orchestrator.cancel(jobId: job.id)
        }
        try await recordings.delete(id: id)
        for url in [
            managedAudio.audioURL(for: id),
            managedAudio.peaksURL(for: id),
        ] {
            try? FileManager.default.removeItem(at: url)
        }
    }

    /// 清掉 audio/、peaks/ 下沒有對應 DB row 的孤兒檔。回傳清除數量。
    ///
    /// 路徑一律向 `ManagedAudioStore` 取得——它是 on-disk layout 的單一事實來源，
    /// 自己拼一次字串就會在下次改版面時靜默失效（掃了不存在的目錄、回傳 0）。
    @discardableResult
    public func cleanupOrphanFiles() async throws -> Int {
        let validIds = Set(try await recordings.allIds())
        var removed = 0
        for (directory, ext) in [
            (managedAudio.audioDirectory, "wav"),
            (managedAudio.peaksDirectory, "peaks"),
        ] {
            guard
                let files = try? FileManager.default.contentsOfDirectory(
                    at: directory, includingPropertiesForKeys: nil,
                    options: [.skipsHiddenFiles])
            else { continue }
            for file in files where file.pathExtension == ext {
                let stem = file.deletingPathExtension().lastPathComponent
                if !validIds.contains(stem) {
                    try? FileManager.default.removeItem(at: file)
                    removed += 1
                }
            }
        }
        return removed
    }

    private func requireCollection(id: String) async throws {
        guard try await collections.fetch(id: id) != nil else {
            throw MilkTranscribeError.notFound("場景 \(id)")
        }
    }

    private func requireVocabularyTerm(id: String) async throws {
        guard try await vocabulary.fetch(id: id) != nil else {
            throw MilkTranscribeError.notFound("詞彙 \(id)")
        }
    }
}
