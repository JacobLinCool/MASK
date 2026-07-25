import AppKit
import Foundation
import MaskCore
import MaskData
import MaskEngine
import MaskServer
import Observation

/// App 全域狀態：包 MaskServices、訂閱 job 事件、快取列表資料。
@MainActor
@Observable
final class AppModel {
    let services: MaskServices
    let live: LiveSessionManager
    private var server: MaskHTTPServer?
    var serverPort: UInt16?

    // MARK: 即時錄音狀態
    var liveState: LiveSessionState = .idle
    var liveLevel: Double = 0
    var liveTurns: [LiveTurn] = []
    var liveError: String?

    struct LiveTurn: Identifiable {
        var id: Int
        var atSeconds: Double
        var segments: [MossSegment] = []
        var personName: String?
        var confidence: Double?
    }

    enum SidebarSelection: Hashable {
        case live
        case people
        case collections
        case stats
        case jobs
        case recording(String)
    }

    var recordings: [RecordingRecord] = []
    var sidebarSelection: SidebarSelection?
    var initError: String?
    /// 首次啟動 onboarding（收集名字＋別稱 → self 人物，種進 hotword）
    var showOnboarding = false
    /// 摘要抽屜開闔（放 AppModel 讓 RootView 能協調側欄收合）
    var summaryVisible = false
    var summaryProvider: SummaryProvider = .local

    var selectedRecordingId: String? {
        get {
            if case .recording(let id) = sidebarSelection { return id }
            return nil
        }
        set { sidebarSelection = newValue.map { .recording($0) } }
    }

    var persons: [PersonRecord] = []
    /// recordingId → clusters
    var speakersCache: [String: [SpeakerClusterRecord]] = [:]

    /// jobId → 進度（含轉錄途中逐段長出的 partial segments）
    var activeJobs: [String: JobProgress] = [:]
    /// recordingId → jobId（讓 detail 視圖找到自己的進行中任務）
    var jobForRecording: [String: String] = [:]
    /// transcriptId → segments 快取
    private var segmentsCache: [String: [SegmentRecord]] = [:]

    struct JobProgress {
        var state: JobRecord.State
        var fraction: Double
        var detail: String?
        var recordingId: String
        var partialSegments: [MossSegment] = []
        var errorMessage: String?
    }

    init() {
        do {
            let database = try AppDatabase(path: AppDatabase.defaultPath())
            let transcriber = MossTranscriber()
            let speakerEngine = HybridSpeakerAttributionEngine()
            let summaryEngine = MLXLMSummaryEngine()
            PostProcessRegistry.registerTextEngine(summaryEngine)
            let services = MaskServices(
                database: database,
                engine: transcriber,
                speakerEngine: speakerEngine,
                summaryEngine: summaryEngine,
                dataDirectory: AppDatabase.defaultDataDirectory()
            )
            self.services = services
            self.live = LiveSessionManager(
                services: services, transcriber: transcriber, speakerEngine: speakerEngine)
            self.transcriberRef = transcriber
            self.speakerEngineRef = speakerEngine
        } catch {
            fatalError("資料庫初始化失敗：\(error)")
        }
        Task {
            await self.observeJobEvents()
        }
        Task {
            // 收拾上一個 session 留下的未完成任務（否則任務中心永遠轉圈圈）
            await self.services.orchestrator.recoverInterruptedJobs()
            await self.reloadRecordings()
            // 舊資料的人物補上持久配色（冪等）
            try? await self.services.identity.ensurePersonColors()
            // 確保預設場景存在（每段錄音至少歸屬於它，也是 hotword 詞彙表的落腳處）
            _ = try? await self.services.collections.ensureDefaultScene()
            await self.reloadPersons()
            await self.loadSummaryProvider()
            // 首次啟動：還沒跑過 onboarding 就跳出快速設定（種下使用者名字/別稱當 hotword）
            let onboarded =
                (try? await self.services.settings.get(
                    SettingsRepository.Key.onboardingCompleted)) == "1"
            if !onboarded { self.showOnboarding = true }
            // 清掉過去刪除洩漏的孤兒音訊/peaks 檔
            try? await self.services.cleanupOrphanFiles()
        }
        Task {
            await self.startServer()
        }
    }

    private func loadSummaryProvider() async {
        let raw = try? await services.settings.get(SettingsRepository.Key.summaryProvider)
        summaryProvider = raw.flatMap(SummaryProvider.init(rawValue:)) ?? .local
    }

    func setSummaryProvider(_ provider: SummaryProvider) {
        summaryProvider = provider
        Task {
            try? await services.settings.set(
                SettingsRepository.Key.summaryProvider, provider.rawValue)
        }
    }

    var canGenerateSummary: Bool {
        switch summaryProvider {
        case .local: return services.summaryEngineAvailable
        case .codex: return serverPort != nil
        }
    }

    /// 依設定啟動內建或 Codex 摘要；Codex deep link 只預填 prompt，送出仍由使用者確認。
    func generateSummary(recordingId: String, template: SummaryTemplate) async throws -> String {
        switch summaryProvider {
        case .local:
            return try await services.orchestrator.enqueueSummarize(
                recordingId: recordingId, template: template)
        case .codex:
            guard let serverPort,
                let baseURL = URL(string: "http://127.0.0.1:\(serverPort)")
            else {
                throw MaskError.liveSession(String(localized: "本機 HTTP server 尚未啟動"))
            }
            let launch = try await services.codexSummaries.start(
                recordingId: recordingId, template: template)
            guard let deepLink = launch.deepLink(baseURL: baseURL),
                NSWorkspace.shared.open(deepLink)
            else {
                try? await services.codexSummaries.fail(
                    jobId: launch.jobId,
                    token: launch.capabilityToken,
                    failure: CodexSummaryFailure(message: String(localized: "無法開啟 Codex App")))
                throw MaskError.liveSession(
                    String(localized: "無法開啟 Codex App，請確認已安裝最新版 ChatGPT/Codex"))
            }
            return launch.jobId
        }
    }

    /// 內嵌 HTTP API：port/token 讀 settings（未設走預設 27121、無驗證）。
    private func startServer() async {
        do {
            let portSetting = try await services.settings.int(
                SettingsRepository.Key.serverPort, default: 27121)
            let token = try await services.settings.get(SettingsRepository.Key.serverToken)
            let server = MaskHTTPServer(
                services: services,
                configuration: ServerConfiguration(port: UInt16(portSetting), token: token),
                live: live)
            try await server.start()
            self.server = server
            self.serverPort = await server.boundPort
        } catch {
            initError = String(localized: "HTTP server 啟動失敗：\(error.localizedDescription)")
        }
    }

    // MARK: - 資料載入

    func reloadRecordings() async {
        do {
            recordings = try await services.recordings.list()
        } catch {
            initError = String(localized: "讀取錄音列表失敗：\(error.localizedDescription)")
        }
    }

    func reloadPersons() async {
        persons = (try? await services.persons.list()) ?? []
    }

    // MARK: Onboarding

    /// 建立/更新「我」這個人物（名字＋別稱，會成為每段錄音預設的 hotword），並標記 onboarding 完成。
    func completeOnboarding(name: String, aliases: [String]) async {
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanAliases =
            aliases
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        if !cleanName.isEmpty {
            _ = try? await services.persons.upsertSelf(name: cleanName, aliases: cleanAliases)
            try? await services.identity.ensurePersonColors()
            await reloadPersons()
        }
        try? await services.settings.set(SettingsRepository.Key.onboardingCompleted, "1")
    }

    /// 略過 onboarding：只記下已完成，不建立人物。
    func skipOnboarding() async {
        try? await services.settings.set(SettingsRepository.Key.onboardingCompleted, "1")
    }

    func speakers(for recordingId: String, refresh: Bool = false) async -> [SpeakerClusterRecord] {
        if !refresh, let cached = speakersCache[recordingId] { return cached }
        let clusters = (try? await services.speakers.clusters(recordingId: recordingId)) ?? []
        speakersCache[recordingId] = clusters
        return clusters
    }

    /// 此錄音是否有進行中的摘要任務（抽屜重開時接上進度用）。
    func activeSummarizeJob(recordingId: String) async -> JobRecord? {
        let unfinished = (try? await services.jobs.unfinished()) ?? []
        return unfinished.first { $0.kind == .summarize && $0.recordingId == recordingId }
    }

    /// 刪除錄音（DB＋磁碟檔案）；人物與聲紋保留。
    func deleteRecording(_ recording: RecordingRecord) async {
        do {
            try await services.deleteRecording(id: recording.id)
            speakersCache.removeValue(forKey: recording.id)
            if let transcriptId = recording.activeTranscriptId {
                segmentsCache.removeValue(forKey: transcriptId)
            }
            if selectedRecordingId == recording.id {
                sidebarSelection = nil
            }
            await reloadRecordings()
        } catch {
            initError = String(localized: "刪除失敗：\(error.localizedDescription)")
        }
    }

    /// 指派 cluster → 人物（personId 或 newPersonName 擇一），回寫聲紋並刷新。
    func assignSpeaker(
        clusterId: String, recordingId: String, personId: String?, newPersonName: String?
    ) async {
        do {
            _ = try await services.identity.assign(
                clusterId: clusterId, personId: personId, newPersonName: newPersonName)
            speakersCache.removeValue(forKey: recordingId)
            await reloadPersons()
        } catch {
            initError = String(localized: "指派失敗：\(error.localizedDescription)")
        }
    }

    func unassignSpeaker(clusterId: String, recordingId: String) async {
        try? await services.identity.unassign(clusterId: clusterId)
        speakersCache.removeValue(forKey: recordingId)
    }

    // MARK: 人工編修（自動結果一律可被覆寫，且覆寫不會被重跑蓋掉）

    /// 改單一句子的語者（clusterId 傳 nil＝解除指派）。
    func setSegmentSpeaker(
        segmentId: String, clusterId: String?, recording: RecordingRecord
    ) async {
        do {
            try await services.setSegmentSpeaker(segmentId: segmentId, clusterId: clusterId)
            invalidateTranscript(of: recording)
        } catch {
            initError = String(localized: "變更語者失敗：\(error.localizedDescription)")
        }
    }

    /// 接受／駁回系統對某句語者的提案。
    func resolveSegmentSuggestion(
        segmentId: String, accept: Bool, recording: RecordingRecord
    ) async {
        do {
            try await services.resolveSegmentSuggestion(segmentId: segmentId, accept: accept)
            invalidateTranscript(of: recording)
        } catch {
            initError = String(localized: "處理建議失敗：\(error.localizedDescription)")
        }
    }

    /// 人工替語者改名（label 傳 nil＝還原自動標籤）。
    func renameSpeaker(clusterId: String, label: String?, recordingId: String) async {
        do {
            try await services.renameSpeaker(clusterId: clusterId, label: label)
            speakersCache.removeValue(forKey: recordingId)
        } catch {
            initError = String(localized: "改名失敗：\(error.localizedDescription)")
        }
    }

    /// 人工新增語者（模型漏掉某人時）。
    @discardableResult
    func addSpeaker(recordingId: String, label: String) async -> SpeakerClusterRecord? {
        do {
            let cluster = try await services.addSpeaker(recordingId: recordingId, label: label)
            speakersCache.removeValue(forKey: recordingId)
            return cluster
        } catch {
            initError = String(localized: "新增語者失敗：\(error.localizedDescription)")
            return nil
        }
    }

    private func invalidateTranscript(of recording: RecordingRecord) {
        speakersCache.removeValue(forKey: recording.id)
        if let transcriptId = recording.activeTranscriptId {
            segmentsCache.removeValue(forKey: transcriptId)
        }
    }

    func personName(_ personId: String?) -> String? {
        guard let personId else { return nil }
        return persons.first { $0.id == personId }?.name
    }

    // MARK: - 模型管理

    /// 保留具體型別參照供載卸模型（services.engine 是 protocol）。
    private var transcriberRef: MossTranscriber?
    private var speakerEngineRef: HybridSpeakerAttributionEngine?

    func registerEngines(
        transcriber: MossTranscriber,
        speakerEngine: HybridSpeakerAttributionEngine
    ) {
        transcriberRef = transcriber
        speakerEngineRef = speakerEngine
    }

    func preloadModels() async {
        try? await transcriberRef?.preload()
        try? await speakerEngineRef?.preload()
    }

    func unloadModels() async {
        await transcriberRef?.unload()
        await speakerEngineRef?.unload()
    }

    // MARK: - 即時錄音

    func startLive(source: LiveAudioSource = .microphone, collectionId: String? = nil) async {
        liveError = nil
        liveTurns = []
        do {
            _ = try await live.start(collectionId: collectionId, source: source)
            guard let events = await live.subscribe() else { return }
            Task {
                for await event in events {
                    self.handleLiveEvent(event)
                }
            }
        } catch {
            liveError = (error as? LocalizedError)?.errorDescription ?? "\(error)"
            liveState = .idle
        }
    }

    func stopLive() async {
        do {
            let recordingId = try await live.stop()
            await reloadRecordings()
            sidebarSelection = .recording(recordingId)
            liveState = .idle
            liveLevel = 0
        } catch {
            liveError = (error as? LocalizedError)?.errorDescription ?? "\(error)"
        }
    }

    func cancelLive() async {
        await live.cancel()
        liveState = .idle
        liveLevel = 0
        liveTurns = []
    }

    /// 回到即時錄音頁時，若沒有進行中的 session（上一段已存檔或已放棄），恢復到初始空白狀態。
    /// 進行中的錄音（listening/inTurn…）不受影響。
    func resetLiveViewIfInactive() {
        guard liveState == .idle || liveState == .done else { return }
        liveState = .idle
        liveTurns = []
        liveError = nil
        liveLevel = 0
    }

    private func handleLiveEvent(_ event: LiveEvent) {
        switch event {
        case .stateChanged(let state):
            liveState = state
        case .level(let value):
            liveLevel = value
        case .turnStarted(let turnId, let atSeconds):
            liveTurns.append(LiveTurn(id: turnId, atSeconds: atSeconds))
        case .turnFinal(let turnId, let segments, _, let personName, let confidence):
            if let index = liveTurns.firstIndex(where: { $0.id == turnId }) {
                liveTurns[index].segments = segments
                liveTurns[index].personName = personName
                liveTurns[index].confidence = confidence
            } else {
                liveTurns.append(
                    LiveTurn(
                        id: turnId, atSeconds: segments.first?.start ?? 0,
                        segments: segments, personName: personName, confidence: confidence))
            }
        case .failed(let message):
            liveError = message
        case .saved:
            break
        }
    }

    func segments(for recording: RecordingRecord, refresh: Bool = false) async -> [SegmentRecord] {
        guard let transcriptId = recording.activeTranscriptId else { return [] }
        if !refresh, let cached = segmentsCache[transcriptId] { return cached }
        do {
            let segments = try await services.transcripts.segments(transcriptId: transcriptId)
            segmentsCache[transcriptId] = segments
            return segments
        } catch {
            return []
        }
    }

    // MARK: - 操作

    func transcribe(fileURL: URL) async {
        do {
            let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
                fileURL: fileURL)
            activeJobs[jobId] = JobProgress(
                state: .queued, fraction: 0, detail: nil, recordingId: recordingId)
            jobForRecording[recordingId] = jobId
            await reloadRecordings()
            selectedRecordingId = recordingId
        } catch {
            initError = String(localized: "無法建立轉錄任務：\(error.localizedDescription)")
        }
    }

    /// 重新轉錄：pipeline 從頭重跑。逐字稿（含人工編修）、聲紋 embeddings、
    /// 語者分群與指派全部重置；人物與 voiceprints 保留，新結果自動再比對。
    func retranscribe(_ recording: RecordingRecord) async {
        do {
            let jobId = try await services.orchestrator.enqueueRetranscribe(
                recordingId: recording.id)
            activeJobs[jobId] = JobProgress(
                state: .queued, fraction: 0, detail: nil, recordingId: recording.id)
            jobForRecording[recording.id] = jobId
        } catch {
            initError = String(localized: "無法建立重新轉錄任務：\(error.localizedDescription)")
        }
    }

    /// 重跑語者辨識：抽聲紋→分群→比對人物，建立可指派的 cluster。
    /// 舊版（未接聲紋引擎）轉錄的錄音沒有 cluster，靠這個補算。
    func reidentify(_ recording: RecordingRecord) async {
        do {
            let jobId = try await services.orchestrator.enqueueIdentify(
                recordingId: recording.id)
            activeJobs[jobId] = JobProgress(
                state: .queued, fraction: 0, detail: nil, recordingId: recording.id)
            jobForRecording[recording.id] = jobId
        } catch {
            initError = String(localized: "無法建立辨識任務：\(error.localizedDescription)")
        }
    }

    func runPostprocess(recording: RecordingRecord, chain: [String]) async {
        do {
            let jobId = try await services.orchestrator.enqueuePostprocess(
                recordingId: recording.id, chain: chain)
            activeJobs[jobId] = JobProgress(
                state: .queued, fraction: 0, detail: nil, recordingId: recording.id)
            jobForRecording[recording.id] = jobId
        } catch {
            initError = String(localized: "無法建立後處理任務：\(error.localizedDescription)")
        }
    }

    /// 存 segment 人工編修（nil＝還原）。回傳更新後的列表供視圖刷新。
    func saveSegmentEdit(
        segment: SegmentRecord, textEdited: String?
    ) async -> [SegmentRecord] {
        try? await services.transcripts.updateSegmentText(
            id: segment.id, textEdited: textEdited)
        segmentsCache.removeValue(forKey: segment.transcriptId)
        if let recording = recordings.first(where: {
            $0.activeTranscriptId == segment.transcriptId
        }) {
            return await segments(for: recording)
        }
        return []
    }

    // MARK: - 事件

    private func observeJobEvents() async {
        let stream = await services.events.subscribe()
        for await event in stream {
            switch event {
            case .stateChanged(let jobId, let state, _):
                activeJobs[jobId]?.state = state
            case .progress(let jobId, let fraction, let detail):
                activeJobs[jobId]?.fraction = fraction
                if let detail { activeJobs[jobId]?.detail = detail }
            case .partialSegments(let jobId, let segments):
                activeJobs[jobId]?.partialSegments.append(contentsOf: segments)
            case .summaryToken:
                break  // 摘要抽屜自己訂閱
            case .completed(let jobId, let recordingId, let transcriptId):
                activeJobs[jobId] = nil
                jobForRecording[recordingId] = nil
                segmentsCache.removeValue(forKey: transcriptId)
                speakersCache.removeValue(forKey: recordingId)
                await reloadRecordings()
                await reloadPersons()
            case .failed(let jobId, let message):
                activeJobs[jobId]?.errorMessage = message
                activeJobs[jobId]?.state = .failed
            }
        }
    }

    var currentJob: JobProgress? {
        guard let selectedRecordingId,
            let jobId = jobForRecording[selectedRecordingId]
        else { return nil }
        return activeJobs[jobId]
    }

    var selectedRecording: RecordingRecord? {
        recordings.first { $0.id == selectedRecordingId }
    }
}
