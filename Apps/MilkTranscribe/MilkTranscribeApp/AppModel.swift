import AppKit
import Foundation
import MilkTranscribeCore
import MilkTranscribeData
import MilkTranscribeEngine
import MilkTranscribeRemote
import MilkTranscribeServer
import Observation

/// App 全域狀態：包 MilkTranscribeServices、訂閱 job 事件、快取列表資料。
@MainActor
@Observable
final class AppModel {
    let services: MilkTranscribeServices
    let live: LiveSessionManager
    private let transcriptionRouter: PreferredTranscriptionBackend
    private let sessionStartedAt = Date()
    private var configuredRemoteBackend: RemoteTranscriptionBackend?
    private var server: MilkTranscribeHTTPServer?
    var serverPort: UInt16?
    var startupReady = false

    // MARK: 即時錄音狀態
    var liveState: LiveSessionState = .idle
    var liveLevel: Double = 0
    var liveTurns: [LiveTurn] = []
    var liveError: String?
    /// 即時錄音因為本機 GPU 被批次工作佔住而進不去。這不是一般錯誤——使用者
    /// 有三個可行動的選項（取消那個工作／改用遠端運算／稍後再試），由 LiveView 呈現。
    var liveAdmissionBlock: LiveAdmissionBlock?

    struct LiveAdmissionBlock: Identifiable, Equatable {
        /// 佔用者的標籤（"moss.chunk"、"summary.generate" 之類）。
        var holderLabel: String
        /// 找得到的話就是那個正在跑的任務，讓使用者可以直接取消它。
        var blockingJob: JobRecord?
        var id: String { "\(holderLabel)|\(blockingJob?.id ?? "-")" }

        static func == (lhs: LiveAdmissionBlock, rhs: LiveAdmissionBlock) -> Bool {
            lhs.id == rhs.id
        }
    }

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
    var errorMessage: String?
    /// 由選單列或其他非 RootView 入口要求開啟音訊檔案面板。
    /// 用遞增 token 而不是 Bool，確保連續兩次命令都能被觀察到。
    var audioImportRequest = 0
    /// 首次啟動 onboarding（收集名字＋別稱 → self 人物，種進 hotword）
    var showOnboarding = false
    /// 摘要抽屜開闔（放 AppModel 讓 RootView 能協調側欄收合）
    var summaryVisible = false
    var summaryProvider: SummaryProvider = .local
    /// 新錄音完成後自動套用的後處理；設定頁與錄音頁的「依設定重新處理」共用。
    var automaticPostProcessConfiguration = PostProcessConfiguration.default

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
    /// recordingId → 最近一次失敗（讓錄音頁顯示錯誤並提供重試）。
    /// **失敗的任務一定要離開 `activeJobs`**，否則 `currentJob` 永遠非 nil，
    /// 錄音頁會卡在轉錄中畫面、工具列全部 disabled，只能重啟 app。
    var failedJobs: [String: FailedJob] = [:]
    /// 已送出取消、還在收斂的任務（UI 顯示「停止中…」並鎖住取消鈕）。
    var cancelingJobs: Set<String> = []
    /// 已知進終態的任務。fire-and-forget 的 progress callback 可能在終態之後才送達，
    /// 忽略它們才不會讓 UI 狀態往回跳。只保留最近的一批，避免無上限成長。
    private var finishedJobIds: [String] = []
    private var finishedJobIdSet: Set<String> = []
    /// transcriptId → segments 快取
    private var segmentsCache: [String: [SegmentRecord]] = [:]

    struct JobProgress {
        var state: JobRecord.State
        var fraction: Double
        var detail: String?
        var recordingId: String
        var kind: JobRecord.Kind
        var retry: RetryAction?
        var partialPreview = PartialSegmentPreview()

        var partialSegments: [MossSegment] {
            partialPreview.segments
        }
    }

    /// 失敗任務怎麼重跑——重試時要走的路徑與當初的參數。
    ///
    /// `manualOverride` 一定要跟著 payload 一起重建：一個當初以 `.overwrite` 送出的
    /// 任務，重試時同樣是破壞性的，必須再問一次。
    enum RetryAction: Sendable, Equatable {
        case retranscribe
        case identify(manualOverride: ManualOverridePolicy)
        case postprocess(
            chain: [String], sourceArtifactId: String?,
            manualOverride: ManualOverridePolicy)

        /// 重新轉錄會清掉整份逐字稿（含人工編修與整棵 lineage）。只有在錄音
        /// 「已經有逐字稿」時才是破壞性的——首次轉錄失敗的重試沒有東西可以毀。
        /// 後處理與辨識則只有 `.overwrite` 會覆寫人工結果。
        func isDestructive(hasTranscript: Bool) -> Bool {
            switch self {
            case .retranscribe: return hasTranscript
            case .identify(let policy): return policy == .overwrite
            case .postprocess(_, _, let policy): return policy == .overwrite
            }
        }
    }

    struct FailedJob: Identifiable, Equatable {
        var id: String
        var kind: JobRecord.Kind
        var recordingId: String
        var message: String
        var retry: RetryAction?
    }

    init() {
        do {
            let database = try AppDatabase(path: AppDatabase.defaultPath())
            let dataDirectory = AppDatabase.defaultDataDirectory()
            // 當機／強制結束會在 dataDirectory/tmp/remote-uploads 留下 multipart
            // 暫存檔（一份可達數百 MB）。必須在建立任何 backend 之前清掉。
            URLSessionChunkTransport.purgeUploadScratch(dataDirectory: dataDirectory)
            // 所有 MLX 引擎的 inferenceLane 預設就是 LocalInferenceLane.shared，
            // 共享互斥不需要 composition root 做任何 wiring；這裡刻意不傳參數，
            // 免得哪天有人「補上」一條各自獨立的 lane，互斥就悄悄失效了。
            let transcriber = MossTranscriber()
            let localTranscriptionBackend = LocalMossTranscriptionBackend(
                transcriber: transcriber,
                dataDirectory: dataDirectory)
            let transcriptionRouter = PreferredTranscriptionBackend(
                fallback: localTranscriptionBackend)
            let speakerEngine = HybridSpeakerAttributionEngine()
            let summaryEngine = try MLXLMSummaryEngine()
            let vadBackend = LocalVADBackend()
            let smartTurnBackend = LocalSmartTurnBackend()
            let services = MilkTranscribeServices(
                database: database,
                transcriptionBackend: transcriptionRouter,
                speakerEngine: speakerEngine,
                summaryEngine: summaryEngine,
                computeBackends: [
                    ComputeBackendRegistration(
                        id: "moss", backend: localTranscriptionBackend),
                    ComputeBackendRegistration(
                        id: "fluid", backend: speakerEngine),
                    ComputeBackendRegistration(
                        id: "silero", backend: vadBackend),
                    ComputeBackendRegistration(
                        id: "smartturn", backend: smartTurnBackend),
                    ComputeBackendRegistration(
                        id: "bonsai", backend: summaryEngine),
                ],
                dataDirectory: dataDirectory
            )
            self.services = services
            self.transcriptionRouter = transcriptionRouter
            let liveRuntime = LocalLiveRuntime(
                transcriber: transcriber,
                speakerEngine: speakerEngine,
                vadBackend: vadBackend,
                smartTurnBackend: smartTurnBackend)
            self.live = LiveSessionManager(
                services: services,
                runtime: liveRuntime)
        } catch {
            // 啟動組裝失敗（資料庫壞損、磁碟滿、目錄不可寫、引擎載入失敗…）
            // 不能 fatalError：那是每次啟動都重演的崩潰循環，原因只在 crash log 裡。
            Self.presentStartupFailureAndTerminate(error)
        }
        Task {
            await self.observeJobEvents()
        }
        Task {
            var startupErrors: [String] = []
            // 先用 session cutoff 收拾上次中斷的工作；不得等待網路 health，
            // 也不得把本次 session 新建立的工作誤判成殭屍。
            await self.services.orchestrator.recoverInterruptedJobs(
                createdBefore: self.sessionStartedAt)
            do {
                try await self.loadRemoteTranscriptionConfiguration()
            } catch {
                startupErrors.append(
                    String(localized: "讀取遠端運算設定失敗：\(error.localizedDescription)"))
            }
            await self.reloadRecordings()
            // 上一個 session 被中斷／失敗的任務，在錄音頁補一條可重試的橫幅
            await self.loadRecentFailures()
            // 舊資料的人物補上持久配色（冪等）
            do {
                try await self.services.ensurePersonColors()
            } catch {
                startupErrors.append(
                    String(localized: "補齊人物配色失敗：\(error.localizedDescription)"))
            }
            // 確保預設場景存在（每段錄音至少歸屬於它，也是 hotword 詞彙表的落腳處）
            do {
                _ = try await self.services.ensureDefaultCollection()
            } catch {
                startupErrors.append(
                    String(localized: "建立預設場景失敗：\(error.localizedDescription)"))
            }
            await self.reloadPersons()
            do {
                try await self.loadSummaryProvider()
            } catch {
                startupErrors.append(
                    String(localized: "讀取摘要引擎設定失敗：\(error.localizedDescription)"))
            }
            do {
                try await self.loadAutomaticPostProcessConfiguration()
            } catch {
                startupErrors.append(
                    String(localized: "讀取自動後處理設定失敗：\(error.localizedDescription)"))
            }
            // 首次啟動：還沒跑過 onboarding 就跳出快速設定（種下使用者名字/別稱當 hotword）
            do {
                let onboarded =
                    try await self.services.setting(
                        SettingsRepository.Key.onboardingCompleted) == "1"
                if !onboarded { self.showOnboarding = true }
            } catch {
                startupErrors.append(
                    String(localized: "讀取首次設定狀態失敗：\(error.localizedDescription)"))
            }
            // 清掉過去刪除洩漏的孤兒音訊/peaks 檔
            do {
                _ = try await self.services.cleanupOrphanFiles()
            } catch {
                startupErrors.append(
                    String(localized: "清理孤兒音訊檔失敗：\(error.localizedDescription)"))
            }
            if let serverFailure = await self.startServer() {
                startupErrors.append(serverFailure)
            }
            self.startupReady = true
            for message in startupErrors {
                self.reportError(message)
            }
        }
    }

    /// 啟動組裝失敗的最後手段：說明原因與資料位置後乾淨結束，取代會無限
    /// 崩潰循環的 fatalError。**不得**自動刪除或搬移資料庫——語者層不可
    /// 還原，破壞性的復原只能由使用者自己動手。
    private static func presentStartupFailureAndTerminate(
        _ error: any Error
    ) -> Never {
        let databaseURL = AppDatabase.defaultPath()
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = String(localized: "MILK Transcribe 無法啟動")
        alert.informativeText = [
            String(localized: "啟動時發生錯誤：\(describe(error))"),
            String(localized: "資料庫位置：\(databaseURL.path)"),
            String(
                localized:
                    "請確認磁碟空間足夠且資料夾可寫入。若資料庫檔案已損壞，可先手動把它移到其他位置再重新啟動；MILK Transcribe 不會自動刪除或搬移你的資料。"
            ),
        ].joined(separator: "\n\n")
        alert.addButton(withTitle: String(localized: "結束 MILK Transcribe"))
        alert.addButton(withTitle: String(localized: "在 Finder 中顯示"))
        if alert.runModal() == .alertSecondButtonReturn {
            NSWorkspace.shared.activateFileViewerSelecting([databaseURL])
        }
        exit(EXIT_FAILURE)
    }

    private func loadSummaryProvider() async throws {
        let raw = try await services.setting(SettingsRepository.Key.summaryProvider)
        summaryProvider = raw.flatMap(SummaryProvider.init(rawValue:)) ?? .local
    }

    func setSummaryProvider(_ provider: SummaryProvider) {
        let previous = summaryProvider
        summaryProvider = provider
        Task {
            do {
                try await services.setSetting(
                    SettingsRepository.Key.summaryProvider,
                    value: provider.rawValue)
            } catch {
                // 樂觀更新存不進去就回滾，控制項才不會顯示一個下次啟動就
                // 消失的值；使用者若已改選別的值，這個回滾已過期，不能蓋掉。
                if summaryProvider == provider { summaryProvider = previous }
                reportError(String(
                    localized: "儲存摘要引擎設定失敗：\(error.localizedDescription)"))
            }
        }
    }

    private func loadAutomaticPostProcessConfiguration() async throws {
        let raw = try await services.setting(
            SettingsRepository.Key.postprocessDefaultChain)
        automaticPostProcessConfiguration =
            PostProcessConfiguration(chain: services.postProcess.parseChain(raw))
    }

    func setAutomaticPostProcessConfiguration(
        _ configuration: PostProcessConfiguration
    ) {
        let previous = automaticPostProcessConfiguration
        automaticPostProcessConfiguration = configuration
        Task {
            do {
                try await services.setSetting(
                    SettingsRepository.Key.postprocessDefaultChain,
                    value: configuration.storageValue)
            } catch {
                if automaticPostProcessConfiguration == configuration {
                    automaticPostProcessConfiguration = previous
                }
                reportError(String(
                    localized: "無法儲存自動後處理設定：\(error.localizedDescription)"))
            }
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
                throw MilkTranscribeError.liveSession(String(localized: "本機 HTTP server 尚未啟動"))
            }
            let launch = try await services.codexSummaries.start(
                recordingId: recordingId, template: template)
            guard let deepLink = launch.deepLink(baseURL: baseURL),
                NSWorkspace.shared.open(deepLink)
            else {
                do {
                    try await services.codexSummaries.fail(
                        jobId: launch.jobId,
                        token: launch.capabilityToken,
                        failure: CodexSummaryFailure(
                            message: String(localized: "無法開啟 Codex App")))
                } catch {
                    throw MilkTranscribeError.liveSession(
                        String(
                            localized:
                                "無法開啟 Codex App，且無法結束摘要任務：\(error.localizedDescription)"
                        ))
                }
                throw MilkTranscribeError.liveSession(
                    String(localized: "無法開啟 Codex App，請確認已安裝最新版 ChatGPT/Codex"))
            }
            return launch.jobId
        }
    }

    /// 內嵌 HTTP API：port/token 讀 settings（未設走預設 27121、無驗證）。
    /// 失敗訊息回傳給呼叫端併入 startupErrors——直接寫 errorMessage
    /// 會跟啟動收尾的其他錯誤互相蓋掉。
    private func startServer() async -> String? {
        do {
            let portSetting = try await services.settingInt(
                SettingsRepository.Key.serverPort, default: 27121)
            // UInt16(_:) 對超範圍的值會 trap——啟動階段崩潰就再也改不回來了，
            // 所以壞資料一律退回預設值而不是相信它。
            let port = UInt16(exactly: portSetting) ?? 27121
            let token = try await services.setting(SettingsRepository.Key.serverToken)
            let server = MilkTranscribeHTTPServer(
                services: services,
                configuration: ServerConfiguration(port: port, token: token),
                live: live)
            try await server.start()
            self.server = server
            self.serverPort = await server.boundPort
            return nil
        } catch {
            return String(localized: "HTTP server 啟動失敗：\(error.localizedDescription)")
        }
    }

    /// 集中的錯誤回報：附加而不是覆寫，兩個幾乎同時發生的失敗才不會互吃
    /// （例如背景任務失敗撞上啟動錯誤）。同訊息去重、只留最近幾則，免得
    /// 反覆失敗的背景重載把 alert 堆成一整面牆。
    func reportError(_ message: String) {
        var lines = (errorMessage?.components(separatedBy: "\n") ?? [])
            .filter { !$0.isEmpty }
        guard !lines.contains(message) else { return }
        lines.append(message)
        if lines.count > 8 {
            lines.removeFirst(lines.count - 8)
        }
        errorMessage = lines.joined(separator: "\n")
    }

    // MARK: - 資料載入

    func reloadRecordings() async {
        do {
            recordings = try await services.listRecordings()
        } catch {
            reportError(String(localized: "讀取錄音列表失敗：\(error.localizedDescription)"))
        }
    }

    func reloadPersons() async {
        do {
            persons = try await services.listPersons()
        } catch {
            reportError(String(localized: "讀取人物失敗：\(error.localizedDescription)"))
        }
    }

    // MARK: Onboarding

    /// 建立/更新「我」這個人物（名字＋別稱，會成為每段錄音預設的 hotword），並標記 onboarding 完成。
    @discardableResult
    func completeOnboarding(name: String, aliases: [String]) async -> Bool {
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanAliases =
            aliases
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
        guard !cleanName.isEmpty else { return false }
        do {
            _ = try await services.upsertSelfPerson(
                name: cleanName,
                aliases: cleanAliases)
            try await services.ensurePersonColors()
            try await services.setSetting(
                SettingsRepository.Key.onboardingCompleted,
                value: "1")
            await reloadPersons()
            return true
        } catch {
            // 不可在人物資料尚未存成功時前進或標記完成；否則使用者以為名字
            // 已經成為 hotword，實際上後續每次辨識都沒有它。
            reportError(String(
                localized: "建立你的人物資料失敗：\(error.localizedDescription)"))
            return false
        }
    }

    /// 略過 onboarding：只記下已完成，不建立人物。
    @discardableResult
    func skipOnboarding() async -> Bool {
        do {
            try await services.setSetting(
                SettingsRepository.Key.onboardingCompleted,
                value: "1")
            return true
        } catch {
            reportError(String(
                localized: "儲存快速設定狀態失敗：\(error.localizedDescription)"))
            return false
        }
    }

    func requestAudioImport() {
        guard startupReady else {
            reportError(String(localized: "MILK Transcribe 正在完成啟動設定，請稍候"))
            return
        }
        audioImportRequest &+= 1
    }

    func speakers(for recordingId: String, refresh: Bool = false) async -> [SpeakerClusterRecord] {
        if !refresh, let cached = speakersCache[recordingId] { return cached }
        do {
            let clusters = try await services.speakerClusters(recordingId: recordingId)
            speakersCache[recordingId] = clusters
            return clusters
        } catch {
            // 讀取失敗與「本來就沒有語者」是完全不同的兩件事——後者是正常狀態，
            // 前者必須說出來，否則使用者只會看到空面板而不知道要重試。
            reportError(String(localized: "讀取語者失敗：\(error.localizedDescription)"))
            return speakersCache[recordingId] ?? []
        }
    }

    /// 此錄音是否有進行中的摘要任務（抽屜重開時接上進度用）。
    func activeSummarizeJob(recordingId: String) async -> JobRecord? {
        do {
            return try await services.activeJob(
                recordingId: recordingId, kind: .summarize)
        } catch {
            reportError(String(localized: "讀取任務狀態失敗：\(error.localizedDescription)"))
            return nil
        }
    }

    /// 刪除錄音（DB＋磁碟檔案）；人物與聲紋保留。
    func deleteRecording(_ recording: RecordingRecord) async {
        do {
            try await services.deleteRecording(id: recording.id)
            speakersCache.removeValue(forKey: recording.id)
            if let transcriptId = recording.activeTranscriptId {
                segmentsCache.removeValue(forKey: transcriptId)
            }
            // 錄音沒了，它的任務狀態也必須跟著消失。留著會讓側欄那一列的進度條
            // 指向不存在的錄音，也會讓 currentJob 對下一個被選中的錄音誤報。
            if let jobId = jobForRecording.removeValue(forKey: recording.id) {
                activeJobs[jobId] = nil
                cancelingJobs.remove(jobId)
            }
            for (jobId, progress) in activeJobs
            where progress.recordingId == recording.id {
                activeJobs[jobId] = nil
                cancelingJobs.remove(jobId)
            }
            failedJobs[recording.id] = nil
            if selectedRecordingId == recording.id {
                sidebarSelection = nil
            }
            await reloadRecordings()
        } catch {
            reportError(String(localized: "刪除失敗：\(error.localizedDescription)"))
        }
    }

    /// 這段錄音正在跑任務嗎——刪除、重跑等破壞性操作要據此 disable。
    func hasActiveJob(recordingId: String) -> Bool {
        if let jobId = jobForRecording[recordingId], activeJobs[jobId] != nil {
            return true
        }
        return activeJobs.values.contains { $0.recordingId == recordingId }
    }

    /// 指派 cluster → 人物（personId 或 newPersonName 擇一），回寫聲紋並刷新。
    func assignSpeaker(
        clusterId: String, recordingId: String, personId: String?, newPersonName: String?
    ) async {
        do {
            _ = try await services.assignSpeakerIdentity(
                clusterId: clusterId, personId: personId, newPersonName: newPersonName)
            speakersCache.removeValue(forKey: recordingId)
            await reloadPersons()
        } catch {
            reportError(String(localized: "指派失敗：\(error.localizedDescription)"))
        }
    }

    func unassignSpeaker(clusterId: String, recordingId: String) async {
        do {
            try await services.unassignSpeakerIdentity(clusterId: clusterId)
        } catch {
            reportError(String(localized: "解除指派失敗：\(error.localizedDescription)"))
        }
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
            reportError(String(localized: "變更語者失敗：\(error.localizedDescription)"))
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
            reportError(String(localized: "處理建議失敗：\(error.localizedDescription)"))
        }
    }

    /// 人工替語者改名（label 傳 nil＝還原自動標籤）。
    func renameSpeaker(clusterId: String, label: String?, recordingId: String) async {
        do {
            try await services.renameSpeaker(clusterId: clusterId, label: label)
            speakersCache.removeValue(forKey: recordingId)
        } catch {
            reportError(String(localized: "改名失敗：\(error.localizedDescription)"))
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
            reportError(String(localized: "新增語者失敗：\(error.localizedDescription)"))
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

    /// 模型下載/載入狀態（設定頁與 onboarding 共用）
    var modelStatuses: [ModelInfo] = []
    /// ComputeBackend 回報的統一 runtime 狀態，以 ModelCatalog row id 索引。
    var computeBackendStates: [String: BackendState] = [:]
    var modelPreloadError: String?
    var remoteTranscriptionError: String?
    var remoteTranscriptionState: BackendState?
    var preloadingModels = false
    /// 正在下載/載入的模型 id，讓 UI 指出目前卡在哪一個
    var preloadingModelId: String?
    private var modelPollTask: Task<Void, Never>?
    private static let remoteTranscriptionBackendId = "remote-transcription"

    static var defaultRemoteModelId: String {
        "\(MossTranscriber.defaultRepo)@\(MossTranscriber.defaultRevision)"
    }

    /// 遠端運算要不要連 hotword（場景人物的姓名與別稱＋詞彙表）一起送出。
    ///
    /// `SettingsRepository.Key` 目前還沒有這個鍵（MilkTranscribeData lane 未新增），
    /// 等它補上之後這裡改成轉引用即可，字串值不要動。
    static let remoteTranscriptionHotwordPolicyKey =
        "compute.transcription.remote.hotwordPolicy"

    /// 使用者已確認過的外送內容——設定頁的「套用」按鈕在確認之前必須是 disabled。
    var remoteEgressAcknowledgedHost: String?

    /// 這份遠端設定實際會把哪些資料送出去。設定頁在使用者按下「檢視外送內容」時呼叫；
    /// 顯示的是**實際會送出的字**（人物姓名與別稱逐字列出），不是估計值。
    func remoteEgressDisclosure(
        baseURL: String,
        bearerToken: String,
        expectedModelId: String,
        hotwordPolicy: RemoteHotwordPolicy
    ) async throws -> RemoteEgressDisclosure {
        let configuration = try makeRemoteConfiguration(
            baseURL: baseURL.trimmingCharacters(in: .whitespacesAndNewlines),
            bearerToken: bearerToken.trimmingCharacters(in: .whitespacesAndNewlines),
            expectedModelId: expectedModelId.trimmingCharacters(
                in: .whitespacesAndNewlines),
            hotwordPolicy: hotwordPolicy)
        return try await services.remoteEgressDisclosure(
            for: configuration.egressEndpoint)
    }

    /// 記下使用者對某個 host 的外送確認。換 host 就作廢（比對的是 host 字串）。
    func acknowledgeRemoteEgress(host: String) async {
        do {
            try await services.acknowledgeRemoteEgress(host: host)
            remoteEgressAcknowledgedHost = try await services
                .remoteEgressAcknowledgedHost()
        } catch {
            reportError(String(localized: "無法記錄外送確認：\(error.localizedDescription)"))
        }
    }

    func refreshRemoteEgressAcknowledgement() async throws {
        remoteEgressAcknowledgedHost =
            try await services.remoteEgressAcknowledgedHost()
    }

    /// Applies the remote preference immediately to the router. The selected
    /// backend is frozen by `prepare()` before chunk fan-out; health/warm-up
    /// failure therefore switches the complete run to local.
    ///
    /// 啟用之前**必須**已經有該 host 的外送確認（`acknowledgeRemoteEgress(host:)`），
    /// 否則直接丟錯：把原始音訊與人物名冊送出去是不可逆的，不能由設定值隱含同意。
    func configureRemoteTranscription(
        enabled: Bool,
        baseURL: String,
        bearerToken: String,
        expectedModelId: String,
        hotwordPolicy: RemoteHotwordPolicy
    ) async throws {
        let normalizedURL = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedToken = bearerToken.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedModelId =
            expectedModelId.trimmingCharacters(in: .whitespacesAndNewlines)

        var remote: RemoteTranscriptionBackend?
        if enabled {
            let configuration = try makeRemoteConfiguration(
                baseURL: normalizedURL,
                bearerToken: normalizedToken,
                expectedModelId: normalizedModelId,
                hotwordPolicy: hotwordPolicy)
            try await services.requireRemoteEgressAcknowledgement(
                host: configuration.egressEndpoint.host)
            remote = makeRemoteTranscriptionBackend(configuration: configuration)
        }
        try await services.setSettings([
            SettingsRepository.Key.remoteTranscriptionEnabled: enabled ? "1" : "0",
            SettingsRepository.Key.remoteTranscriptionURL:
                normalizedURL.isEmpty ? nil : normalizedURL,
            SettingsRepository.Key.remoteTranscriptionToken:
                normalizedToken.isEmpty ? nil : normalizedToken,
            SettingsRepository.Key.remoteTranscriptionModelId:
                normalizedModelId.isEmpty ? nil : normalizedModelId,
            Self.remoteTranscriptionHotwordPolicyKey: hotwordPolicy.rawValue,
        ])
        configuredRemoteBackend = remote
        await transcriptionRouter.setPreferred(remote)
        remoteTranscriptionState = await remote?.state()
        remoteTranscriptionError = nil
        await refreshModelStatuses()
    }

    /// 開機從 DB 還原遠端設定。
    ///
    /// **必須重驗外送確認**：確認是給「人」的，不是給設定列的。使用者確認了 A 服務、
    /// 之後把 URL 改成 B（例如用 HTTP API 改的），重開機不該讓 B 直接生效。
    private func loadRemoteTranscriptionConfiguration() async throws {
        try await refreshRemoteEgressAcknowledgement()
        let enabled =
            try await services.setting(
                SettingsRepository.Key.remoteTranscriptionEnabled) == "1"
        guard enabled else {
            configuredRemoteBackend = nil
            remoteTranscriptionState = nil
            await transcriptionRouter.setPreferred(nil)
            return
        }
        let baseURL =
            try await services.setting(SettingsRepository.Key.remoteTranscriptionURL)
            ?? ""
        let bearerToken =
            try await services.setting(SettingsRepository.Key.remoteTranscriptionToken)
            ?? ""
        let expectedModelId =
            try await services.setting(SettingsRepository.Key.remoteTranscriptionModelId)
            ?? Self.defaultRemoteModelId
        let hotwordPolicy = try await loadRemoteHotwordPolicy()
        do {
            let configuration = try makeRemoteConfiguration(
                baseURL: baseURL,
                bearerToken: bearerToken,
                expectedModelId: expectedModelId,
                hotwordPolicy: hotwordPolicy)
            try await services.requireRemoteEgressAcknowledgement(
                host: configuration.egressEndpoint.host)
            let remote = makeRemoteTranscriptionBackend(configuration: configuration)
            configuredRemoteBackend = remote
            await transcriptionRouter.setPreferred(remote)
            remoteTranscriptionState = nil
            remoteTranscriptionError = nil
            Task { [weak self, remote] in
                let state = await remote.state()
                guard let self, self.configuredRemoteBackend === remote else {
                    return
                }
                self.remoteTranscriptionState = state
            }
        } catch {
            configuredRemoteBackend = nil
            remoteTranscriptionState = nil
            await transcriptionRouter.setPreferred(nil)
            remoteTranscriptionError = Self.describe(error)
        }
    }

    func loadRemoteHotwordPolicy() async throws -> RemoteHotwordPolicy {
        let raw = try await services.setting(
            Self.remoteTranscriptionHotwordPolicyKey)
        return raw.flatMap(RemoteHotwordPolicy.init(rawValue:)) ?? .send
    }

    private func makeRemoteConfiguration(
        baseURL: String,
        bearerToken: String,
        expectedModelId: String,
        hotwordPolicy: RemoteHotwordPolicy
    ) throws -> RemoteBackendConfiguration {
        guard !baseURL.isEmpty, let url = URL(string: baseURL) else {
            throw MilkTranscribeError.invalidInput(String(localized: "遠端運算 URL 無效"))
        }
        return try RemoteBackendConfiguration(
            baseURL: url,
            bearerToken: bearerToken.isEmpty ? nil : bearerToken,
            expectedModelId: expectedModelId,
            hotwordPolicy: hotwordPolicy
        ).validated()
    }

    private func makeRemoteTranscriptionBackend(
        configuration: RemoteBackendConfiguration
    ) -> RemoteTranscriptionBackend {
        RemoteTranscriptionBackend(
            configuration: configuration,
            transport: URLSessionChunkTransport(
                configuration: configuration,
                dataDirectory: services.dataDirectory))
    }

    /// 使用者看得懂的錯誤訊息。
    ///
    /// `RemoteTransientFailure` 會把真正的 `RemoteBackendError` 包在裡面，
    /// 直接 `String(describing:)` 只會印出型別名，所以一律先解 `underlying`。
    static func describe(_ error: any Error) -> String {
        if let transient = error as? RemoteTransientFailure {
            return transient.underlying.errorDescription
                ?? "\(transient.underlying)"
        }
        if let localized = (error as? LocalizedError)?.errorDescription {
            return localized
        }
        return error.localizedDescription
    }

    /// 重算磁碟上的模型狀態。列舉檔案有 IO 成本，丟去背景執行緒。
    func refreshModelStatuses() async {
        modelStatuses = await Task.detached { ModelCatalog.statuses() }.value
        computeBackendStates = await services.computeBackendStates()
        if let configuredRemoteBackend {
            remoteTranscriptionState = await configuredRemoteBackend.state()
        } else {
            remoteTranscriptionState = nil
        }
    }

    /// 預先下載並載入模型。下載本身沒有 byte-level callback，
    /// 改用輪詢磁碟大小 vs 預期大小估進度——夠誠實，而且對每個模型都適用。
    func preloadModels() async {
        guard !preloadingModels else { return }
        preloadingModels = true
        modelPreloadError = nil
        startModelPolling()
        defer {
            preloadingModels = false
            preloadingModelId = nil
            modelPollTask?.cancel()
            modelPollTask = nil
        }
        // 本機管理後端永遠準備；remote 只是額外目標，健康檢查失敗不得
        // 阻止 MOSS fallback 下載與載入。
        let runtimeBackends =
            configuredRemoteBackend.map {
                [
                    ComputeBackendRegistration(
                        id: Self.remoteTranscriptionBackendId,
                        backend: $0)
                ]
            } ?? []
        let failures = await services.prepareComputeBackends(
            including: runtimeBackends
        ) { id in
            preloadingModelId =
                id == Self.remoteTranscriptionBackendId ? nil : id
        }
        modelPreloadError =
            failures.isEmpty
            ? nil
            : failures.map {
                let label =
                    $0.id == Self.remoteTranscriptionBackendId
                    ? String(localized: "遠端轉錄")
                    : $0.modelId
                return "\(label)：\($0.message)"
            }.joined(separator: "\n")
        await refreshModelStatuses()
    }

    private func startModelPolling() {
        modelPollTask?.cancel()
        modelPollTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refreshModelStatuses()
                try? await Task.sleep(for: .seconds(1.5))
            }
        }
    }

    func unloadModels() async {
        await transcriptionRouter.release()
        if let configuredRemoteBackend {
            await configuredRemoteBackend.release()
        }
        await services.releaseComputeBackends()
        await refreshModelStatuses()
    }

    // MARK: - 即時錄音

    /// 目前是否已經按下錄音（含準備階段）。UI 用它鎖住錄音鈕，避免重複進入。
    var liveIsEngaged: Bool {
        liveState != .idle && liveState != .done
    }

    func startLive(source: LiveAudioSource = .microphone, collectionId: String? = nil) async {
        guard !liveIsEngaged else { return }
        liveError = nil
        liveAdmissionBlock = nil
        liveTurns = []
        // 本地先進入準備狀態。`.preparingModels` 是在 `start()` 內部廣播的，
        // 而訂閱在 `start()` 回來之後才建立——那筆事件永遠沒有訂閱者，
        // 錄音鈕會整段準備期間都沒鎖住，使用者連按就會重複進入。
        liveState = .preparingModels
        do {
            _ = try await live.start(collectionId: collectionId, source: source)
            guard let events = await live.subscribe() else {
                // start 與 subscribe 之間 session 就結束了（被取消／立刻失敗）。
                // 靜默 return 會讓 UI 永遠停在「準備中」。
                liveState = .idle
                liveError = String(localized: "錄音 session 在開始前就結束了，請再試一次")
                return
            }
            Task {
                for await event in events {
                    self.handleLiveEvent(event)
                }
            }
        } catch let error as LocalInferenceLaneError {
            liveState = .idle
            switch error {
            case .interactiveAdmissionTimeout(let holderLabel):
                liveAdmissionBlock = LiveAdmissionBlock(
                    holderLabel: holderLabel,
                    blockingJob: await runningJob())
            case .reentrantAcquisition:
                liveError = error.errorDescription
            }
        } catch {
            liveError = Self.describe(error)
            liveState = .idle
        }
    }

    /// 目前真的在跑（不是排隊）的任務——即時錄音搶不到 GPU 時要指名是誰佔著。
    private func runningJob() async -> JobRecord? {
        do {
            let jobs = try await services.unfinishedJobs()
            return jobs.first { $0.state != .queued && !$0.state.isTerminal }
        } catch {
            reportError(String(
                localized: "讀取執行中任務失敗：\(error.localizedDescription)"))
            return nil
        }
    }

    func dismissLiveAdmissionBlock() {
        liveAdmissionBlock = nil
    }

    func stopLive() async {
        do {
            let recordingId = try await live.stop()
            await reloadRecordings()
            sidebarSelection = .recording(recordingId)
            liveState = .idle
            liveLevel = 0
        } catch {
            liveError = Self.describe(error)
            // 存檔失敗會讓 UI 停在「結束中」，按鈕永遠鎖著。但如果失敗的原因是
            // 「這一輪已經結束、而且有新的 session 開始了」，就不能把新 session
            // 的狀態一起抹掉——所以先問 manager 現在到底還在不在錄。
            if await !live.isActive {
                liveState = .idle
                liveLevel = 0
            }
        }
    }

    func cancelLive() async {
        await live.cancel()
        liveState = .idle
        liveLevel = 0
        liveTurns = []
        liveAdmissionBlock = nil
    }

    /// 回到即時錄音頁時，若沒有進行中的 session（上一段已存檔或已放棄），恢復到初始空白狀態。
    /// 進行中的錄音（listening/inTurn…）不受影響。
    func resetLiveViewIfInactive() {
        guard liveState == .idle || liveState == .done else { return }
        liveState = .idle
        // 錄音致命失敗後，liveTurns 是被丟棄音訊唯一留下的痕跡、liveError 是
        // 唯一的死因說明——都保留到使用者下一次按下錄音（startLive 會清掉），
        // 回到這頁才不會只看到一片乾淨的「未開始」。
        if liveError == nil {
            liveTurns = []
        }
        liveLevel = 0
    }

    private func handleLiveEvent(_ event: LiveEvent) {
        switch event {
        case .stateChanged(let state):
            // failRuntime 先廣播 .failed 再廣播 .idle：session 死掉時使用者
            // 可能正在別的分頁，而 liveError 只在即時錄音頁呈現，所以這裡把
            // 致命錯誤升級成全域 alert。非致命的 .failed（單輪轉錄失敗）之後
            // 回到 listening 而非 idle，不會走進來；人就在即時錄音頁時
            // inline 錯誤已可見，不再疊一個 alert。
            if state == .idle, liveState != .idle, liveState != .done,
                let message = liveError, sidebarSelection != .live
            {
                reportError(message)
            }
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
            let segments = try await services.transcriptSegments(
                transcriptId: transcriptId)
            segmentsCache[transcriptId] = segments
            return segments
        } catch {
            // 「讀不到」不等於「沒有內容」——後者會顯示「尚無轉錄內容」的空狀態，
            // 使用者會以為逐字稿不見了。
            reportError(String(localized: "讀取逐字稿失敗：\(error.localizedDescription)"))
            return segmentsCache[transcriptId] ?? []
        }
    }

    /// 這段錄音上的人工痕跡——破壞性確認對話框的數字來源。
    func manualFootprint(
        for recording: RecordingRecord
    ) async -> PipelineWriteRepository.ManualFootprint? {
        do {
            return try await services.manualFootprint(recordingId: recording.id)
        } catch {
            reportError(String(
                localized: "讀取人工編修統計失敗：\(error.localizedDescription)"))
            return nil
        }
    }

    // MARK: - 操作

    func transcribe(fileURL: URL) async {
        guard startupReady else {
            reportError(String(localized: "MILK Transcribe 正在完成啟動設定，請稍候"))
            return
        }
        do {
            let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
                fileURL: fileURL)
            // 首次轉錄失敗後的重試走 retranscribe：錄音已建立，音檔副本或原始檔還在。
            track(jobId: jobId, recordingId: recordingId, kind: .transcribeFile, retry: .retranscribe)
            await reloadRecordings()
            selectedRecordingId = recordingId
        } catch {
            reportError(String(localized: "無法建立轉錄任務：\(error.localizedDescription)"))
        }
    }

    /// 登記進行中的任務，並清掉這段錄音上一次的失敗紀錄。
    private func track(
        jobId: String, recordingId: String, kind: JobRecord.Kind, retry: RetryAction?
    ) {
        activeJobs[jobId] = JobProgress(
            state: .queued, fraction: 0, detail: nil, recordingId: recordingId,
            kind: kind, retry: retry)
        jobForRecording[recordingId] = jobId
        failedJobs[recordingId] = nil
    }

    /// 重跑失敗的任務。原任務紀錄留在任務中心，重試是一筆新任務。
    func retryFailedJob(_ failed: FailedJob) async {
        guard let recording = recordings.first(where: { $0.id == failed.recordingId }) else {
            failedJobs[failed.recordingId] = nil
            return
        }
        switch failed.retry {
        case .retranscribe, .none:
            await retranscribe(recording)
        case .identify(let manualOverride):
            await reidentify(recording, manualOverride: manualOverride)
        case .postprocess(let chain, let sourceArtifactId, let manualOverride):
            await runPostprocess(
                recording: recording,
                chain: chain,
                sourceArtifactId: sourceArtifactId,
                manualOverride: manualOverride)
        }
    }

    /// 取消任務——排隊中與執行中都吃。取消不具破壞性（不回復任何已提交的寫入，
    /// 也不碰人工編修），所以不需要二次確認。
    func cancelJob(id: String) async {
        do {
            let outcome = try await services.cancelJob(id: id)
            switch outcome {
            case .canceled, .alreadyFinished, .notFound:
                cancelingJobs.remove(id)
                finishJob(id)
            case .cancellationRequested:
                // 終態由執行中的 task 自己寫，這裡只標記「停止中…」。
                cancelingJobs.insert(id)
            }
        } catch {
            reportError(String(localized: "取消任務失敗：\(error.localizedDescription)"))
        }
    }

    /// 關掉失敗橫幅（不影響任務中心的紀錄）。
    func dismissFailure(recordingId: String) {
        failedJobs[recordingId] = nil
    }

    var currentFailure: FailedJob? {
        guard let selectedRecordingId else { return nil }
        return failedJobs[selectedRecordingId]
    }

    /// 啟動時把「最新一筆任務就是失敗」的錄音撈回來——包含上個 session 被中斷、
    /// 由 `recoverInterruptedJobs()` 標記為失敗的那些。之後又跑成功的不會出現。
    private func loadRecentFailures() async {
        let jobs: [JobRecord]
        do {
            jobs = try await services.listJobs()
        } catch {
            reportError(String(
                localized: "讀取最近失敗任務失敗：\(error.localizedDescription)"))
            return
        }
        var seen: Set<String> = []
        for job in jobs {  // 已按 createdAt 由新到舊排序
            guard let recordingId = job.recordingId, seen.insert(recordingId).inserted else {
                continue
            }
            guard job.state == .failed else { continue }
            failedJobs[recordingId] = FailedJob(
                id: job.id, kind: job.kind, recordingId: recordingId,
                message: job.error ?? String(localized: "任務失敗"),
                retry: retryAction(for: job))
        }
    }

    /// 從 job 紀錄重建重試路徑。postprocess 的 chain 存在 payload——
    /// 不能退回預設 chain，那會把「清除後處理」變成「套用後處理」。
    /// `manualOverride` 同樣從 payload 還原：破壞性的重跑重試時仍是破壞性的。
    func retryAction(for job: JobRecord) -> RetryAction? {
        switch job.kind {
        case .transcribeFile, .retranscribe: return .retranscribe
        case .identify:
            // 舊 payload（升級前建立）沒有 manualOverride key，解碼器會退回
            // `.preserve`；連 payload 都沒有的更舊紀錄同樣當成安全值。
            guard let payload = job.payload,
                let data = payload.data(using: .utf8),
                let decoded = try? JSONDecoder().decode(
                    IdentifyJobPayload.self, from: data)
            else { return .identify(manualOverride: .preserve) }
            return .identify(manualOverride: decoded.manualOverride)
        case .postprocess:
            guard let payload = job.payload,
                let data = payload.data(using: .utf8),
                let decoded = try? JSONDecoder().decode(
                    PostprocessJobPayload.self, from: data)
            else { return nil }
            return .postprocess(
                chain: decoded.chain,
                sourceArtifactId: decoded.sourceArtifactId,
                manualOverride: decoded.manualOverride)
        case .export, .summarize: return nil
        }
    }

    /// 重新轉錄：pipeline 從頭重跑。逐字稿（含人工編修）、聲紋 embeddings、
    /// 語者分群與指派全部重置；人物與 voiceprints 保留，新結果自動再比對。
    func retranscribe(_ recording: RecordingRecord) async {
        guard startupReady else {
            reportError(String(localized: "MILK Transcribe 正在完成啟動設定，請稍候"))
            return
        }
        do {
            let jobId = try await services.orchestrator.enqueueRetranscribe(
                recordingId: recording.id)
            track(
                jobId: jobId, recordingId: recording.id, kind: .retranscribe,
                retry: .retranscribe)
        } catch {
            reportError(String(localized: "無法建立重新轉錄任務：\(error.localizedDescription)"))
        }
    }

    /// 重跑語者辨識：抽聲紋→分群→比對人物，建立可指派的 cluster。
    /// 舊版（未接聲紋引擎）轉錄的錄音沒有 cluster，靠這個補算。
    ///
    /// `manualOverride: .overwrite` 會清掉這份錄音全部的人工語者結果，而且
    /// **不可還原**——呼叫端必須先讓使用者在確認框裡明確選擇。
    func reidentify(
        _ recording: RecordingRecord,
        manualOverride: ManualOverridePolicy = .preserve
    ) async {
        guard startupReady else {
            reportError(String(localized: "MILK Transcribe 正在完成啟動設定，請稍候"))
            return
        }
        do {
            let jobId = try await services.runIdentification(
                recordingId: recording.id,
                manualOverride: manualOverride)
            track(
                jobId: jobId, recordingId: recording.id, kind: .identify,
                retry: .identify(manualOverride: manualOverride))
        } catch {
            reportError(String(localized: "無法建立辨識任務：\(error.localizedDescription)"))
        }
    }

    /// 重跑逐字稿後處理。`manualOverride: .overwrite` 會讓自動結果取代人工編修的
    /// 文字；被捨棄的版本仍完整留在處理歷程裡，可以切回去。
    func runPostprocess(
        recording: RecordingRecord,
        chain: [String],
        sourceArtifactId: String? = nil,
        manualOverride: ManualOverridePolicy = .preserve
    ) async {
        guard startupReady else {
            reportError(String(localized: "MILK Transcribe 正在完成啟動設定，請稍候"))
            return
        }
        do {
            let jobId = try await services.runPostprocess(
                recordingId: recording.id,
                chain: chain,
                sourceArtifactId: sourceArtifactId,
                manualOverride: manualOverride)
            track(
                jobId: jobId, recordingId: recording.id, kind: .postprocess,
                retry: .postprocess(
                    chain: chain,
                    sourceArtifactId: sourceArtifactId,
                    manualOverride: manualOverride))
        } catch {
            reportError(String(localized: "無法建立後處理任務：\(error.localizedDescription)"))
        }
    }

    /// 存 segment 人工編修（nil＝還原父版本）。成功回傳更新後的列表供視圖
    /// 刷新；失敗回傳 nil——呼叫端必須讓編輯視窗留著，使用者打的字才不會
    /// 跟著沉掉。
    ///
    /// 這是最常用的人工編修入口，存檔失敗一定要說出來——靜默吞掉會讓使用者
    /// 以為改好了，關掉視窗才發現什麼都沒變。
    func saveSegmentEdit(
        segment: SegmentRecord, text: String?
    ) async -> [SegmentRecord]? {
        do {
            _ = try await services.setSegmentText(
                segmentId: segment.id, text: text)
        } catch {
            reportError(String(localized: "儲存編修失敗：\(error.localizedDescription)"))
            return nil
        }
        segmentsCache.removeValue(forKey: segment.transcriptId)
        if let recording = recordings.first(where: {
            $0.activeTranscriptId == segment.transcriptId
        }) {
            return await segments(for: recording, refresh: true)
        }
        return []
    }

    /// 人工修正片段時間邊界。
    func saveSegmentTiming(
        segment: SegmentRecord, startTime: Double, endTime: Double,
        recording: RecordingRecord
    ) async -> Bool {
        do {
            try await services.setSegmentTiming(
                segmentId: segment.id, startTime: startTime, endTime: endTime)
            invalidateTranscript(of: recording)
            return true
        } catch {
            reportError(String(localized: "修改片段時間失敗：\(error.localizedDescription)"))
            return false
        }
    }

    func textArtifacts(for recording: RecordingRecord) async -> [TextArtifactRecord] {
        guard let transcriptId = recording.activeTranscriptId else { return [] }
        do {
            return try await services.textArtifacts(transcriptId: transcriptId)
        } catch {
            reportError(String(localized: "讀取處理歷程失敗：\(error.localizedDescription)"))
            return []
        }
    }

    /// 目前啟用的文字版本（處理歷程要標「目前版本」用）。
    func activeArtifactId(for recording: RecordingRecord) async -> String? {
        guard let transcriptId = recording.activeTranscriptId else { return nil }
        do {
            return try await services.activeArtifactId(transcriptId: transcriptId)
        } catch {
            reportError(String(localized: "讀取目前文字版本失敗：\(error.localizedDescription)"))
            return nil
        }
    }

    func selectTextArtifact(
        _ artifact: TextArtifactRecord,
        for recording: RecordingRecord
    ) async {
        guard let transcriptId = recording.activeTranscriptId else { return }
        do {
            try await services.selectTextArtifact(
                transcriptId: transcriptId,
                artifactId: artifact.id)
            segmentsCache.removeValue(forKey: transcriptId)
        } catch {
            reportError(String(localized: "無法切換文字版本：\(error.localizedDescription)"))
        }
    }

    // MARK: - 事件

    private func observeJobEvents() async {
        let stream = await services.events.subscribe()
        for await event in stream {
            // 一旦得知某 job 已進終態，就忽略它後續的**非終態**事件。
            // IdentificationPipeline 的 progress callback 是 fire-and-forget 的
            // Task，可能在終態之後才把 .progress 送出來，讓進度條往回跳。
            if let jobId = event.jobId, hasFinished(jobId),
                !Self.isTerminalOutcome(event)
            {
                continue
            }
            switch event {
            case .resync:
                // 這個訂閱者的 buffer 溢位、漏過事件：回查 DB 對齊，
                // 並丟掉所有 partial preview（preview 純在記憶體，沒有 DB 可回查）。
                await resyncActiveJobs()
            case .stateChanged(let jobId, let state, _):
                activeJobs[jobId]?.state = state
                // 外部 agent 透過 HTTP API 提交的任務不會經過 track()——第一筆
                // 非終態事件到達時回查 DB 補登記，側欄進度、錄音頁鎖定與
                // hasActiveJob 的破壞性操作防護才涵蓋得到它們。
                if activeJobs[jobId] == nil, !state.isTerminal, !hasFinished(jobId) {
                    await registerUntrackedJob(jobId)
                }
                // 終態必須把 job 移出 activeJobs／jobForRecording，否則 currentJob
                // 永遠非 nil，錄音頁會卡在「轉錄中」畫面、工具列全 disabled。
                // 取消不是失敗：不寫進 failedJobs（那會掛出紅色橫幅與破壞性重試鈕）。
                //
                // 只有 `.canceled` 的終態是**只**由 stateChanged 承載的；
                // `.done` 之後緊接著 `.completed`、`.failed` 走 `.failed` 事件，
                // 兩者都帶著這裡沒有的資訊（transcriptId／錯誤訊息），
                // 在這裡搶著收尾會讓那兩筆事件被「已終態就忽略」的 guard 擋掉。
                if state == .canceled { finishJob(jobId) }
            case .progress(let jobId, let fraction, let detail):
                activeJobs[jobId]?.fraction = fraction
                if let detail { activeJobs[jobId]?.detail = detail }
            case .partialSegmentsReset(let jobId, let chunkIndex):
                activeJobs[jobId]?.partialPreview.reset(chunkIndex: chunkIndex)
            case .partialSegments(let jobId, let segments):
                activeJobs[jobId]?.partialPreview.append(segments)
            case .summaryToken:
                break  // 摘要抽屜自己訂閱
            case .completed(let jobId, let recordingId, let transcriptId):
                markFinished(jobId)
                activeJobs[jobId] = nil
                cancelingJobs.remove(jobId)
                // 只清掉自己這筆的對映——外部 API 提交的任務先完成時，
                // 不該把另一個還在跑的任務的進度連結一起抹掉
                if jobForRecording[recordingId] == jobId {
                    jobForRecording[recordingId] = nil
                }
                // 這段錄音重跑成功了，舊的失敗橫幅（含破壞性的重試鈕）必須消失
                failedJobs[recordingId] = nil
                segmentsCache.removeValue(forKey: transcriptId)
                speakersCache.removeValue(forKey: recordingId)
                await reloadRecordings()
                await reloadPersons()
            case .failed(let jobId, let message):
                markFinished(jobId)
                cancelingJobs.remove(jobId)
                // 失敗的任務必須離開 activeJobs／jobForRecording，錄音頁才會解除鎖定；
                // 錯誤本身移交 failedJobs，由錄音頁的橫幅呈現並提供重試。
                if let progress = activeJobs.removeValue(forKey: jobId) {
                    let recordingId = progress.recordingId
                    if jobForRecording[recordingId] == jobId {
                        jobForRecording[recordingId] = nil
                    }
                    failedJobs[recordingId] = FailedJob(
                        id: jobId, kind: progress.kind, recordingId: recordingId,
                        message: message, retry: progress.retry)
                } else {
                    do {
                        if let job = try await services.job(id: jobId),
                            let recordingId = job.recordingId
                        {
                            // 外部 agent 透過 HTTP API 提交的任務不在 activeJobs，
                            // 但它的失敗一樣該讓使用者在錄音頁看到。
                            failedJobs[recordingId] = FailedJob(
                                id: jobId, kind: job.kind, recordingId: recordingId,
                                message: message, retry: retryAction(for: job))
                        }
                    } catch {
                        reportError(String(
                            localized: "讀取失敗任務失敗：\(error.localizedDescription)"))
                    }
                }
            }
        }
    }

    /// 任務進入終態：解除錄音頁的鎖定與「停止中…」標記。
    /// 取消與完成都走這裡；失敗另外還要掛橫幅。
    private func finishJob(_ jobId: String) {
        markFinished(jobId)
        cancelingJobs.remove(jobId)
        guard let progress = activeJobs.removeValue(forKey: jobId) else { return }
        if jobForRecording[progress.recordingId] == jobId {
            jobForRecording[progress.recordingId] = nil
        }
    }

    /// 這筆事件本身是不是終態事件。終態事件永遠要處理完，
    /// 否則 `.done` 的收尾（`.completed`）會被「已終態就忽略」的 guard 吃掉。
    private static func isTerminalOutcome(_ event: JobEvent) -> Bool {
        switch event {
        case .completed, .failed: return true
        case .stateChanged(_, let state, _): return state.isTerminal
        case .progress, .partialSegments, .partialSegmentsReset, .summaryToken,
            .resync:
            return false
        }
    }

    private func markFinished(_ jobId: String) {
        guard finishedJobIdSet.insert(jobId).inserted else { return }
        finishedJobIds.append(jobId)
        while finishedJobIds.count > 256 {
            finishedJobIdSet.remove(finishedJobIds.removeFirst())
        }
    }

    private func hasFinished(_ jobId: String) -> Bool {
        finishedJobIdSet.contains(jobId)
    }

    /// 收到 `.resync`：重讀 DB 把 activeJobs／jobForRecording 對齊，
    /// 並清空所有 partial preview。
    private func resyncActiveJobs() async {
        let unfinished: [JobRecord]
        do {
            unfinished = try await services.unfinishedJobs()
        } catch {
            reportError(String(
                localized: "同步任務狀態失敗：\(error.localizedDescription)"))
            return
        }
        let liveIds = Set(unfinished.map(\.id))
        for (jobId, progress) in activeJobs {
            if liveIds.contains(jobId) {
                // preview 沒有 DB 可回查，只能整份丟掉重新累積。
                activeJobs[jobId]?.partialPreview = PartialSegmentPreview()
            } else {
                activeJobs[jobId] = nil
                cancelingJobs.remove(jobId)
                markFinished(jobId)
                if jobForRecording[progress.recordingId] == jobId {
                    jobForRecording[progress.recordingId] = nil
                }
            }
        }
        for job in unfinished {
            guard let recordingId = job.recordingId else { continue }
            // bus 是低延遲事實、DB 是持久事實；兩者分歧時往 bus 的版本修。
            // 已經收過終態事件的 job 不得因為 DB 還沒寫完就被復活。
            guard !hasFinished(job.id) else { continue }
            if activeJobs[job.id] != nil {
                activeJobs[job.id]?.state = job.state
                activeJobs[job.id]?.fraction = job.progress
            } else {
                activeJobs[job.id] = JobProgress(
                    state: job.state, fraction: job.progress, detail: job.stage,
                    recordingId: recordingId, kind: job.kind,
                    retry: retryAction(for: job))
            }
            if jobForRecording[recordingId] == nil {
                jobForRecording[recordingId] = job.id
            }
        }
        await reloadRecordings()
    }

    /// 把不在 activeJobs 的進行中任務（外部 HTTP API 提交的）補登記進來，
    /// 形狀與 `resyncActiveJobs()` 一致。
    private func registerUntrackedJob(_ jobId: String) async {
        let record: JobRecord?
        do {
            record = try await services.job(id: jobId)
        } catch {
            reportError(String(localized: "讀取任務狀態失敗：\(error.localizedDescription)"))
            return
        }
        // await 期間任務可能已經收尾；再驗一次，別把終態任務復活成進行中。
        guard let job = record, let recordingId = job.recordingId,
            !job.state.isTerminal, !hasFinished(job.id),
            activeJobs[job.id] == nil
        else { return }
        activeJobs[job.id] = JobProgress(
            state: job.state, fraction: job.progress, detail: job.stage,
            recordingId: recordingId, kind: job.kind,
            retry: retryAction(for: job))
        if jobForRecording[recordingId] == nil {
            jobForRecording[recordingId] = job.id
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

extension JobRecord.Kind {
    var label: String {
        switch self {
        case .transcribeFile: return String(localized: "轉錄")
        case .retranscribe: return String(localized: "重新轉錄")
        case .identify: return String(localized: "語者辨識")
        case .postprocess: return String(localized: "後處理")
        case .export: return String(localized: "匯出")
        case .summarize: return String(localized: "摘要")
        }
    }
}

extension JobRecord.State {
    /// 使用者看得懂的狀態名稱。刻意不寫 default——新增 state 時編譯器會逼
    /// 呼叫端補上翻譯，rawValue 才不會再洩漏到 UI 與 VoiceOver。
    var displayLabel: String {
        switch self {
        case .queued: return String(localized: "排隊中")
        case .decoding: return String(localized: "解碼中")
        case .transcribing: return String(localized: "轉錄中…")
        case .embedding: return String(localized: "高精度語者分析中")
        case .identifying: return String(localized: "辨識語者中")
        case .postprocessing: return String(localized: "後處理中")
        case .done: return String(localized: "完成")
        case .failed: return String(localized: "失敗")
        case .canceled: return String(localized: "已取消")
        }
    }
}
