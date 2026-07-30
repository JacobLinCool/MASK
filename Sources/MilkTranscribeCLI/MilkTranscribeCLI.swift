import Foundation
import MilkTranscribeCore
import MilkTranscribeData
import MilkTranscribeEngine
import MilkTranscribeRemote
import MilkTranscribeServer

@main
struct MilkTranscribeCLI {
    /// 原始 stdout。上游套件（模型載入等）會直接 print 到 stdout 污染機器可讀輸出，
    /// 所以啟動時把 fd1 導到 stderr，真正的結果輸出一律走這個保留下來的 fd。
    nonisolated(unsafe) static var realStdout = FileHandle.standardOutput

    static func main() async {
        realStdout = FileHandle(fileDescriptor: dup(STDOUT_FILENO), closeOnDealloc: false)
        dup2(STDERR_FILENO, STDOUT_FILENO)

        var arguments = Array(CommandLine.arguments.dropFirst())
        guard let command = arguments.first else {
            printUsage()
            exit(64)
        }
        arguments.removeFirst()

        do {
            switch command {
            case "transcribe":
                try await runTranscribe(arguments)
            case "stats":
                try await runStats(arguments)
            case "serve":
                try await runServe(arguments)
            case "--help", "-h", "help":
                printUsage()
            default:
                eprint("未知指令：\(command)\n")
                printUsage()
                exit(64)
            }
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            eprint("❌ \(message)")
            exit(1)
        }
    }

    // MARK: - transcribe

    static func runTranscribe(_ arguments: [String]) async throws {
        var fileArgument: String?
        var dbPath: String?
        var dataDir: String?
        var modelRepo = MossTranscriber.defaultRepo
        var maxTokens: Int?
        var chunkDuration: Double?
        var chainRaw: String?
        var remoteURL: String?
        var remoteToken: String?
        var remoteModelId: String?
        var jsonOutput = false
        var verbose = false

        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            func next() throws -> String {
                index += 1
                guard index < arguments.count else {
                    throw CLIError.missingValue(argument)
                }
                return arguments[index]
            }
            switch argument {
            case "--db": dbPath = try next()
            case "--data-dir": dataDir = try next()
            case "--model": modelRepo = try next()
            case "--max-tokens": maxTokens = Int(try next())
            case "--chunk-duration": chunkDuration = Double(try next())
            case "--chain": chainRaw = try next()
            case "--remote-url": remoteURL = try next()
            case "--remote-token": remoteToken = try next()
            case "--remote-model": remoteModelId = try next()
            case "--json": jsonOutput = true
            case "--verbose", "-v": verbose = true
            default:
                if argument.hasPrefix("-") {
                    throw CLIError.unknownOption(argument)
                }
                fileArgument = argument
            }
            index += 1
        }

        guard let fileArgument else {
            eprint("用法：milk-transcribe transcribe <音訊檔> [--json] [--verbose] [--db 路徑] [--data-dir 路徑] [--model repo] [--max-tokens N] [--chunk-duration 秒]")
            exit(64)
        }

        let fileURL = URL(fileURLWithPath: (fileArgument as NSString).expandingTildeInPath)
        let services = try makeServices(
            dbPath: dbPath,
            dataDir: dataDir,
            modelRepo: modelRepo,
            remote: RemoteCLIOptions(
                url: remoteURL,
                token: remoteToken,
                modelId: remoteModelId))

        let options = TranscriptionOptions(maxTokens: maxTokens, chunkDuration: chunkDuration)
        let chain = chainRaw.map { services.postProcess.parseChain($0) }
        let stream = await services.events.subscribe()
        let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
            fileURL: fileURL, options: options, chain: chain)

        eprint("任務 \(jobId)・錄音 \(recordingId)")

        var failedMessage: String?
        var transcriptId: String?
        eventLoop: for await event in stream {
            guard event.concerns(jobId: jobId) else { continue }
            switch event {
            case .resync:
                // 事件 buffer 溢位：回查 DB 對齊，終態就直接收工。
                guard let job = try await services.job(id: jobId),
                    job.state.isTerminal
                else { continue }
                switch job.state {
                case .done:
                    transcriptId = try await services.recordings
                        .fetch(id: recordingId)?.activeTranscriptId
                    eprintInline("\r")
                    eprint("✅ 完成")
                case .canceled:
                    failedMessage = String(localized: "任務已取消")
                default:
                    failedMessage = job.error ?? String(localized: "任務失敗")
                }
                break eventLoop
            case .stateChanged(_, let state, _):
                eprint("▶ \(stateLabel(state))")
            case .progress(_, let fraction, let detail):
                let percent = String(format: "%5.1f%%", fraction * 100)
                let suffix = detail.map { "　\($0)" } ?? ""
                eprintInline("\r⏳ \(percent)\(suffix)          ")
            case .summaryToken:
                continue
            case .partialSegmentsReset(_, let chunkIndex):
                if verbose {
                    eprint("\n  ↻ 區塊 \(chunkIndex + 1) 重試，捨棄前次預覽")
                }
            case .partialSegments(_, let segments):
                if verbose {
                    for segment in segments {
                        eprint(
                            String(
                                format: "\n  [%7.1f–%7.1f] %@ %@",
                                segment.start, segment.end,
                                segment.speakerLabel ?? "S??", segment.text))
                    }
                }
            case .completed(_, _, let tid):
                transcriptId = tid
                eprintInline("\r")
                eprint("✅ 完成")
                break eventLoop
            case .failed(_, let message):
                failedMessage = message
                break eventLoop
            }
        }

        if let failedMessage {
            throw CLIError.jobFailed(failedMessage)
        }
        guard let transcriptId else {
            throw CLIError.jobFailed("事件流結束但任務未完成")
        }

        let recording = try await services.recordings.fetch(id: recordingId)
        let segments = try await services.transcripts.segments(transcriptId: transcriptId)
        let speakers = Set(segments.compactMap(\.localSpeakerLabel))

        if jsonOutput {
            let output = TranscribeOutput(
                jobId: jobId,
                recordingId: recordingId,
                transcriptId: transcriptId,
                durationSeconds: recording?.durationSeconds ?? 0,
                segmentCount: segments.count,
                speakerCount: speakers.count,
                segments: segments.map {
                    TranscribeOutput.Segment(
                        start: $0.startTime, end: $0.endTime,
                        speaker: $0.localSpeakerLabel,
                        text: $0.displayText,
                        textRaw: $0.textRaw)
                }
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            let data = try encoder.encode(output)
            emit(String(decoding: data, as: UTF8.self))
        } else {
            let duration = recording?.durationSeconds ?? 0
            eprint(
                String(
                    format: "音長 %.1f 分鐘・%d 段・%d 位語者",
                    duration / 60, segments.count, speakers.count))
            for segment in segments {
                emit(
                    String(
                        format: "[%7.1f–%7.1f] %@ %@",
                        segment.startTime, segment.endTime,
                        segment.localSpeakerLabel ?? "S??", segment.displayText))
            }
        }
    }

    // MARK: - stats

    static func runStats(_ arguments: [String]) async throws {
        var dbPath: String?
        var index = 0
        while index < arguments.count {
            if arguments[index] == "--db", index + 1 < arguments.count {
                dbPath = arguments[index + 1]
                index += 1
            }
            index += 1
        }
        let services = try makeServices(dbPath: dbPath, dataDir: nil, modelRepo: MossTranscriber.defaultRepo)
        let overview = try await services.stats.overview()
        emit("錄音數：\(overview.recordingCount)")
        emit(String(format: "總時長：%.1f 分鐘", overview.totalDurationSeconds / 60))
        emit("總字數：\(overview.totalCharCount)")
        emit("人物數：\(overview.personCount)")
    }

    // MARK: - serve

    static func runServe(_ arguments: [String]) async throws {
        var port: UInt16 = 27121
        var token: String?
        var dbPath: String?
        var dataDir: String?
        var modelRepo = MossTranscriber.defaultRepo
        var summaryModelRepo =
            "\(MLXLMSummaryEngine.defaultRepo)@\(MLXLMSummaryEngine.defaultRevision)"
        var remoteURL: String?
        var remoteToken: String?
        var remoteModelId: String?

        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            func next() throws -> String {
                index += 1
                guard index < arguments.count else { throw CLIError.missingValue(argument) }
                return arguments[index]
            }
            switch argument {
            case "--port": port = UInt16(try next()) ?? 27121
            case "--token": token = try next()
            case "--db": dbPath = try next()
            case "--data-dir": dataDir = try next()
            case "--model": modelRepo = try next()
            case "--summary-model": summaryModelRepo = try next()
            case "--remote-url": remoteURL = try next()
            case "--remote-token": remoteToken = try next()
            case "--remote-model": remoteModelId = try next()
            default: throw CLIError.unknownOption(argument)
            }
            index += 1
        }

        let context = try makeContext(
            dbPath: dbPath, dataDir: dataDir, modelRepo: modelRepo,
            summaryModelRepo: summaryModelRepo,
            remote: RemoteCLIOptions(
                url: remoteURL,
                token: remoteToken,
                modelId: remoteModelId))
        let liveRuntime = LocalLiveRuntime(
            transcriber: context.transcriber,
            speakerEngine: context.speakerEngine,
            vadBackend: context.vadBackend,
            smartTurnBackend: context.smartTurnBackend)
        let live = LiveSessionManager(
            services: context.services,
            runtime: liveRuntime)
        await context.services.orchestrator.recoverInterruptedJobs()
        try? await context.services.identity.ensurePersonColors()
        _ = try? await context.services.collections.ensureDefaultScene()
        let removed = (try? await context.services.cleanupOrphanFiles()) ?? 0
        if removed > 0 { eprint("已清除 \(removed) 個孤兒音訊/peaks 檔") }
        let server = MilkTranscribeHTTPServer(
            services: context.services,
            configuration: ServerConfiguration(port: port, token: token),
            live: live)
        try await server.start()
        let bound = await server.boundPort ?? port
        eprint("MILK Transcribe server 已啟動：http://127.0.0.1:\(bound)")
        eprint("  API 文件  http://127.0.0.1:\(bound)/docs")
        eprint("  健康檢查  http://127.0.0.1:\(bound)/v1/health")
        if token != nil { eprint("  已啟用 bearer token 驗證") }
        eprint("Ctrl+C 結束")

        while true {
            try await Task.sleep(for: .seconds(3600))
        }
    }

    // MARK: - helpers

    struct CLIContext {
        var services: MilkTranscribeServices
        var transcriber: MossTranscriber
        var speakerEngine: HybridSpeakerAttributionEngine
        var vadBackend: LocalVADBackend
        var smartTurnBackend: LocalSmartTurnBackend
    }

    struct RemoteCLIOptions {
        var url: String? = nil
        var token: String? = nil
        var modelId: String? = nil
    }

    static func makeContext(
        dbPath: String?, dataDir: String?, modelRepo: String,
        summaryModelRepo: String =
            "\(MLXLMSummaryEngine.defaultRepo)@\(MLXLMSummaryEngine.defaultRevision)",
        remote: RemoteCLIOptions = RemoteCLIOptions()
    ) throws -> CLIContext {
        let databaseURL =
            dbPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
            ?? AppDatabase.defaultPath()
        let dataDirectory =
            dataDir.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
            ?? AppDatabase.defaultDataDirectory()
        let database = try AppDatabase(path: databaseURL)
        let resolvedModelId =
            modelRepo == MossTranscriber.defaultRepo
            ? "\(modelRepo)@\(MossTranscriber.defaultRevision)"
            : modelRepo
        try ModelIdentifier.requireCurrent(resolvedModelId)
        guard let separator = resolvedModelId.lastIndex(of: "@") else {
            throw MilkTranscribeError.invalidInput("模型必須使用 repository@immutable-revision")
        }
        let repository = String(resolvedModelId[..<separator])
        let revision = String(resolvedModelId[resolvedModelId.index(after: separator)...])
        let transcriber = MossTranscriber(
            modelRepo: repository,
            modelRevision: revision)
        let localTranscriptionBackend = LocalMossTranscriptionBackend(
            transcriber: transcriber,
            dataDirectory: dataDirectory)
        let transcriptionBackend: any TranscriptionBackend
        if let remoteURL = remote.url {
            guard let baseURL = URL(string: remoteURL) else {
                throw MilkTranscribeError.invalidInput("遠端運算 URL 無效：\(remoteURL)")
            }
            let configuration = try RemoteBackendConfiguration(
                baseURL: baseURL,
                bearerToken: remote.token,
                expectedModelId: remote.modelId ?? resolvedModelId
            ).validated()
            let remoteBackend = RemoteTranscriptionBackend(
                configuration: configuration,
                transport: URLSessionChunkTransport(
                    configuration: configuration,
                    audioStore: ManagedAudioStore(dataDirectory: dataDirectory)))
            transcriptionBackend = PreferredTranscriptionBackend(
                preferred: remoteBackend,
                fallback: localTranscriptionBackend)
        } else {
            guard remote.token == nil, remote.modelId == nil else {
                throw MilkTranscribeError.invalidInput(
                    "--remote-token/--remote-model 必須搭配 --remote-url")
            }
            transcriptionBackend = PreferredTranscriptionBackend(
                fallback: localTranscriptionBackend)
        }
        let speakerEngine = HybridSpeakerAttributionEngine()
        let resolvedSummaryModelId =
            summaryModelRepo == MLXLMSummaryEngine.defaultRepo
            ? "\(summaryModelRepo)@\(MLXLMSummaryEngine.defaultRevision)"
            : summaryModelRepo
        try ModelIdentifier.requireCurrent(resolvedSummaryModelId)
        guard let summarySeparator = resolvedSummaryModelId.lastIndex(of: "@") else {
            throw MilkTranscribeError.invalidInput(
                "摘要模型必須使用 repository@immutable-revision")
        }
        let summaryRepository =
            String(resolvedSummaryModelId[..<summarySeparator])
        let summaryRevision =
            String(resolvedSummaryModelId[
                resolvedSummaryModelId.index(after: summarySeparator)...])
        let summaryEngine = try MLXLMSummaryEngine(
            modelRepo: summaryRepository,
            modelRevision: summaryRevision)
        let vadBackend = LocalVADBackend()
        let smartTurnBackend = LocalSmartTurnBackend()
        let services = MilkTranscribeServices(
            database: database,
            transcriptionBackend: transcriptionBackend,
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
            dataDirectory: dataDirectory)
        return CLIContext(
            services: services,
            transcriber: transcriber,
            speakerEngine: speakerEngine,
            vadBackend: vadBackend,
            smartTurnBackend: smartTurnBackend)
    }

    static func makeServices(
        dbPath: String?,
        dataDir: String?,
        modelRepo: String,
        remote: RemoteCLIOptions = RemoteCLIOptions()
    ) throws -> MilkTranscribeServices {
        try makeContext(
            dbPath: dbPath,
            dataDir: dataDir,
            modelRepo: modelRepo,
            remote: remote
        ).services
    }

    static func stateLabel(_ state: JobRecord.State) -> String {
        switch state {
        case .queued: return "排隊中"
        case .decoding: return "解碼音訊"
        case .transcribing: return "轉錄中"
        case .embedding: return "抽取聲紋"
        case .identifying: return "辨識人物"
        case .postprocessing: return "後處理"
        case .done: return "完成"
        case .failed: return "失敗"
        case .canceled: return "已取消"
        }
    }

    static func printUsage() {
        eprint(
            """
            MILK Transcribe CLI — 原生轉錄與語者分割

            用法：
              milk-transcribe transcribe <音訊檔> [選項]   轉錄檔案（含語者標籤）
              milk-transcribe serve [--port N] [--token T] 啟動 HTTP API server
              milk-transcribe stats [--db 路徑]            顯示統計總覽

            transcribe 選項：
              --json               以 JSON 輸出結果（stdout）
              --verbose, -v        即時印出轉錄出的片段
              --db <路徑>          SQLite 位置（預設 ~/Library/Application Support/MILK Transcribe/milk-transcribe.sqlite）
              --data-dir <路徑>    音訊副本／peaks 存放目錄
              --model <repo@rev>   本機 HuggingFace 模型（revision 必須 immutable）
              --max-tokens <N>     覆寫 token 上限（預設按音長預算）
              --chunk-duration <秒> 覆寫切塊長度（預設 ≤45 分鐘單塊）
              --chain <ids|none>   後處理 chain（預設 opencc_s2twp,pangu；none 跳過）
              --remote-url <URL>   優先使用遠端；preflight 失敗改本機，runtime 失敗丟棄遠端結果並整份本機重跑
              --remote-token <T>   遠端 bearer token（須搭配 --remote-url）
              --remote-model <id>  遠端 repository@immutable-revision（預設同本機模型）

            serve 額外選項：
              --summary-model <repo@rev> 本機摘要模型（revision 必須 immutable）
              --remote-url/--remote-token/--remote-model 與 transcribe 相同
            """)
    }

    /// 機器可讀輸出（原始 stdout）。
    static func emit(_ message: String) {
        realStdout.write(Data((message + "\n").utf8))
    }

    static func eprint(_ message: String) {
        FileHandle.standardError.write(Data((message + "\n").utf8))
    }

    static func eprintInline(_ message: String) {
        FileHandle.standardError.write(Data(message.utf8))
    }
}

enum CLIError: Error, LocalizedError {
    case missingValue(String)
    case unknownOption(String)
    case jobFailed(String)

    var errorDescription: String? {
        switch self {
        case .missingValue(let option): return "選項 \(option) 缺少值"
        case .unknownOption(let option): return "未知選項：\(option)"
        case .jobFailed(let message): return "任務失敗：\(message)"
        }
    }
}

struct TranscribeOutput: Codable {
    var jobId: String
    var recordingId: String
    var transcriptId: String
    var durationSeconds: Double
    var segmentCount: Int
    var speakerCount: Int
    var segments: [Segment]

    struct Segment: Codable {
        var start: Double
        var end: Double
        var speaker: String?
        var text: String
        var textRaw: String?
    }
}
