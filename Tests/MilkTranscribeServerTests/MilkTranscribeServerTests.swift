import AVFoundation
import Foundation
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData
@testable import MilkTranscribeServer

/// 假後端（不碰 GPU）。
private struct ServerMockBackend: TranscriptionBackend {
    let location = ComputeLocation.local

    func state() async -> BackendState {
        BackendState(
            location: .local,
            isAvailable: true,
            modelId: "milk-transcribe-tests/transcriber@abc123",
            needsDownload: false)
    }

    func prepare() async throws {}
    func release() async {}

    func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(.progress(fraction: 0.5, detail: "mock"))
            let segments = [
                MossSegment(start: 0.0, end: 1.0, speakerLabel: "S01", text: "第一句話"),
                MossSegment(start: 1.0, end: 2.0, speakerLabel: "S02", text: "第二句,含ASCII逗號"),
            ]
            continuation.yield(.partial(segments: segments))
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: segments,
                        fullText: "第一句話 第二句,含ASCII逗號",
                        modelId: "milk-transcribe-tests/transcriber@abc123")))
            continuation.finish()
        }
    }
}

private func makeServerTestWav(at url: URL) throws {
    let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    let file = try AVAudioFile(
        forWriting: url, settings: format.settings,
        commonFormat: .pcmFormatFloat32, interleaved: false)
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 32000)!
    buffer.frameLength = 32000
    for i in 0..<32000 {
        buffer.floatChannelData![0][i] = sin(Double(i) * 0.1) > 0 ? 0.3 : -0.3
    }
    try file.write(from: buffer)
}

/// live routes 測試用 stub（不碰麥克風）。
private struct NoopLive: LiveSessionControlling {
    func start(collectionId: String?, source: LiveAudioSource) async throws -> String { "noop" }
    func subscribe() async -> AsyncStream<LiveEvent>? { nil }
    func stop() async throws -> String { throw MilkTranscribeError.liveSession("noop") }
    func cancel() async {}
    var isActive: Bool { false }
}

/// 最小的語者引擎 stub。
///
/// `identify` 端點只在「有引擎」時才受理，所以要測那條路就必須注入一個；
/// 這裡不模擬任何分群品質，只讓 pipeline 走得完。
private struct ServerMockSpeakerEngine: SpeakerAttributionEngine {
    let dimensions = 4
    let modelId =
        "milk-transcribe-tests/server-speaker@0000000000000000000000000000000000000003"

    func attribute(
        audioURL: URL,
        segments: [SpeakerEvidenceSegment],
        progress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> SpeakerAttributionResult {
        progress(1, 1)
        return SpeakerAttributionResult(
            assignments: segments.map {
                SpeakerAttribution(segmentId: $0.id, speakerId: "A", confidence: 1)
            },
            speakerCentroids: ["A": [1, 0, 0, 0]],
            diagnostics: SpeakerAttributionDiagnostics(
                localTrackletCount: segments.count,
                mossSpeakerCountByChunk: [0: 1],
                fluidEvidenceSpeakerCount: 1,
                selectedSpeakerCount: 1,
                acousticObservationCount: segments.count))
    }

    func embeddings(for windows: [[Float]]) async throws -> [[Float]] {
        windows.map { _ in [1, 0, 0, 0] }
    }
}

/// 測試環境：in-memory DB＋mock 引擎＋port 0 server。
private struct TestEnvironment {
    let server: MilkTranscribeHTTPServer
    let services: MilkTranscribeServices
    let baseURL: URL
    let temp: URL
    let token: String?
    /// 每個環境一個 ephemeral session。共用 `URLSession.shared` 會把連線池跨測試留著，
    /// server 停掉之後那些連線還掛在原本的 port 上。
    let session: URLSession

    static func start(
        token: String? = nil, withLive: Bool = false, withSpeakerEngine: Bool = false
    ) async throws -> TestEnvironment {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-server-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: ServerMockBackend(),
            speakerEngine: withSpeakerEngine ? ServerMockSpeakerEngine() : nil,
            dataDirectory: temp)
        let server = MilkTranscribeHTTPServer(
            services: services,
            configuration: ServerConfiguration(port: 0, token: token),
            live: withLive ? NoopLive() : nil)
        try await server.start()
        let port = await server.boundPort
        let bound = try #require(port)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 30
        return TestEnvironment(
            server: server, services: services,
            baseURL: URL(string: "http://127.0.0.1:\(bound)")!,
            temp: temp, token: token,
            session: URLSession(configuration: configuration))
    }

    func request(
        _ method: String, _ path: String, body: Data? = nil, authorized: Bool = true,
        bearerToken: String? = nil
    ) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: URL(string: path, relativeTo: baseURL)!)
        request.httpMethod = method
        request.httpBody = body
        if body != nil {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        if let bearerToken {
            request.setValue("Bearer \(bearerToken)", forHTTPHeaderField: "Authorization")
        } else if authorized, let token {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await session.data(for: request)
        return (data, response as! HTTPURLResponse)
    }

    /// SSE：回傳的當下 server 端已經完成訂閱（`SSE.response` 先 subscribe 才回 200），
    /// 所以呼叫端可以立刻 publish 而不必猜要等多久。
    func eventStream(jobId: String) async throws -> (
        lines: AsyncLineSequence<URLSession.AsyncBytes>, response: HTTPURLResponse
    ) {
        var request = URLRequest(
            url: baseURL.appendingPathComponent("v1/jobs/\(jobId)/events"))
        if let token {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (bytes, response) = try await session.bytes(for: request)
        return (bytes.lines, response as! HTTPURLResponse)
    }

    func cleanup() async {
        // 先斷連線再停 server：反過來的話 FlyingFox 會等 SSE 那類長連線自己收工。
        session.invalidateAndCancel()
        await server.stop()
        try? FileManager.default.removeItem(at: temp)
    }
}

/// Scoped server：cleanup **同步 await**。
///
/// `defer { Task { await env.cleanup() } }` 會把清理丟進一個沒有人等的 task：
/// 測試結束時 server socket 與 temp 目錄都還在，跑一輪下來會留下上百個孤兒目錄，
/// 而且 port 也不保證釋放。
private func withServer<T>(
    token: String? = nil,
    withLive: Bool = false,
    withSpeakerEngine: Bool = false,
    _ body: (TestEnvironment) async throws -> T
) async throws -> T {
    let env = try await TestEnvironment.start(
        token: token, withLive: withLive, withSpeakerEngine: withSpeakerEngine)
    do {
        let value = try await body(env)
        await env.cleanup()
        return value
    } catch {
        await env.cleanup()
        throw error
    }
}

@Suite("MilkTranscribeHTTPServer", .serialized, .timeLimit(.minutes(1)))
struct MilkTranscribeHTTPServerTests {

    @Test("health 免驗證且回傳版本")
    func health() async throws {
        try await withServer(token: "secret") { env in
            let (data, response) = try await env.request("GET", "v1/health", authorized: false)
            #expect(response.statusCode == 200)
            let health = try JSONDecoder().decode(HealthDTO.self, from: data)
            #expect(health.name == "MILK Transcribe")
            #expect(health.recordings == 0)
        }
    }

    @Test("token 驗證：缺 token 401、正確 token 放行")
    func auth() async throws {
        try await withServer(token: "secret") { env in
            let (_, unauthorized) = try await env.request("GET", "v1/jobs", authorized: false)
            #expect(unauthorized.statusCode == 401)

            let (_, authorized) = try await env.request("GET", "v1/jobs")
            #expect(authorized.statusCode == 200)
        }
    }

    @Test("端到端：POST 轉錄 → 輪詢 done → segments → 匯出")
    func fullFlow() async throws {
        try await withServer { env in
            let wav = env.temp.appendingPathComponent("input.wav")
            try makeServerTestWav(at: wav)

            // 建任務（chain: [] 跳過後處理，確保輸出可預期）
            struct Req: Codable {
                var path: String
                var chain: [String]
            }
            let requestBody = try JSONEncoder().encode(Req(path: wav.path, chain: []))
            let (enqueueData, enqueueResponse) = try await env.request(
                "POST", "v1/transcriptions", body: requestBody)
            #expect(enqueueResponse.statusCode == 202)
            let enqueued = try JSONDecoder().decode(EnqueuedDTO.self, from: enqueueData)

            // 輪詢到 done（mock 引擎很快）
            var job: JobDTO?
            for _ in 0..<100 {
                let (jobData, _) = try await env.request("GET", "v1/jobs/\(enqueued.jobId)")
                let decoder = JSONDecoder()
                decoder.dateDecodingStrategy = .iso8601
                let current = try decoder.decode(JobDTO.self, from: jobData)
                if current.state == "done" || current.state == "failed" {
                    job = current
                    break
                }
                try await Task.sleep(for: .milliseconds(50))
            }
            #expect(job?.state == "done")
            #expect(job?.progress == 1.0)

            // segments
            let (segmentsData, _) = try await env.request(
                "GET", "v1/recordings/\(enqueued.recordingId)/segments")
            let segments = try JSONDecoder().decode([SegmentDTO].self, from: segmentsData)
            #expect(segments.count == 2)
            #expect(segments[0].speaker == "S01")
            #expect(segments[0].text == "第一句話")

            // SRT 匯出
            let (srtData, srtResponse) = try await env.request(
                "GET", "v1/recordings/\(enqueued.recordingId)/export?format=srt")
            #expect(srtResponse.statusCode == 200)
            let srt = String(decoding: srtData, as: UTF8.self)
            #expect(srt.contains("1\n00:00:00,000 --> 00:00:01,000\nS01: 第一句話"))

            // CSV 匯出（逗號要正確引號）
            let (csvData, _) = try await env.request(
                "GET", "v1/recordings/\(enqueued.recordingId)/export?format=csv")
            let csv = String(decoding: csvData, as: UTF8.self)
            #expect(csv.contains("\"第二句,含ASCII逗號\""))

            // 統計
            let (statsData, _) = try await env.request("GET", "v1/stats/overview")
            let stats = try JSONDecoder().decode(StatsOverview.self, from: statsData)
            #expect(stats.recordingCount == 1)

            // 音訊下載只從 dataDirectory + recordingId 推導
            let storedURL = env.services.managedAudio.audioURL(for: enqueued.recordingId)
            #expect(FileManager.default.fileExists(atPath: storedURL.path))
            let (audioData, audioResponse) = try await env.request(
                "GET", "v1/recordings/\(enqueued.recordingId)/audio")
            #expect(audioResponse.statusCode == 200)
            #expect(!audioData.isEmpty)

            // 刪除：204、DB 消失、磁碟音訊副本一併移除
            let (_, deleteResponse) = try await env.request(
                "DELETE", "v1/recordings/\(enqueued.recordingId)")
            #expect(deleteResponse.statusCode == 204)
            let (_, goneResponse) = try await env.request(
                "GET", "v1/recordings/\(enqueued.recordingId)")
            #expect(goneResponse.statusCode == 404)
            #expect(!FileManager.default.fileExists(atPath: storedURL.path))
        }
    }

    @Test("audio：DB row 存在但 managed 檔缺失時明確回 404")
    func missingManagedAudio() async throws {
        try await withServer { env in
            let recording = RecordingRecord(title: "missing", sourceType: .file)
            try await env.services.recordings.insert(recording)

            let (data, response) = try await env.request(
                "GET", "v1/recordings/\(recording.id)/audio")
            #expect(response.statusCode == 404)
            let error = try JSONDecoder().decode(ErrorDTO.self, from: data)
            #expect(error.error.contains("音訊檔"))
        }
    }

    @Test("SSE：事件流到 done 後結束")
    func sseStream() async throws {
        try await withServer { env in
            let wav = env.temp.appendingPathComponent("input.wav")
            try makeServerTestWav(at: wav)

            let requestBody = try JSONEncoder().encode(["path": wav.path])
            let (enqueueData, _) = try await env.request(
                "POST", "v1/transcriptions", body: requestBody)
            let enqueued = try JSONDecoder().decode(EnqueuedDTO.self, from: enqueueData)

            let (lines, response) = try await env.eventStream(jobId: enqueued.jobId)
            #expect(response.statusCode == 200)
            #expect(
                response.value(forHTTPHeaderField: "Content-Type") == "text/event-stream")

            var eventTypes: [String] = []
            var currentEvent: String?
            var segmentPayloads: [String] = []
            for try await line in lines {
                if line.hasPrefix("event: ") {
                    currentEvent = String(line.dropFirst(7))
                    eventTypes.append(currentEvent!)
                } else if line.hasPrefix("data: "), currentEvent == "segment" {
                    segmentPayloads.append(String(line.dropFirst(6)))
                }
                if eventTypes.contains("done") || eventTypes.contains("failed") { break }
            }
            #expect(eventTypes.contains("done"))
            #expect(eventTypes.contains("segment"))
            #expect(segmentPayloads.allSatisfy { $0.contains("\"chunkIndex\":0") })
        }
    }

    @Test("SSE：收到 canceled state 後結束")
    func sseCanceledStreamTerminates() async throws {
        try await withServer { env in
            let job = JobRecord(kind: .export)
            try await env.services.jobs.insert(job)
            // `SSE.response` 在訂閱完成之後才回 200，所以收到 header 就是可靠的同步點。
            // 之前這裡用 `await Task.yield()`：server 端的訂閱在另一個 task 裡，
            // 單次 yield 不保證它已經跑到 subscribe()，事件會整批掉、reader 永久掛住。
            let (streamLines, response) = try await env.eventStream(jobId: job.id)
            #expect(response.statusCode == 200)

            // 先發完再讀：server 端的 AsyncStream 是 bufferingNewest(256)，
            // 事件不會因為還沒開始讀而掉。刻意不把讀取放進 `Task { }` 再
            // `await reader.value`——那個 await 不吃 cancellation，一旦 SSE 又漏事件，
            // 測試會永久掛住而不是被 .timeLimit 判紅。
            await env.services.events.publish(
                .partialSegments(
                    jobId: job.id,
                    segments: [
                        MossSegment(
                            start: 3,
                            end: 4,
                            speakerLabel: "S02",
                            text: "stale preview",
                            chunkIndex: 3)
                    ]))
            await env.services.events.publish(
                .partialSegmentsReset(jobId: job.id, chunkIndex: 3))
            try await env.services.jobs.updateState(id: job.id, state: .canceled)
            await env.services.events.publish(
                .stateChanged(jobId: job.id, state: .canceled, stage: nil))

            var lines: [String] = []
            for try await line in streamLines {
                lines.append(line)
            }
            #expect(lines.contains("event: state"))
            let segmentIndex = try #require(
                lines.firstIndex(of: "event: segment"))
            let resetIndex = try #require(
                lines.firstIndex(of: "event: segment_reset"))
            #expect(segmentIndex < resetIndex)
            #expect(
                lines.contains(where: {
                    $0.contains("\"chunkIndex\":3")
                        && $0.contains("stale preview")
                }))
            #expect(
                lines.contains(where: {
                    $0 == "data: {\"chunkIndex\":3}"
                }))
            #expect(lines.contains(where: { $0.contains("\"state\":\"canceled\"") }))
        }
    }

    @Test("404 與錯誤 JSON")
    func notFound() async throws {
        try await withServer { env in
            let (data, response) = try await env.request("GET", "v1/jobs/no-such-id")
            #expect(response.statusCode == 404)
            let error = try JSONDecoder().decode(ErrorDTO.self, from: data)
            #expect(error.error.contains("找不到"))

            // 不存在的檔案路徑 → 400
            let body = try JSONEncoder().encode(["path": "/tmp/no-such-file-\(UUID()).wav"])
            let (_, badResponse) = try await env.request("POST", "v1/transcriptions", body: body)
            #expect(badResponse.statusCode == 400)
        }
    }

    /// 註冊路由的 golden list。
    ///
    /// 這份清單是**刻意**要在改動 API 時一起改的：`#expect(registered.count > 30)`
    /// 那種下限式斷言可以刪掉一半 API 而測試照樣綠。
    static let goldenRoutes: Set<String> = [
        "DELETE /v1/collections/:id",
        "DELETE /v1/jobs/:id",
        "DELETE /v1/live/sessions",
        "DELETE /v1/persons/:id",
        "DELETE /v1/recordings/:id",
        "DELETE /v1/speakers/:clusterId/assign",
        "DELETE /v1/vocabulary/:termId",
        "DELETE /v1/voiceprints/:id",
        "GET /docs",
        "GET /v1/codex/summary-jobs/:jobId/context",
        "GET /v1/collections",
        "GET /v1/collections/:id/context",
        "GET /v1/collections/:id/vocabulary",
        "GET /v1/health",
        "GET /v1/jobs",
        "GET /v1/jobs/:id",
        "GET /v1/jobs/:id/events",
        "GET /v1/live/events",
        "GET /v1/openapi.json",
        "GET /v1/persons",
        "GET /v1/persons/:id",
        "GET /v1/persons/:id/voiceprints",
        "GET /v1/persons/embedding-space",
        "GET /v1/postprocess/steps",
        "GET /v1/recordings",
        "GET /v1/recordings/:id",
        "GET /v1/recordings/:id/audio",
        "GET /v1/recordings/:id/export",
        "GET /v1/recordings/:id/segments",
        "GET /v1/recordings/:id/speakers",
        "GET /v1/recordings/:id/summaries",
        "GET /v1/recordings/:id/text-artifacts",
        "GET /v1/self",
        "GET /v1/stats/collections",
        "GET /v1/stats/overview",
        "GET /v1/stats/persons",
        "GET /v1/summaries/templates",
        "PATCH /v1/persons/:id",
        "PATCH /v1/recordings/:id",
        "PATCH /v1/segments/:id",
        "PATCH /v1/speakers/:clusterId",
        "PATCH /v1/vocabulary/:termId",
        "POST /v1/codex/summary-jobs/:jobId/complete",
        "POST /v1/codex/summary-jobs/:jobId/fail",
        "POST /v1/codex/summary-jobs/:jobId/progress",
        "POST /v1/collections",
        "POST /v1/collections/:id/vocabulary",
        "POST /v1/live/sessions",
        "POST /v1/live/stop",
        "POST /v1/persons",
        "POST /v1/persons/:id/merge",
        "POST /v1/recordings/:id/identify",
        "POST /v1/recordings/:id/postprocess",
        "POST /v1/recordings/:id/retranscribe",
        "POST /v1/recordings/:id/speakers",
        "POST /v1/recordings/:id/summaries",
        "POST /v1/segments/:id/speaker/suggestion",
        "POST /v1/speakers/:clusterId/assign",
        "POST /v1/transcriptions",
        "PUT /v1/collections/:id/members",
        "PUT /v1/collections/:id/vocabulary",
        "PUT /v1/recordings/:id/text-artifacts/active",
        "PUT /v1/segments/:id/speaker",
        "PUT /v1/segments/:id/timing",
        "PUT /v1/self",
    ]

    /// spec 不描述的 meta 端點。
    static let specExemptRoutes: Set<String> = [
        "GET /docs", "GET /v1/openapi.json",
    ]

    private static func specKey(_ route: String) -> String? {
        let parts = route.split(separator: " ", maxSplits: 1).map(String.init)
        guard parts.count == 2 else { return nil }
        let path = parts[1]
            .split(separator: "/")
            .map { $0.hasPrefix(":") ? "{\($0.dropFirst())}" : String($0) }
            .joined(separator: "/")
        return "\(parts[0]) /\(path)"
    }

    @Test("註冊路由與 golden list 完全相等")
    func registeredRoutesMatchGoldenList() async throws {
        try await withServer(withLive: true) { env in
            let registered = Set(await env.server.registeredRoutes)
            #expect(
                registered == Self.goldenRoutes,
                """
                路由清單變了。新增的路由：\(registered.subtracting(Self.goldenRoutes))；\
                消失的路由：\(Self.goldenRoutes.subtracting(registered))。\
                改 API 時請一起更新 goldenRoutes 與 openapi.json。
                """)
            #expect(
                await env.server.registeredRoutes.count == registered.count,
                "同一條路由被註冊了兩次")
        }
    }

    @Test("OpenAPI 完備性：註冊路由與 spec 雙向相等")
    func openAPICompleteness() async throws {
        try await withServer(withLive: true) { env in
            let (data, _) = try await env.request("GET", "v1/openapi.json", authorized: false)
            let spec = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            let paths = try #require(spec?["paths"] as? [String: [String: Any]])

            var specRoutes = Set<String>()
            for (path, methods) in paths {
                for method in methods.keys {
                    specRoutes.insert("\(method.uppercased()) \(path)")
                }
            }

            let registered = Set(
                await env.server.registeredRoutes
                    .filter { !Self.specExemptRoutes.contains($0) }
                    .compactMap(Self.specKey))
            // 單向包含（spec ⊇ 註冊）不夠：spec 可以留著一條早就被刪掉的端點，
            // agent 照著它打就是 404。
            #expect(
                registered == specRoutes,
                """
                spec 缺路由：\(registered.subtracting(specRoutes))；\
                spec 多出不存在的路由：\(specRoutes.subtracting(registered))。
                """)
        }
    }

    @Test("有 body 的端點在 spec 內必須有 requestBody")
    func bodyBearingRoutesDeclareRequestBody() async throws {
        try await withServer(withLive: true) { env in
            let (data, _) = try await env.request("GET", "v1/openapi.json", authorized: false)
            let spec = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            let paths = try #require(spec?["paths"] as? [String: [String: Any]])

            // 這些端點確實不吃 body（純動作或以 query/path 表達全部輸入）。
            let bodyless: Set<String> = [
                "POST /v1/recordings/{id}/retranscribe",
                "POST /v1/live/stop",
                "POST /v1/codex/summary-jobs/{jobId}/fail",
            ]
            for (path, methods) in paths {
                for (method, operation) in methods
                where ["post", "put", "patch"].contains(method.lowercased()) {
                    let key = "\(method.uppercased()) \(path)"
                    guard !bodyless.contains(key) else { continue }
                    let details = operation as? [String: Any]
                    #expect(
                        details?["requestBody"] != nil,
                        "spec 沒有描述 \(key) 的 requestBody——agent 只能用猜的")
                }
            }
        }
    }

    @Test("除了白名單以外的每條路由，缺 token 一律 401")
    func everyRouteRequiresToken() async throws {
        try await withServer(token: "secret", withLive: true) { env in
            // 免驗證是刻意的白名單：health 與 docs 是探測用，codex callback 走
            // 自己那組短效 token。其餘任何一條漏掉 auth 都是資料外洩。
            let unauthenticated: Set<String> = [
                "GET /v1/health",
                "GET /v1/openapi.json",
                "GET /docs",
                "GET /v1/codex/summary-jobs/:jobId/context",
                "POST /v1/codex/summary-jobs/:jobId/progress",
                "POST /v1/codex/summary-jobs/:jobId/complete",
                "POST /v1/codex/summary-jobs/:jobId/fail",
            ]
            for route in await env.server.registeredRoutes {
                guard !unauthenticated.contains(route) else { continue }
                let parts = route.split(separator: " ", maxSplits: 1).map(String.init)
                guard parts.count == 2 else { continue }
                // 路徑參數填一個不存在的 id：401 必須在「找不到」之前發生。
                let path = parts[1]
                    .dropFirst()
                    .split(separator: "/")
                    .map { $0.hasPrefix(":") ? "no-such-id" : String($0) }
                    .joined(separator: "/")
                let (_, response) = try await env.request(
                    parts[0], path, authorized: false)
                #expect(
                    response.statusCode == 401,
                    "\(route) 沒有要求 token（回 \(response.statusCode)）")
            }
        }
    }

    @Test("統計端點")
    func statsEndpoints() async throws {
        try await withServer { env in
            let (personsData, personsResponse) = try await env.request("GET", "v1/stats/persons")
            #expect(personsResponse.statusCode == 200)
            #expect(try JSONDecoder().decode([PersonStats].self, from: personsData).isEmpty)

            let (collectionsData, collectionsResponse) = try await env.request(
                "GET", "v1/stats/collections")
            #expect(collectionsResponse.statusCode == 200)
            #expect(
                try JSONDecoder().decode([CollectionStats].self, from: collectionsData).isEmpty)
        }
    }

    @Test("openapi.json 與 /docs 可存取")
    func docs() async throws {
        try await withServer(token: "secret") { env in
            let (openapiData, openapiResponse) = try await env.request(
                "GET", "v1/openapi.json", authorized: false)
            #expect(openapiResponse.statusCode == 200)
            let spec = try JSONSerialization.jsonObject(with: openapiData) as? [String: Any]
            #expect((spec?["openapi"] as? String)?.hasPrefix("3.") == true)

            let (docsData, docsResponse) = try await env.request("GET", "docs", authorized: false)
            #expect(docsResponse.statusCode == 200)
            #expect(String(decoding: docsData, as: UTF8.self).contains("MILK Transcribe API"))
        }
    }

    @Test("Codex 摘要 callback：短效 token、進度與完成結果")
    func codexSummaryCallbacks() async throws {
        try await withServer(token: "global-secret") { env in
            let recording = RecordingRecord(title: "Codex 測試會議", sourceType: .file)
            try await env.services.recordings.insert(recording)
            let transcript = TranscriptRecord(
                recordingId: recording.id,
                engine: "test",
                modelRevision: "test/transcriber@abc123")
            try await env.services.transcripts.insertTranscript(
                transcript,
                segments: [
                    SegmentRecord(
                        transcriptId: transcript.id, idx: 0, startTime: 0, endTime: 2,
                        textRaw: "今天完成 callback", localSpeakerLabel: "S01")
                ])
            let launch = try await env.services.codexSummaries.start(
                recordingId: recording.id, template: .tldr)
            let root = "v1/codex/summary-jobs/\(launch.jobId)"

            let (_, rejected) = try await env.request(
                "GET", "\(root)/context", authorized: false, bearerToken: "wrong")
            #expect(rejected.statusCode == 401)

            let (contextData, contextResponse) = try await env.request(
                "GET", "\(root)/context", authorized: false,
                bearerToken: launch.capabilityToken)
            #expect(contextResponse.statusCode == 200)
            let context = try JSONDecoder().decode(CodexSummaryContext.self, from: contextData)
            #expect(context.recordingTitle == "Codex 測試會議")
            #expect(context.transcript.first?.contains("今天完成 callback") == true)

            let progressBody = try JSONEncoder().encode(
                CodexSummaryProgress(fraction: 0.6, detail: "比較不同發言者"))
            let (_, progressResponse) = try await env.request(
                "POST", "\(root)/progress", body: progressBody, authorized: false,
                bearerToken: launch.capabilityToken)
            #expect(progressResponse.statusCode == 200)

            let completeBody = try JSONEncoder().encode(
                CodexSummaryCompletion(content: "## 重點\n- callback 已完成"))
            let (_, completeResponse) = try await env.request(
                "POST", "\(root)/complete", body: completeBody, authorized: false,
                bearerToken: launch.capabilityToken)
            #expect(completeResponse.statusCode == 200)
            let summary = try await env.services.summaries.fetch(
                recordingId: recording.id, template: SummaryTemplate.tldr.rawValue)
            #expect(summary?.engine == "Codex")
            #expect(summary?.content.contains("callback 已完成") == true)

            let (_, expired) = try await env.request(
                "GET", "\(root)/context", authorized: false,
                bearerToken: launch.capabilityToken)
            #expect(expired.statusCode == 404)
        }
    }
}

@Suite("Vocabulary + self API", .serialized, .timeLimit(.minutes(1)))
struct VocabularyAPITests {

    private func json(_ object: [String: Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: object)
    }

    private var decoder: JSONDecoder {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601  // matches the server's encoder
        return d
    }

    @Test("場景詞彙表 CRUD＋去重＋active 標記")
    func vocabularyCRUD() async throws {
        try await withServer { env in
            let (cData, cResp) = try await env.request(
                "POST", "v1/collections", body: try json(["name": "工作"]))
            #expect(cResp.statusCode == 201)
            let collection = try decoder.decode(CollectionDTO.self, from: cData)

            let base = "v1/collections/\(collection.id)/vocabulary"
            let (_, add1) = try await env.request("POST", base, body: try json(["term": "易用性評估"]))
            #expect(add1.statusCode == 201)
            // 重複詞：去重（仍成功回應，但清單不增加）
            _ = try await env.request("POST", base, body: try json(["term": "易用性評估"]))
            let (pinData, add2) = try await env.request(
                "POST", base, body: try json(["term": "京都", "pinned": true]))
            #expect(add2.statusCode == 201)
            let pinnedTerm = try decoder.decode(VocabularyTermDTO.self, from: pinData)
            #expect(pinnedTerm.pinned)

            let (listData, listResp) = try await env.request("GET", base)
            #expect(listResp.statusCode == 200)
            let terms = try decoder.decode([VocabularyTermDTO].self, from: listData)
            #expect(terms.count == 2, "重複詞應去重")
            let allActive = terms.allSatisfy { $0.active }
            #expect(allActive, "兩詞都在啟用集")

            // 刪除一個 → 剩一個
            let deleteId = try #require(terms.first { $0.term == "易用性評估" }?.id)
            let (_, delResp) = try await env.request("DELETE", "v1/vocabulary/\(deleteId)")
            #expect(delResp.statusCode == 204)
            let (afterData, _) = try await env.request("GET", base)
            let after = try decoder.decode([VocabularyTermDTO].self, from: afterData)
            #expect(after.map(\.term) == ["京都"])
        }
    }

    @Test("agent 迴圈：讀 context → 整組寫回詞彙表 → 別稱可讀可寫")
    func agentContextLoop() async throws {
        try await withServer { env in
            // 場景＋成員（帶別稱）＋詞彙
            let (cData, _) = try await env.request(
                "POST", "v1/collections", body: try json(["name": "每週會議"]))
            let scene = try decoder.decode(CollectionDTO.self, from: cData)
            let (pData, _) = try await env.request(
                "POST", "v1/persons", body: try json(["name": "王小明"]))
            let person = try decoder.decode(PersonDTO.self, from: pData)
            #expect(person.aliases.isEmpty)

            // 別稱可寫（先前 PATCH 不支援 aliases，這條是死路）
            let (patched, patchResp) = try await env.request(
                "PATCH", "v1/persons/\(person.id)",
                body: try json(["aliases": ["小明", " 明哥 ", ""]]))
            #expect(patchResp.statusCode == 200)
            let updated = try decoder.decode(PersonDTO.self, from: patched)
            #expect(updated.aliases == ["小明", "明哥"], "應 trim 並去掉空字串")

            _ = try await env.request(
                "PUT", "v1/collections/\(scene.id)/members",
                body: try json(["personIds": [person.id]]))
            _ = try await env.request(
                "POST", "v1/collections/\(scene.id)/vocabulary", body: try json(["term": "舊詞"]))

            // 讀 context：成員別稱、詞彙、實際送出的 prompt 都在同一包
            let (ctxData, ctxResp) = try await env.request(
                "GET", "v1/collections/\(scene.id)/context")
            #expect(ctxResp.statusCode == 200)
            let context = try decoder.decode(SceneContextDTO.self, from: ctxData)
            #expect(context.scene.id == scene.id)
            #expect(context.members.first?.aliases == ["小明", "明哥"])
            #expect(context.vocabulary.map(\.term) == ["舊詞"])
            let prompt = try #require(context.effectiveHotwordPrompt)
            #expect(prompt.contains("舊詞"))
            #expect(prompt.contains("小明"), "成員別稱應進 hotword")

            // 整組寫回（agent 整理結果）
            let (putData, putResp) = try await env.request(
                "PUT", "v1/collections/\(scene.id)/vocabulary",
                body: try json([
                    "terms": [
                        ["term": "易用性評估", "pinned": true],
                        ["term": "舊詞"],
                        ["term": "  "],
                    ]
                ]))
            #expect(putResp.statusCode == 200)
            let written = try decoder.decode([VocabularyTermDTO].self, from: putData)
            #expect(Set(written.map(\.term)) == ["易用性評估", "舊詞"], "空白詞應被丟棄")
            #expect(written.first { $0.term == "易用性評估" }?.pinned == true)

            // 沒列進去的詞會被移除（整組取代語意）
            let (afterData, _) = try await env.request(
                "PUT", "v1/collections/\(scene.id)/vocabulary",
                body: try json(["terms": [["term": "只剩這個"]]]))
            let after = try decoder.decode([VocabularyTermDTO].self, from: afterData)
            #expect(after.map(\.term) == ["只剩這個"])
        }
    }

    @Test("context 的 transcripts=none 只回中繼資料")
    func contextWithoutTranscripts() async throws {
        try await withServer { env in
            let wav = env.temp.appendingPathComponent("ctx.wav")
            try makeServerTestWav(at: wav)
            struct Req: Codable {
                var path: String
                var chain: [String]
            }
            let (enqData, _) = try await env.request(
                "POST", "v1/transcriptions",
                body: try JSONEncoder().encode(Req(path: wav.path, chain: [])))
            let enqueued = try JSONDecoder().decode(EnqueuedDTO.self, from: enqData)
            for _ in 0..<100 {
                let (jobData, _) = try await env.request("GET", "v1/jobs/\(enqueued.jobId)")
                let d = JSONDecoder()
                d.dateDecodingStrategy = .iso8601
                if try d.decode(JobDTO.self, from: jobData).state == "done" { break }
                try await Task.sleep(for: .milliseconds(50))
            }

            // 未指定場景的錄音歸屬預設場景
            _ = try await env.services.collections.ensureDefaultScene()
            let base = "v1/collections/\(CollectionRecord.defaultId)/context"

            let (fullData, _) = try await env.request("GET", base)
            let full = try decoder.decode(SceneContextDTO.self, from: fullData)
            let recording = try #require(full.recordings.first { $0.id == enqueued.recordingId })
            #expect(recording.hasTranscript)
            #expect(recording.transcript?.isEmpty == false, "預設應帶逐字稿")

            let (noneData, _) = try await env.request("GET", "\(base)?transcripts=none")
            let none = try decoder.decode(SceneContextDTO.self, from: noneData)
            let lean = try #require(none.recordings.first { $0.id == enqueued.recordingId })
            #expect(lean.hasTranscript, "中繼資料仍要說明有逐字稿")
            #expect(lean.transcript == nil)
        }
    }

    @Test("人工編修 API：改語者／改名／新增語者／改時間")
    func manualEditAPI() async throws {
        try await withServer { env in
            // 轉錄一段（mock 引擎產出 2 段、2 個 local label）
            let wav = env.temp.appendingPathComponent("edit.wav")
            try makeServerTestWav(at: wav)
            struct Req: Codable {
                var path: String
                var chain: [String]
            }
            let (enqData, _) = try await env.request(
                "POST", "v1/transcriptions",
                body: try JSONEncoder().encode(Req(path: wav.path, chain: [])))
            let enq = try JSONDecoder().decode(EnqueuedDTO.self, from: enqData)
            for _ in 0..<100 {
                let (jobData, _) = try await env.request("GET", "v1/jobs/\(enq.jobId)")
                let d = JSONDecoder()
                d.dateDecodingStrategy = .iso8601
                if try d.decode(JobDTO.self, from: jobData).state == "done" { break }
                try await Task.sleep(for: .milliseconds(50))
            }

            // 人工新增語者
            let (newData, newResp) = try await env.request(
                "POST", "v1/recordings/\(enq.recordingId)/speakers",
                body: try json(["label": "旁聽者"]))
            #expect(newResp.statusCode == 201)
            let created = try JSONDecoder().decode(SpeakerClusterDTO.self, from: newData)
            #expect(created.label == "旁聽者")

            // 改某一句的語者
            let (segData, _) = try await env.request(
                "GET", "v1/recordings/\(enq.recordingId)/segments")
            let segments = try JSONDecoder().decode([SegmentDTO].self, from: segData)
            let first = try #require(segments.first)
            #expect(!first.speakerManual)

            // 改文字會建立新的 human-edit artifact；null 會還原最近的非人工祖先。
            let (editedTextData, editedTextResponse) = try await env.request(
                "PATCH", "v1/segments/\(first.id)",
                body: try json(["text": "人工修正文句"]))
            #expect(editedTextResponse.statusCode == 200)
            let editedText = try JSONDecoder().decode(
                SegmentDTO.self, from: editedTextData)
            #expect(editedText.text == "人工修正文句")
            #expect(editedText.isHumanEdited)

            let (restoredTextData, restoredTextResponse) = try await env.request(
                "PATCH", "v1/segments/\(first.id)",
                body: try json(["text": NSNull()]))
            #expect(restoredTextResponse.statusCode == 200)
            let restoredText = try JSONDecoder().decode(
                SegmentDTO.self, from: restoredTextData)
            #expect(restoredText.text == first.textRaw)
            #expect(!restoredText.isHumanEdited)

            let (movedData, movedResp) = try await env.request(
                "PUT", "v1/segments/\(first.id)/speaker",
                body: try json(["clusterId": created.id]))
            #expect(movedResp.statusCode == 200)
            let moved = try JSONDecoder().decode(SegmentDTO.self, from: movedData)
            #expect(moved.clusterId == created.id)
            #expect(moved.speakerManual, "改過的句子必須標為人工")

            // 改名（並還原）
            let (renamedData, renameResp) = try await env.request(
                "PATCH", "v1/speakers/\(created.id)", body: try json(["label": "訪客"]))
            #expect(renameResp.statusCode == 200)
            #expect(try JSONDecoder().decode(SpeakerClusterDTO.self, from: renamedData).label == "訪客")

            // 改時間邊界
            let (timedData, timedResp) = try await env.request(
                "PUT", "v1/segments/\(first.id)/timing",
                body: try json(["startTime": 0.5, "endTime": 2.25]))
            #expect(timedResp.statusCode == 200)
            let timed = try JSONDecoder().decode(SegmentDTO.self, from: timedData)
            #expect(timed.start == 0.5)
            #expect(timed.end == 2.25)

            // 無效時間要被擋
            let (_, badResp) = try await env.request(
                "PUT", "v1/segments/\(first.id)/timing",
                body: try json(["startTime": 5.0, "endTime": 1.0]))
            #expect(badResp.statusCode >= 400)

            // 解除指派
            let (clearedData, _) = try await env.request(
                "PUT", "v1/segments/\(first.id)/speaker", body: try json([:] as [String: String]))
            #expect(try JSONDecoder().decode(SegmentDTO.self, from: clearedData).clusterId == nil)
        }
    }

    @Test("self 人物 onboarding：未設定 404、PUT 建立、GET 取回")
    func selfPerson() async throws {
        try await withServer { env in
            let (_, missing) = try await env.request("GET", "v1/self")
            #expect(missing.statusCode == 404)

            let (putData, putResp) = try await env.request(
                "PUT", "v1/self", body: try json(["name": "振可", "aliases": ["小前", "阿前"]]))
            #expect(putResp.statusCode == 201)
            let created = try JSONDecoder().decode(SelfPersonDTO.self, from: putData)
            #expect(created.name == "振可")
            #expect(created.aliases == ["小前", "阿前"])

            let (getData, getResp) = try await env.request("GET", "v1/self")
            #expect(getResp.statusCode == 200)
            let fetched = try JSONDecoder().decode(SelfPersonDTO.self, from: getData)
            #expect(fetched.id == created.id)
            #expect(fetched.aliases == ["小前", "阿前"])

            // 再次 PUT 應更新同一個（不新建）
            let (upData, upResp) = try await env.request(
                "PUT", "v1/self", body: try json(["name": "振可", "aliases": ["阿前仔"]]))
            #expect(upResp.statusCode == 200)
            let updated = try JSONDecoder().decode(SelfPersonDTO.self, from: upData)
            #expect(updated.id == created.id, "self 唯一，PUT 為 upsert")
            #expect(updated.aliases == ["阿前仔"])
        }
    }
}


@Suite("破壞性重跑與任務控制 API", .serialized, .timeLimit(.minutes(1)))
struct DestructiveRerunAPITests {

    private struct TranscribeRequest: Codable {
        var path: String
        var chain: [String]
    }

    /// 透過 API 轉錄一段（不跑後處理），回傳 recordingId 與 transcriptId。
    private func transcribe(
        _ env: TestEnvironment, name: String = "input.wav"
    ) async throws -> (recordingId: String, transcriptId: String) {
        let wav = env.temp.appendingPathComponent(name)
        try makeServerTestWav(at: wav)
        let (enqueueData, _) = try await env.request(
            "POST", "v1/transcriptions",
            body: try JSONEncoder().encode(
                TranscribeRequest(path: wav.path, chain: [])))
        let enqueued = try JSONDecoder().decode(EnqueuedDTO.self, from: enqueueData)
        let finished = try await env.services.orchestrator.waitUntilFinished(
            jobId: enqueued.jobId)
        #expect(finished.state == .done)
        let recording = try #require(
            try await env.services.recordings.fetch(id: enqueued.recordingId))
        return (enqueued.recordingId, try #require(recording.activeTranscriptId))
    }

    /// 等 job 落地並回傳它建立的 processing run。
    private func runForJob(
        _ env: TestEnvironment, jobId: String, transcriptId: String
    ) async throws -> ProcessingRunRecord {
        _ = try await env.services.orchestrator.waitUntilFinished(jobId: jobId)
        return try #require(
            try await env.services.artifacts.runs(transcriptId: transcriptId)
                .first { $0.jobId == jobId })
    }

    private struct JobIdDTO: Codable { var jobId: String }

    // MARK: - POST /v1/recordings/:id/postprocess

    @Test("postprocess：空 body ⇒ preserve（維持既有呼叫端的行為）")
    func postprocessEmptyBodyIsPreserve() async throws {
        try await withServer { env in
            let (recordingId, transcriptId) = try await transcribe(env)
            let (data, response) = try await env.request(
                "POST", "v1/recordings/\(recordingId)/postprocess")
            #expect(response.statusCode == 202)
            let job = try JSONDecoder().decode(JobIdDTO.self, from: data)
            let run = try await runForJob(
                env, jobId: job.jobId, transcriptId: transcriptId)
            #expect(run.manualOverride == .preserve)
        }
    }

    @Test("postprocess：manualOverride overwrite 一路傳到 processing_runs")
    func postprocessOverwriteReachesTheDatabase() async throws {
        try await withServer { env in
            let (recordingId, transcriptId) = try await transcribe(env)
            let body = try JSONSerialization.data(
                withJSONObject: ["chain": ["pangu"], "manualOverride": "overwrite"])
            let (data, response) = try await env.request(
                "POST", "v1/recordings/\(recordingId)/postprocess", body: body)
            #expect(response.statusCode == 202)
            let job = try JSONDecoder().decode(JobIdDTO.self, from: data)
            let run = try await runForJob(
                env, jobId: job.jobId, transcriptId: transcriptId)
            #expect(run.manualOverride == .overwrite)
        }
    }

    /// 舊版合法的 `text=processed` 語義是「機器處理後、不含人工編修」。列舉收斂成
    /// raw|current 之後若還靜默退回 current，呼叫端會拿到語義相反的檔案而且是 200。
    @Test("export：text 未知值回 400，不得靜默退回 current")
    func exportRejectsUnknownTextLayer() async throws {
        try await withServer { env in
            let (recordingId, _) = try await transcribe(env)
            let (data, response) = try await env.request(
                "GET", "v1/recordings/\(recordingId)/export?format=txt&text=processed")
            #expect(response.statusCode == 400)
            let error = try JSONDecoder().decode(ErrorDTO.self, from: data)
            #expect(error.error.contains("text"))

            let (_, ok) = try await env.request(
                "GET", "v1/recordings/\(recordingId)/export?format=txt&text=raw")
            #expect(ok.statusCode == 200)
        }
    }

    /// `{"name":""}` 原本是靜默 200 no-op：回傳的還是舊名字，呼叫端會以為改名成功。
    @Test("PATCH /v1/persons/:id：name 空字串回 400，不得靜默 no-op")
    func patchPersonRejectsEmptyName() async throws {
        try await withServer { env in
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            let (createData, _) = try await env.request(
                "POST", "v1/persons",
                body: try JSONSerialization.data(withJSONObject: ["name": "王小明"]))
            let person = try decoder.decode(PersonDTO.self, from: createData)

            for name in ["", "   "] {
                let (_, response) = try await env.request(
                    "PATCH", "v1/persons/\(person.id)",
                    body: try JSONSerialization.data(withJSONObject: ["name": name]))
                #expect(
                    response.statusCode == 400,
                    "name=\"\(name)\" 回了 \(response.statusCode)")
            }
            let (afterData, _) = try await env.request("GET", "v1/persons/\(person.id)")
            let after = try decoder.decode(PersonDTO.self, from: afterData)
            #expect(after.name == "王小明")
        }
    }

    /// 「錄音在、但還沒轉錄」是呼叫端改請求就能修好的前置條件，必須是 4xx，
    /// 而且要和「id 打錯」（404）分得出來，否則 agent 無從判斷該去轉錄還是該檢查 id。
    @Test("尚未轉錄的錄音：postprocess／identify／summaries 回 400；id 打錯才是 404")
    func jobsOnUntranscribedRecordingAreBadRequest() async throws {
        try await withServer(withSpeakerEngine: true) { env in
            let recording = RecordingRecord(title: "尚未轉錄", sourceType: .file)
            try await env.services.recordings.insert(recording)

            let cases: [(path: String, body: Data?)] = [
                ("postprocess", nil),
                ("identify", nil),
                (
                    "summaries",
                    try JSONSerialization.data(
                        withJSONObject: ["template": "tldr"])
                ),
            ]
            for testCase in cases {
                let (data, response) = try await env.request(
                    "POST",
                    "v1/recordings/\(recording.id)/\(testCase.path)",
                    body: testCase.body)
                #expect(
                    response.statusCode == 400,
                    "\(testCase.path) 回了 \(response.statusCode)")
                let error = try JSONDecoder().decode(ErrorDTO.self, from: data)
                #expect(error.error.contains("轉錄"))
            }
            #expect(try await env.services.jobs.list(limit: 100).isEmpty)

            let (_, missing) = try await env.request(
                "POST", "v1/recordings/does-not-exist/identify")
            #expect(missing.statusCode == 404)
        }
    }

    @Test("postprocess：manualOverride 打錯字回 400，不得靜默退回 preserve")
    func postprocessRejectsUnknownPolicy() async throws {
        try await withServer { env in
            let (recordingId, _) = try await transcribe(env)
            let body = try JSONSerialization.data(
                withJSONObject: ["manualOverride": "overwirte"])
            let (data, response) = try await env.request(
                "POST", "v1/recordings/\(recordingId)/postprocess", body: body)
            // 靜默退回 preserve 會讓呼叫端以為做了破壞性動作、實際什麼都沒發生。
            #expect(response.statusCode == 400)
            let error = try JSONDecoder().decode(ErrorDTO.self, from: data)
            #expect(error.error.contains("manualOverride"))
            // 沒有 job 被建立。
            #expect(try await env.services.jobs.list(limit: 100).count == 1)
        }
    }

    @Test("postprocess：manualOverride 明寫 null 或缺欄位都是 preserve")
    func postprocessNullPolicyIsPreserve() async throws {
        try await withServer { env in
            let (recordingId, transcriptId) = try await transcribe(env)
            let body = try JSONSerialization.data(
                withJSONObject: ["chain": ["pangu"], "manualOverride": NSNull()])
            let (data, _) = try await env.request(
                "POST", "v1/recordings/\(recordingId)/postprocess", body: body)
            let job = try JSONDecoder().decode(JobIdDTO.self, from: data)
            let run = try await runForJob(
                env, jobId: job.jobId, transcriptId: transcriptId)
            #expect(run.manualOverride == .preserve)
        }
    }

    // MARK: - POST /v1/recordings/:id/identify

    @Test("identify：無 body 仍然合法且是 preserve")
    func identifyWithoutBodyStillWorks() async throws {
        try await withServer(withSpeakerEngine: true) { env in
            let (recordingId, _) = try await transcribe(env)
            // 現有呼叫端（App／CLI／既有測試）都不送 body，強制解 JSON 會整個端點壞掉。
            let (data, response) = try await env.request(
                "POST", "v1/recordings/\(recordingId)/identify")
            #expect(response.statusCode == 202)
            let job = try JSONDecoder().decode(JobIdDTO.self, from: data)
            let payload = try JSONDecoder().decode(
                IdentifyJobPayload.self,
                from: Data(
                    try #require(
                        try await env.services.jobs.fetch(id: job.jobId)?.payload
                    ).utf8))
            #expect(payload.manualOverride == .preserve)
        }
    }

    @Test("identify：manualOverride overwrite 寫進 job payload；打錯字回 400")
    func identifyOverwriteAndValidation() async throws {
        try await withServer(withSpeakerEngine: true) { env in
            let (recordingId, _) = try await transcribe(env)
            let body = try JSONSerialization.data(
                withJSONObject: ["manualOverride": "overwrite"])
            let (data, response) = try await env.request(
                "POST", "v1/recordings/\(recordingId)/identify", body: body)
            #expect(response.statusCode == 202)
            let job = try JSONDecoder().decode(JobIdDTO.self, from: data)
            let payload = try JSONDecoder().decode(
                IdentifyJobPayload.self,
                from: Data(
                    try #require(
                        try await env.services.jobs.fetch(id: job.jobId)?.payload
                    ).utf8))
            #expect(payload.manualOverride == .overwrite)

            let bogus = try JSONSerialization.data(
                withJSONObject: ["manualOverride": "yes"])
            let (_, badResponse) = try await env.request(
                "POST", "v1/recordings/\(recordingId)/identify", body: bogus)
            #expect(badResponse.statusCode == 400)
        }
    }

    // MARK: - DELETE /v1/jobs/:id

    @Test("DELETE /v1/jobs/:id：canceled / alreadyFinished / notFound 都回 200 帶 outcome")
    func cancelJobEndpoint() async throws {
        struct CancelResponse: Codable {
            var canceled: Bool
            var outcome: String
        }
        try await withServer { env in
            let queued = JobRecord(kind: .export)
            try await env.services.jobs.insert(queued)

            // 不存在的 job：維持 200（既有 agent skill 沒有處理 404 的分支）。
            let (missingData, missingResponse) = try await env.request(
                "DELETE", "v1/jobs/no-such-job")
            #expect(missingResponse.statusCode == 200)
            let missing = try JSONDecoder().decode(
                CancelResponse.self, from: missingData)
            #expect(missing.outcome == "notFound")
            #expect(!missing.canceled)

            // 既不在佇列也不在執行中的孤兒 row：alreadyFinished，且**不**改狀態
            // （那是 recoverInterruptedJobs 的責任）。
            let (orphanData, orphanResponse) = try await env.request(
                "DELETE", "v1/jobs/\(queued.id)")
            #expect(orphanResponse.statusCode == 200)
            let orphan = try JSONDecoder().decode(CancelResponse.self, from: orphanData)
            #expect(orphan.outcome == "alreadyFinished")
            #expect(!orphan.canceled)
            #expect(try await env.services.jobs.fetch(id: queued.id)?.state == .queued)
        }
    }

    // MARK: - 之前沒有 HTTP 覆蓋的端點

    @Test("POST /v1/segments/:id/speaker/suggestion：接受寫入、沒有提案回 409")
    func resolveSuggestionEndpoint() async throws {
        try await withServer { env in
            let (recordingId, transcriptId) = try await transcribe(env)
            let segments = try await env.services.transcripts.segments(
                transcriptId: transcriptId)
            let target = try #require(segments.first)
            let other = try await env.services.addSpeaker(
                recordingId: recordingId, label: "另一位")

            // 沒有待處理提案時「駁回」會把句子永久鎖成人工結果 → 必須擋掉。
            let (conflictData, conflictResponse) = try await env.request(
                "POST", "v1/segments/\(target.id)/speaker/suggestion",
                body: try JSONSerialization.data(withJSONObject: ["accept": false]))
            #expect(conflictResponse.statusCode == 409)
            #expect(
                try JSONDecoder().decode(ErrorDTO.self, from: conflictData)
                    .error.contains("提案"))
            #expect(
                try await env.services.transcripts.fetchSegment(id: target.id)?
                    .clusterAssignedBy == .auto)

            try await env.services.speakers.replaceSuggestions(
                transcriptId: transcriptId,
                suggestions: [
                    (segmentId: target.id, clusterId: other.id, confidence: 0.42)
                ])
            let (acceptData, acceptResponse) = try await env.request(
                "POST", "v1/segments/\(target.id)/speaker/suggestion",
                body: try JSONSerialization.data(withJSONObject: ["accept": true]))
            #expect(acceptResponse.statusCode == 200)
            let updated = try JSONDecoder().decode(SegmentDTO.self, from: acceptData)
            #expect(updated.clusterId == other.id)
            #expect(updated.speakerManual)
            #expect(updated.suggestedClusterId == nil)
            let stored = try #require(
                try await env.services.transcripts.fetchSegment(id: target.id))
            #expect(stored.clusterId == other.id)
            #expect(stored.clusterAssignedBy == .manual)
            #expect(stored.suggestedClusterId == nil)
        }
    }

    @Test("POST /v1/persons/:id/merge：合併搬移關聯；合併到自己回 400")
    func mergePersonEndpoint() async throws {
        try await withServer { env in
            let (recordingId, _) = try await transcribe(env)
            // 直接建立語者與人物：這條端點的行為與分群品質無關，
            // 讓 mock 引擎的分群結果決定測試能不能跑只會製造假紅燈。
            let sourceSpeaker = try await env.services.addSpeaker(
                recordingId: recordingId, label: "語者甲")
            let targetSpeaker = try await env.services.addSpeaker(
                recordingId: recordingId, label: "語者乙")
            let source = PersonRecord(name: "小明")
            let target = PersonRecord(name: "明哥")
            try await env.services.persons.insert(source)
            try await env.services.persons.insert(target)
            try await env.services.assignSpeakerIdentity(
                clusterId: sourceSpeaker.id, personId: source.id, newPersonName: nil)
            try await env.services.assignSpeakerIdentity(
                clusterId: targetSpeaker.id, personId: target.id, newPersonName: nil)

            // path 參數是**合併目標**，body 帶來源。
            let (selfData, selfResponse) = try await env.request(
                "POST", "v1/persons/\(source.id)/merge",
                body: try JSONSerialization.data(
                    withJSONObject: ["sourceId": source.id]))
            #expect(selfResponse.statusCode == 400)
            #expect(
                try JSONDecoder().decode(ErrorDTO.self, from: selfData)
                    .error.contains("自己"))
            #expect(try await env.services.persons.fetch(id: source.id) != nil)

            let (mergedData, mergeResponse) = try await env.request(
                "POST", "v1/persons/\(target.id)/merge",
                body: try JSONSerialization.data(
                    withJSONObject: ["sourceId": source.id]))
            #expect(mergeResponse.statusCode == 200)
            let personDecoder = JSONDecoder()
            personDecoder.dateDecodingStrategy = .iso8601
            #expect(
                try personDecoder.decode(PersonDTO.self, from: mergedData).id
                    == target.id)
            #expect(try await env.services.persons.fetch(id: source.id) == nil)
            let after = try await env.services.speakers.clusters(recordingId: recordingId)
            #expect(after.allSatisfy { $0.personId == target.id })
        }
    }
}
