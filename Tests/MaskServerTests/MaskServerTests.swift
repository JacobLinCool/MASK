import AVFoundation
import Foundation
import Testing

@testable import MaskCore
@testable import MaskData
@testable import MaskServer

/// 假引擎（不碰 GPU）。
private struct ServerMockEngine: TranscriptionEngine {
    func transcribe(
        audioURL: URL, durationSeconds: Double, options: TranscriptionOptions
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
                    TranscriptionResult(segments: segments, fullText: "第一句話 第二句,含ASCII逗號")))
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
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16000)!
    buffer.frameLength = 16000
    for i in 0..<16000 {
        buffer.floatChannelData![0][i] = sin(Double(i) * 0.1) > 0 ? 0.3 : -0.3
    }
    try file.write(from: buffer)
}

/// live routes 測試用 stub（不碰麥克風）。
private struct NoopLive: LiveSessionControlling {
    func start(collectionId: String?, source: LiveAudioSource) async throws -> String { "noop" }
    func subscribe() async -> AsyncStream<LiveEvent>? { nil }
    func stop() async throws -> String { throw MaskError.liveSession("noop") }
    func cancel() async {}
    var isActive: Bool { false }
}

/// 測試環境：in-memory DB＋mock 引擎＋port 0 server。
private struct TestEnvironment {
    let server: MaskHTTPServer
    let services: MaskServices
    let baseURL: URL
    let temp: URL
    let token: String?

    static func start(
        token: String? = nil, withLive: Bool = false
    ) async throws -> TestEnvironment {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mask-server-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        let services = MaskServices(
            database: try AppDatabase.inMemory(),
            engine: ServerMockEngine(),
            dataDirectory: temp)
        let server = MaskHTTPServer(
            services: services,
            configuration: ServerConfiguration(port: 0, token: token),
            live: withLive ? NoopLive() : nil)
        try await server.start()
        let port = await server.boundPort
        let bound = try #require(port)
        return TestEnvironment(
            server: server, services: services,
            baseURL: URL(string: "http://127.0.0.1:\(bound)")!,
            temp: temp, token: token)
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
        let (data, response) = try await URLSession.shared.data(for: request)
        return (data, response as! HTTPURLResponse)
    }

    func cleanup() async {
        await server.stop()
        try? FileManager.default.removeItem(at: temp)
    }
}

@Suite("MaskHTTPServer", .serialized)
struct MaskHTTPServerTests {

    @Test("health 免驗證且回傳版本")
    func health() async throws {
        let env = try await TestEnvironment.start(token: "secret")
        defer { Task { await env.cleanup() } }

        let (data, response) = try await env.request("GET", "v1/health", authorized: false)
        #expect(response.statusCode == 200)
        let health = try JSONDecoder().decode(HealthDTO.self, from: data)
        #expect(health.name == "MASK")
        #expect(health.recordings == 0)
    }

    @Test("token 驗證：缺 token 401、正確 token 放行")
    func auth() async throws {
        let env = try await TestEnvironment.start(token: "secret")
        defer { Task { await env.cleanup() } }

        let (_, unauthorized) = try await env.request("GET", "v1/jobs", authorized: false)
        #expect(unauthorized.statusCode == 401)

        let (_, authorized) = try await env.request("GET", "v1/jobs")
        #expect(authorized.statusCode == 200)
    }

    @Test("端到端：POST 轉錄 → 輪詢 done → segments → 匯出")
    func fullFlow() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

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

        // 刪除：204、DB 消失、磁碟音訊副本一併移除
        let recording = try await env.services.recordings.fetch(id: enqueued.recordingId)
        let storedPath = try #require(recording?.storedAudioPath)
        #expect(FileManager.default.fileExists(atPath: storedPath))
        let (_, deleteResponse) = try await env.request(
            "DELETE", "v1/recordings/\(enqueued.recordingId)")
        #expect(deleteResponse.statusCode == 204)
        let (_, goneResponse) = try await env.request(
            "GET", "v1/recordings/\(enqueued.recordingId)")
        #expect(goneResponse.statusCode == 404)
        #expect(!FileManager.default.fileExists(atPath: storedPath))
    }

    @Test("SSE：事件流到 done 後結束")
    func sseStream() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

        let wav = env.temp.appendingPathComponent("input.wav")
        try makeServerTestWav(at: wav)

        let requestBody = try JSONEncoder().encode(["path": wav.path])
        let (enqueueData, _) = try await env.request(
            "POST", "v1/transcriptions", body: requestBody)
        let enqueued = try JSONDecoder().decode(EnqueuedDTO.self, from: enqueueData)

        let url = env.baseURL.appendingPathComponent("v1/jobs/\(enqueued.jobId)/events")
        let (bytes, response) = try await URLSession.shared.bytes(from: url)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        #expect(
            (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Type")
                == "text/event-stream")

        var eventTypes: [String] = []
        for try await line in bytes.lines {
            if line.hasPrefix("event: ") {
                eventTypes.append(String(line.dropFirst(7)))
            }
            if eventTypes.contains("done") || eventTypes.contains("failed") { break }
        }
        #expect(eventTypes.contains("done"))
        #expect(eventTypes.contains("segment"))
    }

    @Test("404 與錯誤 JSON")
    func notFound() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

        let (data, response) = try await env.request("GET", "v1/jobs/no-such-id")
        #expect(response.statusCode == 404)
        let error = try JSONDecoder().decode(ErrorDTO.self, from: data)
        #expect(error.error.contains("找不到"))

        // 不存在的檔案路徑 → 400
        let body = try JSONEncoder().encode(["path": "/tmp/no-such-file-\(UUID()).wav"])
        let (_, badResponse) = try await env.request("POST", "v1/transcriptions", body: body)
        #expect(badResponse.statusCode == 400)
    }

    @Test("OpenAPI 完備性：所有註冊路由都在 spec 內")
    func openAPICompleteness() async throws {
        let env = try await TestEnvironment.start(withLive: true)
        defer { Task { await env.cleanup() } }

        let (data, _) = try await env.request("GET", "v1/openapi.json", authorized: false)
        let spec = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let paths = try #require(spec?["paths"] as? [String: [String: Any]])

        var specRoutes = Set<String>()
        for (path, methods) in paths {
            for method in methods.keys {
                specRoutes.insert("\(method.uppercased()) \(path)")
            }
        }

        let registered = await env.server.registeredRoutes
        #expect(registered.count > 30)
        for route in registered {
            // ":param" → "{param}"；meta 端點不入 spec
            let normalized = route.split(separator: " ", maxSplits: 1)
                .map(String.init)
            guard normalized.count == 2 else { continue }
            let path = normalized[1]
                .split(separator: "/")
                .map { $0.hasPrefix(":") ? "{\($0.dropFirst())}" : String($0) }
                .joined(separator: "/")
            let key = "\(normalized[0]) /\(path)"
            if key == "GET /docs" || key == "GET /v1/openapi.json" { continue }
            #expect(specRoutes.contains(key), "spec 缺路由：\(key)")
        }
    }

    @Test("統計端點")
    func statsEndpoints() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

        let (personsData, personsResponse) = try await env.request("GET", "v1/stats/persons")
        #expect(personsResponse.statusCode == 200)
        #expect(try JSONDecoder().decode([PersonStats].self, from: personsData).isEmpty)

        let (collectionsData, collectionsResponse) = try await env.request(
            "GET", "v1/stats/collections")
        #expect(collectionsResponse.statusCode == 200)
        #expect(
            try JSONDecoder().decode([CollectionStats].self, from: collectionsData).isEmpty)
    }

    @Test("openapi.json 與 /docs 可存取")
    func docs() async throws {
        let env = try await TestEnvironment.start(token: "secret")
        defer { Task { await env.cleanup() } }

        let (openapiData, openapiResponse) = try await env.request(
            "GET", "v1/openapi.json", authorized: false)
        #expect(openapiResponse.statusCode == 200)
        let spec = try JSONSerialization.jsonObject(with: openapiData) as? [String: Any]
        #expect((spec?["openapi"] as? String)?.hasPrefix("3.") == true)

        let (docsData, docsResponse) = try await env.request("GET", "docs", authorized: false)
        #expect(docsResponse.statusCode == 200)
        #expect(String(decoding: docsData, as: UTF8.self).contains("MASK API"))
    }

    @Test("Codex 摘要 callback：短效 token、進度與完成結果")
    func codexSummaryCallbacks() async throws {
        let env = try await TestEnvironment.start(token: "global-secret")
        defer { Task { await env.cleanup() } }

        let recording = RecordingRecord(title: "Codex 測試會議", sourceType: .file)
        try await env.services.recordings.insert(recording)
        let transcript = TranscriptRecord(recordingId: recording.id, engine: "test")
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

@Suite("Vocabulary + self API", .serialized)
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
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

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

    @Test("agent 迴圈：讀 context → 整組寫回詞彙表 → 別稱可讀可寫")
    func agentContextLoop() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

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

    @Test("context 的 transcripts=none 只回中繼資料")
    func contextWithoutTranscripts() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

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

    @Test("人工編修 API：改語者／改名／新增語者／改時間")
    func manualEditAPI() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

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

    @Test("self 人物 onboarding：未設定 404、PUT 建立、GET 取回")
    func selfPerson() async throws {
        let env = try await TestEnvironment.start()
        defer { Task { await env.cleanup() } }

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
