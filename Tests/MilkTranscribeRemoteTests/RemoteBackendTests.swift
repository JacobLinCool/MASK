@preconcurrency import AVFoundation
import Foundation
import MilkTranscribeCore
import Testing

@testable import MilkTranscribeRemote

@Suite("Remote compute backend", .serialized)
struct RemoteBackendTests {
    private let modelId = "example/model@abc123"

    @Test("configuration derives stable endpoint URLs")
    func endpointURLs() {
        let configuration = RemoteBackendConfiguration(
            baseURL: URL(string: "https://compute.example.test/root/")!,
            expectedModelId: modelId)

        #expect(
            configuration.healthURL.absoluteString
                == "https://compute.example.test/root/v1/compute/transcription/health")
        #expect(
            configuration.chunkURL.absoluteString
                == "https://compute.example.test/root/v1/compute/transcription/chunks")
    }

    @Test("configuration rejects moving or legacy model identities")
    func configurationValidation() {
        for invalidModelId in [
            "example/model@main",
            "example/model@latest",
            "legacy",
            "example/model",
        ] {
            let configuration = RemoteBackendConfiguration(
                baseURL: URL(string: "https://compute.example.test/")!,
                expectedModelId: invalidModelId)
            #expect(throws: RemoteBackendError.invalidConfiguration) {
                try configuration.validated()
            }
        }
    }

    @Test("configuration validates health and chunk timeouts independently")
    func timeoutConfigurationValidation() {
        var configuration = self.configuration()
        configuration.healthTimeoutSeconds = 0
        #expect(throws: RemoteBackendError.invalidConfiguration) {
            try configuration.validated()
        }

        configuration.healthTimeoutSeconds = 10
        configuration.chunkRequestTimeoutSeconds = .infinity
        #expect(throws: RemoteBackendError.invalidConfiguration) {
            try configuration.validated()
        }
    }

    @Test("health probe and chunk upload use independent request timeouts")
    func independentRequestTimeouts() async throws {
        let configuration = RemoteBackendConfiguration(
            baseURL: URL(string: "https://compute.example.test/")!,
            expectedModelId: modelId,
            healthTimeoutSeconds: 7,
            chunkRequestTimeoutSeconds: 1_234,
            chunkIdleTimeoutSeconds: 321)

        // chunk 上傳有兩個獨立的上限：URLRequest 帶的是「閒置」上限，
        // 「整趟 wall-clock」上限在 session 的 timeoutIntervalForResource。
        // 兩者混用就是「斷網後永遠卡住」那個 bug 的成因，所以分開釘住。
        let tuned = URLSessionChunkTransport.tunedSessionConfiguration(
            .ephemeral,
            backend: configuration)
        #expect(tuned.timeoutIntervalForRequest == 321)
        #expect(tuned.timeoutIntervalForResource == 1_234)
        #expect(tuned.waitsForConnectivity)

        RemoteURLProtocolStub.scenario.configure(
            .success([
                try JSONEncoder().encode(
                    RemoteTranscriptionHealth(
                        isAvailable: true,
                        modelId: modelId))
            ]))
        let healthSession = URLSession(configuration: stubSessionConfiguration())
        defer { healthSession.invalidateAndCancel() }
        let health = try await URLSessionRemoteHealthClient(
            configuration: configuration,
            session: healthSession
        ).transcriptionHealth()
        #expect(health.isAvailable)
        #expect(
            RemoteURLProtocolStub.scenario.capturedRequest?.timeoutInterval
                == 7)

        RemoteURLProtocolStub.scenario.configure(
            .success([
                try ndjson(
                    .finished(
                        TranscriptionResult(
                            segments: [],
                            fullText: "done",
                            modelId: modelId)))
            ]))
        let transport = URLSessionChunkTransport(
            configuration: configuration,
            encoder: FixtureFLACEncoder(payload: Data("fLaC".utf8)),
            sessionConfiguration: stubSessionConfiguration())
        _ = try await collect(
            transport.send(
                AudioRef(recordingId: "recording"),
                chunk: .init(index: 0, startSeconds: 0, endSeconds: 1),
                options: TranscriptionOptions(),
                uploadProgress: { _ in }))
        #expect(
            RemoteURLProtocolStub.scenario.capturedRequest?.timeoutInterval
                == 321)
    }

    @Test("prepare accepts only an available backend in the expected model space")
    func prepareValidatesHealthAndModel() async throws {
        let healthy = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: modelId),
            healthClient: FixedHealthClient(
                health: .init(isAvailable: true, modelId: modelId)))
        try await healthy.prepare()
        let state = await healthy.state()
        #expect(state.isAvailable)
        #expect(state.modelId == modelId)
        #expect(state.location == .remote)
        #expect(!state.needsDownload)
        await healthy.release()

        let mismatch = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: modelId),
            healthClient: FixedHealthClient(
                health: .init(isAvailable: true, modelId: "example/model@other")))
        do {
            try await mismatch.prepare()
            Issue.record("prepare should reject a different immutable model revision")
        } catch let error as RemoteBackendError {
            #expect(
                error == .modelMismatch(
                    expected: modelId,
                    actual: "example/model@other"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }

        let unavailable = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: modelId),
            healthClient: FixedHealthClient(
                health: .init(
                    isAvailable: false,
                    modelId: modelId,
                    unavailableReason: "warming")))
        do {
            try await unavailable.prepare()
            Issue.record("prepare should reject an unavailable backend")
        } catch let error as RemoteBackendError {
            #expect(error == .unavailable("warming"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }

    @Test("direct backend run freezes the health result validated by prepare")
    func directBackendRunDoesNotRepeatHealthCheck() async throws {
        let health = FlakyHealthClient(
            first: RemoteTranscriptionHealth(
                isAvailable: true,
                modelId: modelId))
        let concrete = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: modelId),
            healthClient: health)
        let backend: any TranscriptionBackend = concrete

        let state = try await backend.beginTranscriptionRun()
        #expect(state.isAvailable)
        #expect(state.location == .remote)
        #expect(state.modelId == modelId)
        #expect(await health.callCount == 1)
        await backend.endTranscriptionRun()
        await backend.release()
    }

    @Test("state reports health failures without inventing availability")
    func stateReportsHealthFailure() async {
        let backend = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: modelId),
            healthClient: FixedHealthClient(error: .invalidHTTPResponse))

        let state = await backend.state()
        #expect(!state.isAvailable)
        #expect(state.modelId == modelId)
        #expect(state.unavailableReason?.isEmpty == false)
    }

    @Test("chunk stream combines upload and inference progress and preserves events")
    func chunkStreamMapsProgress() async throws {
        let backend = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: modelId),
            healthClient: FixedHealthClient(
                health: .init(isAvailable: true, modelId: modelId)))
        try await backend.prepare()

        let events = try await collect(
            backend.transcribeChunk(
                audio: AudioRef(recordingId: "recording"),
                chunk: .init(index: 0, startSeconds: 0, endSeconds: 10),
                options: TranscriptionOptions(prompt: "hotword")))

        #expect(events.count == 5)
        guard case .progress(let uploadStart, _) = events[0],
            case .progress(let uploadEnd, _) = events[1],
            case .progress(let inference, _) = events[2],
            case .partial(let partial) = events[3],
            case .finished(let result) = events[4]
        else {
            Issue.record("unexpected remote event sequence")
            return
        }
        #expect(uploadStart == 0)
        #expect(uploadEnd == 0.1)
        #expect(abs(inference - 0.55) < 0.000_001)
        #expect(partial.map(\.text) == ["partial"])
        #expect(result.modelId == modelId)
    }

    @Test("finished event cannot cross model provenance boundaries")
    func resultModelMismatchFailsStream() async throws {
        let backend = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: "example/model@wrong"),
            healthClient: FixedHealthClient(
                health: .init(isAvailable: true, modelId: modelId)))
        try await backend.prepare()
        do {
            _ = try await collect(
                backend.transcribeChunk(
                    audio: AudioRef(recordingId: "recording"),
                    chunk: .init(index: 0, startSeconds: 0, endSeconds: 10),
                    options: TranscriptionOptions()))
            Issue.record("a result from another embedding/model space must be rejected")
        } catch let error as RemoteBackendError {
            #expect(
                error == .modelMismatch(
                    expected: modelId,
                    actual: "example/model@wrong"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }

    @Test("chunk upload cannot start before prepare or after release")
    func chunkRequiresPrepare() async throws {
        let backend = RemoteTranscriptionBackend(
            configuration: configuration(),
            transport: ScriptedTransport(modelId: modelId),
            healthClient: FixedHealthClient(
                health: .init(isAvailable: true, modelId: modelId)))
        let audio = AudioRef(recordingId: "recording")
        let chunk = ChunkPlan.Chunk(
            index: 0,
            startSeconds: 0,
            endSeconds: 10)

        await expectNotPrepared(
            backend.transcribeChunk(
                audio: audio,
                chunk: chunk,
                options: TranscriptionOptions()))
        try await backend.prepare()
        _ = try await collect(
            backend.transcribeChunk(
                audio: audio,
                chunk: chunk,
                options: TranscriptionOptions()))
        await backend.release()
        await expectNotPrepared(
            backend.transcribeChunk(
                audio: audio,
                chunk: chunk,
                options: TranscriptionOptions()))
    }

    @Test("NDJSON decoder accepts fragmented lines and a terminal line without newline")
    func fragmentedEventStream() throws {
        let progress = EngineEvent.progress(fraction: 0.4, detail: "running")
        let finished = EngineEvent.finished(
            TranscriptionResult(
                segments: [],
                fullText: "done",
                modelId: modelId))
        var wire = try JSONEncoder().encode(progress)
        wire.append(0x0A)
        wire.append(try JSONEncoder().encode(finished))

        var decoder = RemoteEventStreamDecoder()
        var events: [EngineEvent] = []
        for byteRange in stride(from: 0, to: wire.count, by: 7) {
            let upperBound = min(byteRange + 7, wire.count)
            events += try decoder.append(wire.subdata(in: byteRange..<upperBound))
        }
        events += try decoder.finish()

        #expect(events.count == 2)
        guard case .progress(let fraction, let detail) = events[0],
            case .finished(let result) = events[1]
        else {
            Issue.record("fragmented wire stream changed event order")
            return
        }
        #expect(fraction == 0.4)
        #expect(detail == "running")
        #expect(result.modelId == modelId)
    }

    @Test("NDJSON decoder requires one terminal event and rejects post-terminal data")
    func eventStreamTerminalRules() throws {
        var missing = RemoteEventStreamDecoder()
        _ = try missing.append(
            try ndjson(.progress(fraction: 0.2, detail: nil)))
        #expect(throws: RemoteBackendError.missingFinishedEvent) {
            _ = try missing.finish()
        }

        var postTerminal = RemoteEventStreamDecoder()
        _ = try postTerminal.append(
            try ndjson(
                .finished(
                    TranscriptionResult(
                        segments: [],
                        fullText: "",
                        modelId: modelId))))
        do {
            _ = try postTerminal.append(
                try ndjson(.progress(fraction: 1, detail: nil)))
            Issue.record("events after finished must be rejected")
        } catch let error as RemoteBackendError {
            guard case .malformedEvent = error else {
                Issue.record("unexpected terminal protocol error: \(error)")
                return
            }
        }
    }

    @Test("FLAC encoder writes exactly the requested lossless range")
    func flacRangeRoundTrip() throws {
        let fixture = try AudioFixture()
        defer { fixture.remove() }
        let encoder = FLACChunkEncoder(audioStore: fixture.store)
        let chunk = ChunkPlan.Chunk(
            index: 3,
            startSeconds: 0.25,
            endSeconds: 0.75)

        let encoded = try encoder.encode(
            AudioRef(
                recordingId: fixture.recordingId,
                startSeconds: 0.2,
                endSeconds: 0.8),
            chunk: chunk,
            outputDirectory: fixture.outputDirectory)

        #expect(encoded.frameCount == 8_000)
        #expect(encoded.byteCount > 0)
        let decoded = try AVAudioFile(forReading: encoded.fileURL)
        #expect(decoded.length == 8_000)
        #expect(decoded.processingFormat.sampleRate == 16_000)
        #expect(decoded.processingFormat.channelCount == 1)

        let source = try AVAudioFile(
            forReading: fixture.store.audioURL(for: fixture.recordingId))
        source.framePosition = 4_000
        let sourceSamples = try readSamples(source, count: 256)
        let decodedSamples = try readSamples(decoded, count: 256)
        #expect(sourceSamples.count == decodedSamples.count)
        for index in sourceSamples.indices {
            #expect(abs(sourceSamples[index] - decodedSamples[index]) < 0.000_1)
        }
    }

    @Test("FLAC encoder rejects out-of-scope and truncated ranges")
    func flacRejectsInvalidRanges() throws {
        let fixture = try AudioFixture()
        defer { fixture.remove() }
        let encoder = FLACChunkEncoder(audioStore: fixture.store)
        let audio = AudioRef(
            recordingId: fixture.recordingId,
            startSeconds: 0.2,
            endSeconds: 0.8)

        #expect(throws: RemoteBackendError.invalidAudioRange) {
            _ = try encoder.encode(
                audio,
                chunk: .init(index: 0, startSeconds: 0.1, endSeconds: 0.5),
                outputDirectory: fixture.outputDirectory)
        }
        #expect(throws: RemoteBackendError.invalidAudioRange) {
            _ = try encoder.encode(
                AudioRef(recordingId: fixture.recordingId),
                chunk: .init(index: 0, startSeconds: 0.5, endSeconds: 1.1),
                outputDirectory: fixture.outputDirectory)
        }
    }

    @Test("transport enforces the upload bound after FLAC and multipart encoding")
    func uploadBound() async throws {
        let fixture = try AudioFixture()
        defer { fixture.remove() }
        let transport = URLSessionChunkTransport(
            configuration: RemoteBackendConfiguration(
                baseURL: URL(string: "https://compute.example.test/")!,
                expectedModelId: modelId,
                maximumUploadBytes: 1),
            audioStore: fixture.store)

        do {
            _ = try await collect(
                transport.send(
                    AudioRef(recordingId: fixture.recordingId),
                    chunk: .init(
                        index: 0,
                        startSeconds: 0,
                        endSeconds: 1),
                    options: TranscriptionOptions(),
                    uploadProgress: { _ in }))
            Issue.record("multipart body over the configured limit must not upload")
        } catch let error as RemoteBackendError {
            guard case .uploadTooLarge(let actual, let maximum) = error else {
                Issue.record("unexpected upload error: \(error)")
                return
            }
            #expect(actual > 1)
            #expect(maximum == 1)
        }
    }

    @Test("URL transport uploads multipart FLAC and decodes fragmented NDJSON")
    func urlTransportRoundTrip() async throws {
        var wire = try ndjson(.progress(fraction: 0.4, detail: "remote"))
        wire.append(
            try ndjson(
                .partial(
                    segments: [
                        MossSegment(
                            start: 0,
                            end: 1,
                            speakerLabel: "S01",
                            text: "片段")
                    ])))
        wire.append(
            try JSONEncoder().encode(
                EngineEvent.finished(
                    TranscriptionResult(
                        segments: [
                            MossSegment(
                                start: 0,
                                end: 1,
                                speakerLabel: "S01",
                                text: "完成")
                        ],
                        fullText: "完成",
                        modelId: modelId))))
        RemoteURLProtocolStub.scenario.configure(
            .success(
                stride(from: 0, to: wire.count, by: 11).map {
                    wire.subdata(in: $0..<min($0 + 11, wire.count))
                }))

        let flacPayload = Data("fLaC-milk-transcribe-fixture".utf8)
        let transport = URLSessionChunkTransport(
            configuration: RemoteBackendConfiguration(
                baseURL: URL(string: "https://compute.example.test/")!,
                bearerToken: "secret",
                expectedModelId: modelId),
            encoder: FixtureFLACEncoder(payload: flacPayload),
            sessionConfiguration: stubSessionConfiguration())
        let events = try await collect(
            transport.send(
                AudioRef(recordingId: "recording"),
                chunk: .init(
                    index: 4,
                    startSeconds: 10,
                    endSeconds: 20),
                options: TranscriptionOptions(prompt: "臺積電"),
                uploadProgress: { _ in }))

        #expect(events.count == 3)
        guard case .progress(let fraction, let detail) = events[0],
            case .partial(let partial) = events[1],
            case .finished(let result) = events[2]
        else {
            Issue.record("URL transport changed the remote event sequence")
            return
        }
        #expect(fraction == 0.4)
        #expect(detail == "remote")
        #expect(partial.map(\.text) == ["片段"])
        #expect(result.fullText == "完成")
        #expect(result.modelId == modelId)

        let captured = try #require(
            RemoteURLProtocolStub.scenario.capturedRequest)
        #expect(captured.method == "POST")
        #expect(captured.url.path == "/v1/compute/transcription/chunks")
        #expect(captured.authorization == "Bearer secret")
        #expect(captured.accept == "application/x-ndjson")
        #expect(captured.contentType.hasPrefix("multipart/form-data; boundary=MILK Transcribe-"))
        #expect(captured.body.range(of: flacPayload) != nil)
        let body = String(decoding: captured.body, as: UTF8.self)
        #expect(body.contains("name=\"metadata\""))
        #expect(body.contains("name=\"audio\"; filename=\"chunk.flac\""))
        #expect(body.contains("\"recordingId\":\"recording\""))
        #expect(body.contains("\"index\":4"))
        #expect(body.contains("\"prompt\":\"臺積電\""))
        #expect(body.contains("\"expectedModelId\":\"\(modelId)\""))
    }

    @Test("URL transport surfaces HTTP errors and cancels the upload task")
    func urlTransportErrorAndCancellation() async throws {
        RemoteURLProtocolStub.scenario.configure(
            .httpError(status: 503, body: Data("warming".utf8)))
        let transport = URLSessionChunkTransport(
            configuration: configuration(),
            encoder: FixtureFLACEncoder(payload: Data("fLaC".utf8)),
            sessionConfiguration: stubSessionConfiguration())
        do {
            _ = try await collect(
                transport.send(
                    AudioRef(recordingId: "recording"),
                    chunk: .init(index: 0, startSeconds: 0, endSeconds: 1),
                    options: TranscriptionOptions(),
                    uploadProgress: { _ in }))
            Issue.record("HTTP 503 must fail the chunk stream")
        } catch let error as RemoteTransientFailure {
            // 503 會自癒：transport 是唯一看得到 HTTP 狀態的一層，
            // 所以由它標成可重試，backend 的重試判斷才不必解析 HTTP。
            #expect(error.underlying == .httpStatus(503, "warming"))
            #expect(error.retryAfterSeconds == nil)
        } catch {
            Issue.record("unexpected HTTP transport error: \(error)")
        }

        // 400 不會自癒，重試只是把錯誤延後、讓本機降級更晚接手：原樣往上丟。
        RemoteURLProtocolStub.scenario.configure(
            .httpError(status: 400, body: Data("bad request".utf8)))
        do {
            _ = try await collect(
                transport.send(
                    AudioRef(recordingId: "recording"),
                    chunk: .init(index: 0, startSeconds: 0, endSeconds: 1),
                    options: TranscriptionOptions(),
                    uploadProgress: { _ in }))
            Issue.record("HTTP 400 must fail the chunk stream")
        } catch let error as RemoteBackendError {
            #expect(error == .httpStatus(400, "bad request"))
        } catch {
            Issue.record("unexpected HTTP transport error: \(error)")
        }

        RemoteURLProtocolStub.scenario.configure(.hold)
        let consumer = Task {
            do {
                _ = try await collect(
                    transport.send(
                        AudioRef(recordingId: "recording"),
                        chunk: .init(index: 0, startSeconds: 0, endSeconds: 1),
                        options: TranscriptionOptions(),
                        uploadProgress: { _ in }))
                return
            } catch is CancellationError {
                return
            } catch {
                Issue.record("canceled upload returned \(error)")
            }
        }
        for _ in 0..<200 where !RemoteURLProtocolStub.scenario.didStart {
            try await Task.sleep(for: .milliseconds(2))
        }
        #expect(RemoteURLProtocolStub.scenario.didStart)
        consumer.cancel()
        await consumer.value
        await transport.awaitQuiescence()
        #expect(RemoteURLProtocolStub.scenario.didStop)
    }

    private func configuration() -> RemoteBackendConfiguration {
        RemoteBackendConfiguration(
            baseURL: URL(string: "https://compute.example.test/")!,
            expectedModelId: modelId)
    }
}

private struct FixedHealthClient: RemoteHealthChecking {
    var health: RemoteTranscriptionHealth?
    var error: RemoteBackendError?

    init(health: RemoteTranscriptionHealth) {
        self.health = health
        self.error = nil
    }

    init(error: RemoteBackendError) {
        self.health = nil
        self.error = error
    }

    func transcriptionHealth() async throws -> RemoteTranscriptionHealth {
        if let error { throw error }
        return health!
    }
}

private actor FlakyHealthClient: RemoteHealthChecking {
    let first: RemoteTranscriptionHealth
    private(set) var callCount = 0

    init(first: RemoteTranscriptionHealth) {
        self.first = first
    }

    func transcriptionHealth() async throws -> RemoteTranscriptionHealth {
        callCount += 1
        guard callCount == 1 else {
            throw RemoteBackendError.invalidHTTPResponse
        }
        return first
    }
}

private struct ScriptedTransport: ChunkTransport {
    let modelId: String

    func send(
        _ audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions,
        uploadProgress: @escaping @Sendable (Double) -> Void
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            uploadProgress(-1)
            uploadProgress(2)
            continuation.yield(.progress(fraction: 0.5, detail: "inference"))
            continuation.yield(
                .partial(
                    segments: [
                        MossSegment(
                            start: 0,
                            end: 1,
                            speakerLabel: "S01",
                            text: "partial")
                    ]))
            continuation.yield(
                .finished(
                    TranscriptionResult(
                        segments: [],
                        fullText: "done",
                        modelId: modelId)))
            continuation.finish()
        }
    }

    func awaitQuiescence() async {}
}

private struct FixtureFLACEncoder: FLACChunkEncoding {
    var payload: Data

    func encode(
        _ audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        outputDirectory: URL
    ) throws -> EncodedFLACChunk {
        try FileManager.default.createDirectory(
            at: outputDirectory,
            withIntermediateDirectories: true)
        let url = outputDirectory.appendingPathComponent("fixture.flac")
        try payload.write(to: url)
        return EncodedFLACChunk(
            fileURL: url,
            frameCount: 16_000,
            byteCount: Int64(payload.count))
    }
}

private func stubSessionConfiguration() -> URLSessionConfiguration {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [RemoteURLProtocolStub.self]
    return configuration
}

private final class RemoteURLProtocolStub: URLProtocol, @unchecked Sendable {
    static let scenario = RemoteURLProtocolScenario()

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "compute.example.test"
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        Self.scenario.startLoading(self, request: request)
    }

    override func stopLoading() {
        Self.scenario.stopLoading()
    }
}

private final class RemoteURLProtocolScenario: @unchecked Sendable {
    enum Mode: Sendable {
        case success([Data])
        case httpError(status: Int, body: Data)
        case hold
    }

    struct CapturedRequest: Sendable {
        var method: String
        var url: URL
        var timeoutInterval: TimeInterval
        var authorization: String?
        var accept: String?
        var contentType: String
        var body: Data
    }

    private let lock = NSLock()
    private var mode: Mode = .hold
    private var captured: CapturedRequest?
    private var started = false
    private var stopped = false

    var capturedRequest: CapturedRequest? {
        lock.lock()
        defer { lock.unlock() }
        return captured
    }

    var didStart: Bool {
        lock.lock()
        defer { lock.unlock() }
        return started
    }

    var didStop: Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }

    func configure(_ mode: Mode) {
        lock.lock()
        self.mode = mode
        captured = nil
        started = false
        stopped = false
        lock.unlock()
    }

    func startLoading(
        _ protocolInstance: RemoteURLProtocolStub,
        request: URLRequest
    ) {
        let body = Self.readBody(from: request)
        let selectedMode: Mode
        lock.lock()
        captured = CapturedRequest(
            method: request.httpMethod ?? "",
            url: request.url!,
            timeoutInterval: request.timeoutInterval,
            authorization: request.value(forHTTPHeaderField: "Authorization"),
            accept: request.value(forHTTPHeaderField: "Accept"),
            contentType: request.value(forHTTPHeaderField: "Content-Type") ?? "",
            body: body)
        started = true
        selectedMode = mode
        lock.unlock()

        switch selectedMode {
        case .success(let fragments):
            send(
                status: 200,
                fragments: fragments,
                through: protocolInstance)
        case .httpError(let status, let body):
            send(
                status: status,
                fragments: [body],
                through: protocolInstance)
        case .hold:
            break
        }
    }

    func stopLoading() {
        lock.lock()
        stopped = true
        lock.unlock()
    }

    private func send(
        status: Int,
        fragments: [Data],
        through protocolInstance: RemoteURLProtocolStub
    ) {
        let response = HTTPURLResponse(
            url: protocolInstance.request.url!,
            statusCode: status,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "application/x-ndjson"])!
        protocolInstance.client?.urlProtocol(
            protocolInstance,
            didReceive: response,
            cacheStoragePolicy: .notAllowed)
        for fragment in fragments {
            protocolInstance.client?.urlProtocol(
                protocolInstance,
                didLoad: fragment)
        }
        protocolInstance.client?.urlProtocolDidFinishLoading(protocolInstance)
    }

    private static func readBody(from request: URLRequest) -> Data {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return Data() }
        stream.open()
        defer { stream.close() }
        var body = Data()
        var buffer = [UInt8](repeating: 0, count: 16_384)
        while true {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            body.append(buffer, count: count)
        }
        return body
    }
}

private func ndjson(_ event: EngineEvent) throws -> Data {
    var data = try JSONEncoder().encode(event)
    data.append(0x0A)
    return data
}

private func collect(
    _ stream: AsyncThrowingStream<EngineEvent, Error>
) async throws -> [EngineEvent] {
    var events: [EngineEvent] = []
    for try await event in stream {
        events.append(event)
    }
    return events
}

private func expectNotPrepared(
    _ stream: AsyncThrowingStream<EngineEvent, Error>
) async {
    do {
        _ = try await collect(stream)
        Issue.record("chunk stream should require prepare")
    } catch let error as RemoteBackendError {
        #expect(error == .notPrepared)
    } catch {
        Issue.record("unexpected error: \(error)")
    }
}

private struct AudioFixture {
    let root: URL
    let store: ManagedAudioStore
    let recordingId = "flac-fixture"

    var outputDirectory: URL {
        root.appendingPathComponent("encoded", isDirectory: true)
    }

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-remote-test-\(UUID().uuidString)")
        store = ManagedAudioStore(dataDirectory: root)
        try store.createDirectories()

        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false)!
        let file = try AVAudioFile(
            forWriting: store.audioURL(for: recordingId),
            settings: format.settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false)
        let frames: AVAudioFrameCount = 16_000
        let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: frames)!
        buffer.frameLength = frames
        for index in 0..<Int(frames) {
            buffer.floatChannelData![0][index] =
                Float(index % 997) / 997 * 1.6 - 0.8
        }
        try file.write(from: buffer)
    }

    func remove() {
        try? FileManager.default.removeItem(at: root)
    }
}

private func readSamples(
    _ file: AVAudioFile,
    count: AVAudioFrameCount
) throws -> [Float] {
    let buffer = AVAudioPCMBuffer(
        pcmFormat: file.processingFormat,
        frameCapacity: count)!
    try file.read(into: buffer, frameCount: count)
    return Array(
        UnsafeBufferPointer(
            start: buffer.floatChannelData![0],
            count: Int(buffer.frameLength)))
}
