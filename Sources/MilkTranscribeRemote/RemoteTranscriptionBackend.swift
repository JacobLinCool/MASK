import Foundation
import MilkTranscribeCore

public struct RemoteTranscriptionHealth: Codable, Sendable, Equatable {
    public var isAvailable: Bool
    public var modelId: String
    public var unavailableReason: String?

    public init(isAvailable: Bool, modelId: String, unavailableReason: String? = nil) {
        self.isAvailable = isAvailable
        self.modelId = modelId
        self.unavailableReason = unavailableReason
    }
}

public protocol RemoteHealthChecking: Sendable {
    func transcriptionHealth() async throws -> RemoteTranscriptionHealth
}

public struct URLSessionRemoteHealthClient: RemoteHealthChecking, @unchecked Sendable {
    private let configuration: RemoteBackendConfiguration
    private let session: URLSession

    /// - Parameter session: `nil` 會自建 ephemeral session。
    ///   設定頁的探測必須快失敗，所以 `waitsForConnectivity` 一定是 `false`，
    ///   而且不與 app 其他請求共用 `URLSession.shared` 的連線池。
    public init(
        configuration: RemoteBackendConfiguration,
        session: URLSession? = nil
    ) {
        self.configuration = configuration
        if let session {
            self.session = session
        } else {
            let sessionConfiguration = URLSessionConfiguration.ephemeral
            sessionConfiguration.waitsForConnectivity = false
            sessionConfiguration.timeoutIntervalForRequest =
                configuration.healthTimeoutSeconds
            sessionConfiguration.timeoutIntervalForResource =
                configuration.healthTimeoutSeconds
            self.session = URLSession(configuration: sessionConfiguration)
        }
    }

    public func transcriptionHealth() async throws -> RemoteTranscriptionHealth {
        var request = URLRequest(
            url: configuration.healthURL,
            timeoutInterval: configuration.healthTimeoutSeconds)
        request.httpMethod = "GET"
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let token = configuration.bearerToken {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await session.data(for: request)
        guard let response = response as? HTTPURLResponse else {
            throw RemoteBackendError.invalidHTTPResponse
        }
        guard (200..<300).contains(response.statusCode) else {
            throw RemoteBackendError.httpStatus(
                response.statusCode,
                String(decoding: data.prefix(4096), as: UTF8.self))
        }
        return try JSONDecoder().decode(RemoteTranscriptionHealth.self, from: data)
    }
}

public actor RemoteTranscriptionBackend: TranscriptionBackend,
    TranscriptionRunQuiescing
{
    public nonisolated let location = ComputeLocation.remote

    private let configuration: RemoteBackendConfiguration
    private nonisolated let transport: any ChunkTransport
    private nonisolated let expectedModelId: String
    private nonisolated let retryPolicy: RemoteRetryPolicy
    private let healthClient: any RemoteHealthChecking
    private nonisolated let operations = AsyncOperationRegistry()
    private var preparedState: BackendState?

    public init(
        configuration: RemoteBackendConfiguration,
        transport: any ChunkTransport,
        healthClient: (any RemoteHealthChecking)? = nil
    ) {
        self.configuration = configuration
        self.transport = transport
        self.expectedModelId = configuration.expectedModelId
        self.retryPolicy = configuration.retry
        self.healthClient =
            healthClient ?? URLSessionRemoteHealthClient(configuration: configuration)
    }

    public func state() async -> BackendState {
        do {
            try configuration.validated()
            let health = try await healthClient.transcriptionHealth()
            guard health.modelId == configuration.expectedModelId else {
                return BackendState(
                    location: .remote,
                    isAvailable: false,
                    modelId: health.modelId,
                    needsDownload: false,
                    unavailableReason: RemoteBackendError.modelMismatch(
                        expected: configuration.expectedModelId,
                        actual: health.modelId
                    ).localizedDescription)
            }
            return BackendState(
                location: .remote,
                isAvailable: health.isAvailable,
                modelId: health.modelId,
                needsDownload: false,
                unavailableReason: health.unavailableReason)
        } catch {
            return BackendState(
                location: .remote,
                isAvailable: false,
                modelId: configuration.expectedModelId,
                needsDownload: false,
                unavailableReason: error.localizedDescription)
        }
    }

    public func prepare() async throws {
        _ = try await prepareAndReturnState()
    }

    /// The default protocol implementation calls `prepare()` and then
    /// `state()`, which would issue a second health request and reopen a race.
    /// Return the exact health result that was validated by preparation.
    public func beginTranscriptionRun() async throws -> BackendState {
        try await prepareAndReturnState()
    }

    private func prepareAndReturnState() async throws -> BackendState {
        try configuration.validated()
        let health = try await healthClient.transcriptionHealth()
        guard health.modelId == configuration.expectedModelId else {
            throw RemoteBackendError.modelMismatch(
                expected: configuration.expectedModelId,
                actual: health.modelId)
        }
        guard health.isAvailable else {
            throw RemoteBackendError.unavailable(
                health.unavailableReason ?? String(localized: "服務尚未就緒"))
        }
        let state = BackendState(
            location: .remote,
            isAvailable: true,
            modelId: health.modelId,
            needsDownload: false)
        preparedState = state
        return state
    }

    public func release() {
        preparedState = nil
    }

    public nonisolated func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            operations.begin()
            let task = Task {
                defer { operations.end() }
                do {
                    try await self.requirePrepared()
                    try await self.streamChunkWithRetries(
                        audio: audio,
                        chunk: chunk,
                        options: options,
                        continuation: continuation)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// 重試放在 transport 之上：multipart 檔案是每次 `send` 重建的，
    /// 這一層才有乾淨的「重來一次」語意。
    ///
    /// **絕對規則：吐過內容之後不得重試。** `.partial` 已經送到 UI 成為預覽段落，
    /// 段落的重置權在 `ChunkTranscriptionPipeline`（`onChunkReset` / `partials.reset`），
    /// backend 沒有那個能力；偷偷重試會讓預覽重複。這條規則剛好把 backend 的重試
    /// 限縮在「還沒產出任何東西就掛了」——連線失敗、5xx、429、connectivityTimeout。
    private nonisolated func streamChunkWithRetries(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions,
        continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    ) async throws {
        let startedAt = ContinuousClock.now
        var attempt = 1
        while true {
            // 逐次嘗試重設，不是整個 chunk 一個。
            var producedOutput = false
            do {
                let stream = transport.send(
                    audio,
                    chunk: chunk,
                    options: options,
                    uploadProgress: { fraction in
                        continuation.yield(
                            .progress(
                                fraction: min(max(fraction, 0), 1) * 0.1,
                                detail: String(
                                    localized: "上傳音訊區塊")))
                    })
                for try await event in stream {
                    try Task.checkCancellation()
                    switch event {
                    case .progress(let fraction, let detail):
                        continuation.yield(
                            .progress(
                                fraction: 0.1 + min(max(fraction, 0), 1) * 0.9,
                                detail: detail))
                    case .partial:
                        producedOutput = true
                        continuation.yield(event)
                    case .finished(let result):
                        guard result.modelId == expectedModelId else {
                            throw RemoteBackendError.modelMismatch(
                                expected: expectedModelId,
                                actual: result.modelId)
                        }
                        producedOutput = true
                        continuation.yield(event)
                    }
                }
                return
            } catch {
                if Task.isCancelled { throw error }
                guard
                    !producedOutput,
                    let transient = error as? RemoteTransientFailure
                else { throw error }
                let spent = (ContinuousClock.now - startedAt).components
                let elapsed =
                    Double(spent.seconds) + Double(spent.attoseconds) / 1e18
                guard
                    let delay = retryPolicy.delaySeconds(
                        afterAttempt: attempt,
                        elapsedSeconds: elapsed,
                        retryAfterSeconds: transient.retryAfterSeconds,
                        randomUnitInterval: Double.random(in: 0...1))
                else { throw error }
                // 進度會回捲，給它一個解釋。
                continuation.yield(
                    .progress(
                        fraction: 0,
                        detail: String(localized: "遠端服務暫時失敗，重試中")))
                try await Task.sleep(for: .seconds(delay))
                attempt += 1
            }
        }
    }

    /// `waitForQuiescence` 只在等待被取消時提早返回，所以取消要往上表達成
    /// `CancellationError`——`PreferredTranscriptionBackend` 的 fallback 才會中止，
    /// 不會在還有 in-flight producer 時就 `release()` 舊 backend。
    public func awaitTranscriptionQuiescence() async throws {
        guard await operations.waitForQuiescence() else { throw CancellationError() }
        await transport.awaitQuiescence()
        try Task.checkCancellation()
    }

    private func requirePrepared() throws {
        guard preparedState != nil else {
            throw RemoteBackendError.notPrepared
        }
    }
}
