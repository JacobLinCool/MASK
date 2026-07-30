import CryptoKit
import Foundation
import MilkTranscribeCore

public struct RemoteChunkRequestMetadata: Codable, Sendable {
    /// v2：`requestId` 由「每次 send 新生的 UUID」改為決定性雜湊，並新增 `attempt`。
    public static let protocolVersion = 2

    public var protocolVersion: Int
    /// 決定性去重鍵：同一個 chunk 的每一次重試都相同，伺服器因此有去重的鑰匙。
    /// 由 `expectedModelId`、`recordingId`、chunk 索引與時間範圍、以及
    /// canonical 化的 `options` JSON 雜湊而來。
    public var requestId: String
    public var audio: AudioRef
    public var chunk: ChunkPlan.Chunk
    public var options: TranscriptionOptions
    public var expectedModelId: String
    /// 1-based 嘗試序號。**僅供伺服器記錄與診斷，不參與去重鍵。**
    public var attempt: Int

    public init(
        requestId: String,
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions,
        expectedModelId: String,
        attempt: Int = 1
    ) {
        self.protocolVersion = Self.protocolVersion
        self.requestId = requestId
        self.audio = audio
        self.chunk = chunk
        self.options = options
        self.expectedModelId = expectedModelId
        self.attempt = attempt
    }

    /// 去重鍵。內容改變（換模型、換 prompt、換時間範圍）就是另一個請求。
    public static func deterministicRequestId(
        expectedModelId: String,
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) throws -> String {
        var material = Data()
        material.append(Data(expectedModelId.utf8))
        material.append(0x0A)
        material.append(Data(audio.recordingId.utf8))
        material.append(0x0A)
        material.append(Data("\(chunk.index)".utf8))
        material.append(0x0A)
        material.append(Data("\(chunk.startSeconds)".utf8))
        material.append(0x0A)
        material.append(Data("\(chunk.endSeconds)".utf8))
        material.append(0x0A)
        material.append(try JSONEncoder.sorted.encode(options))
        let digest = SHA256.hash(data: material)
            .map { String(format: "%02x", $0) }
            .joined()
        return String(digest.prefix(32))
    }
}

/// Multipart request + NDJSON response contract for `/v1/compute/transcription/chunks`.
///
/// Parts:
/// - `metadata`: `application/json`, encoded as `RemoteChunkRequestMetadata`
/// - `audio`: `audio/flac`
///
/// Every response line is one JSON-encoded `EngineEvent`; exactly one terminal
/// `.finished` event is required.
public struct URLSessionChunkTransport: ChunkTransport, Sendable {
    private let configuration: RemoteBackendConfiguration
    private let encoder: any FLACChunkEncoding
    private let uploadSession: SharedUploadSession
    private let operations: AsyncOperationRegistry
    private let attempts: AttemptCounter
    private let scratchDirectory: URL

    public init(
        configuration: RemoteBackendConfiguration,
        audioStore: ManagedAudioStore,
        sessionConfiguration: URLSessionConfiguration = .ephemeral
    ) {
        self.init(
            configuration: configuration,
            encoder: FLACChunkEncoder(audioStore: audioStore),
            sessionConfiguration: sessionConfiguration,
            scratchDirectory: Self.uploadScratchDirectory(
                dataDirectory: audioStore.dataDirectory))
    }

    init(
        configuration: RemoteBackendConfiguration,
        encoder: any FLACChunkEncoding,
        sessionConfiguration: URLSessionConfiguration = .ephemeral,
        scratchDirectory: URL? = nil
    ) {
        self.configuration = configuration
        self.encoder = encoder
        self.uploadSession = SharedUploadSession(
            configuration: Self.tunedSessionConfiguration(
                sessionConfiguration,
                backend: configuration))
        self.operations = AsyncOperationRegistry()
        self.attempts = AttemptCounter()
        self.scratchDirectory =
            scratchDirectory
            ?? FileManager.default.temporaryDirectory
                .appendingPathComponent("milk-transcribe-remote-uploads", isDirectory: true)
    }

    public init(
        configuration: RemoteBackendConfiguration,
        dataDirectory: URL,
        sessionConfiguration: URLSessionConfiguration = .ephemeral
    ) {
        self.init(
            configuration: configuration,
            audioStore: ManagedAudioStore(dataDirectory: dataDirectory),
            sessionConfiguration: sessionConfiguration)
    }

    /// 上傳暫存檔的位置。刻意放在 app 自有資料目錄底下，開機時可以整個清掉
    /// （系統 temp 目錄的殘留無法區分是誰留下的）。
    public static func uploadScratchDirectory(dataDirectory: URL) -> URL {
        dataDirectory
            .standardizedFileURL
            .appendingPathComponent("tmp", isDirectory: true)
            .appendingPathComponent("remote-uploads", isDirectory: true)
    }

    /// 啟動時清理上一輪殘留的上傳暫存檔（當機／強制結束會留下）。
    public static func purgeUploadScratch(dataDirectory: URL) {
        try? FileManager.default.removeItem(
            at: uploadScratchDirectory(dataDirectory: dataDirectory))
    }

    public func send(
        _ audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions,
        uploadProgress: @escaping @Sendable (Double) -> Void
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            operations.begin()
            let task = Task {
                defer { operations.end() }
                let temporaryDirectory = scratchDirectory
                    .appendingPathComponent(UUID().uuidString, isDirectory: true)
                defer { try? FileManager.default.removeItem(at: temporaryDirectory) }
                do {
                    try configuration.validated()
                    let encodingTask = Task.detached(priority: .userInitiated) {
                        try encoder.encode(
                            audio, chunk: chunk, outputDirectory: temporaryDirectory)
                    }
                    let encoded = try await withTaskCancellationHandler {
                        try await encodingTask.value
                    } onCancel: {
                        encodingTask.cancel()
                    }
                    let metadata = try makeMetadata(
                        audio: audio, chunk: chunk, options: options)
                    let multipart = try MultipartUploadFile.build(
                        metadata: metadata,
                        flacURL: encoded.fileURL,
                        directory: temporaryDirectory)
                    guard multipart.byteCount <= configuration.maximumUploadBytes else {
                        throw RemoteBackendError.uploadTooLarge(
                            actual: multipart.byteCount,
                            maximum: configuration.maximumUploadBytes)
                    }

                    var request = URLRequest(
                        url: configuration.chunkURL,
                        // 「閒置」上限：兩個 byte 之間最長可以沉默多久。
                        // 總時間上限在 session 的 timeoutIntervalForResource。
                        timeoutInterval:
                            configuration.chunkIdleTimeoutSeconds)
                    request.httpMethod = "POST"
                    request.setValue(
                        multipart.contentType,
                        forHTTPHeaderField: "Content-Type")
                    request.setValue(
                        "application/x-ndjson",
                        forHTTPHeaderField: "Accept")
                    if let token = configuration.bearerToken {
                        request.setValue(
                            "Bearer \(token)",
                            forHTTPHeaderField: "Authorization")
                    }

                    let transfer = RemoteUploadTransfer(
                        request: request,
                        uploadFileURL: multipart.fileURL,
                        session: uploadSession,
                        limits: configuration.responseLimits,
                        connectivityWaitSeconds: configuration.connectivityWaitSeconds,
                        events: continuation,
                        uploadProgress: uploadProgress)
                    try await transfer.run()
                    attempts.forget(metadata.requestId)
                } catch is CancellationError {
                    continuation.finish(throwing: CancellationError())
                } catch {
                    continuation.finish(
                        throwing: Task.isCancelled ? CancellationError() : error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func awaitQuiescence() async {
        _ = await awaitQuiescenceResult()
    }

    /// - Returns: `true` = 確實已靜止；`false` = 等待被取消，仍有 in-flight 作業。
    ///
    /// `ChunkTransport.awaitQuiescence()` 的簽章回傳 `Void`，表達不了這個差別；
    /// 呼叫端若在意，用這個版本。
    @discardableResult
    public func awaitQuiescenceResult() async -> Bool {
        await operations.waitForQuiescence()
    }

    private func makeMetadata(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) throws -> RemoteChunkRequestMetadata {
        var effectiveOptions = options
        if configuration.hotwordPolicy == .strip {
            // 名冊不出門：清空之後才編碼，requestId 也依清空後的內容計算。
            effectiveOptions.prompt = nil
        }
        let requestId = try RemoteChunkRequestMetadata.deterministicRequestId(
            expectedModelId: configuration.expectedModelId,
            audio: audio,
            chunk: chunk,
            options: effectiveOptions)
        return RemoteChunkRequestMetadata(
            requestId: requestId,
            audio: audio,
            chunk: chunk,
            options: effectiveOptions,
            expectedModelId: configuration.expectedModelId,
            attempt: attempts.next(for: requestId))
    }

    /// internal 而非 private：兩個 timeout 的對應關係是這一層唯一的行為，
    /// 測試要能直接釘住它（URLSession 的 session 設定從 URLProtocol 看不到）。
    static func tunedSessionConfiguration(
        _ base: URLSessionConfiguration,
        backend: RemoteBackendConfiguration
    ) -> URLSessionConfiguration {
        // copy() 失敗時退回 base 本身：寧可動到呼叫端的物件，也不能靜默少設 timeout
        //（少設就是這次要修的那個「斷網後永遠卡住」的 bug）。
        let value = (base.copy() as? URLSessionConfiguration) ?? base
        // 保留 waitsForConnectivity：Wi-Fi 切換之類的瞬斷不該讓整份錄音掉回本機。
        // 等待的上限另由 connectivityWaitSeconds + taskIsWaitingForConnectivity 界定。
        value.waitsForConnectivity = true
        value.timeoutIntervalForRequest = backend.chunkIdleTimeoutSeconds
        // 沒有這一行，ephemeral 的預設是 7 天：斷網時 URLSession 安靜地等，
        // stream 不丟錯 → 重試不觸發 → 本機降級永遠不會被呼叫。
        value.timeoutIntervalForResource = backend.chunkRequestTimeoutSeconds
        return value
    }
}

/// 每個 `requestId` 已經送出幾次。決定性 `requestId` 讓 transport 不必知道
/// 上層重試了幾次，也能填出正確的 `attempt`。
///
/// 只在成功時忘記該筆——失敗後上層可能還要重試，這時候必須繼續遞增。
/// 條目數上限就是這條錄音的 chunk 數。
private final class AttemptCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var counts: [String: Int] = [:]

    func next(for requestId: String) -> Int {
        lock.withLock {
            let value = (counts[requestId] ?? 0) + 1
            counts[requestId] = value
            return value
        }
    }

    func forget(_ requestId: String) {
        lock.withLock { _ = counts.removeValue(forKey: requestId) }
    }
}

/// 整個 transport 共用一個 `URLSession`。
///
/// 每個 chunk 各開一條 session 會讓連線池完全無法重用——`remoteConcurrency` 6
/// 的長錄音要為此多做數十次 TLS handshake。delegate 以 task 為 key 多工，
/// 所以任何一個 transfer 結束都**不得**呼叫 `invalidate`，否則會殺掉其他人。
private final class SharedUploadSession: @unchecked Sendable {
    private let delegate = SharedUploadDelegate()
    private let session: URLSession

    init(configuration: URLSessionConfiguration) {
        session = URLSession(
            configuration: configuration,
            delegate: delegate,
            delegateQueue: nil)
    }

    deinit {
        // URLSession 會強引用 delegate；holder 本身不被 session 引用，
        // 所以這裡是唯一能打破循環的地方。
        session.finishTasksAndInvalidate()
    }

    /// 建立 upload task 並登記 transfer。**回傳的 task 尚未 resume**，
    /// 呼叫端要先把 handle 存好再 resume，才不會有「已開始但抓不到 handle」的空窗。
    func makeUploadTask(
        request: URLRequest,
        fileURL: URL,
        transfer: RemoteUploadTransfer
    ) -> URLSessionUploadTask {
        let task = session.uploadTask(with: request, fromFile: fileURL)
        delegate.register(transfer, for: task)
        return task
    }
}

private final class SharedUploadDelegate: NSObject, URLSessionDataDelegate,
    URLSessionTaskDelegate, @unchecked Sendable
{
    private let lock = NSLock()
    private var transfers: [ObjectIdentifier: RemoteUploadTransfer] = [:]

    func register(_ transfer: RemoteUploadTransfer, for task: URLSessionTask) {
        lock.withLock { transfers[ObjectIdentifier(task)] = transfer }
    }

    private func transfer(for task: URLSessionTask) -> RemoteUploadTransfer? {
        lock.withLock { transfers[ObjectIdentifier(task)] }
    }

    private func removeTransfer(for task: URLSessionTask) -> RemoteUploadTransfer? {
        lock.withLock { transfers.removeValue(forKey: ObjectIdentifier(task)) }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let transfer = transfer(for: dataTask) else {
            completionHandler(.cancel)
            return
        }
        transfer.didReceive(response: response, completionHandler: completionHandler)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive data: Data
    ) {
        transfer(for: dataTask)?.didReceive(data: data)
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didSendBodyData bytesSent: Int64,
        totalBytesSent: Int64,
        totalBytesExpectedToSend: Int64
    ) {
        transfer(for: task)?.didSendBodyData(
            totalBytesSent: totalBytesSent,
            totalBytesExpectedToSend: totalBytesExpectedToSend)
    }

    func urlSession(
        _ session: URLSession,
        taskIsWaitingForConnectivity task: URLSessionTask
    ) {
        transfer(for: task)?.didStartWaitingForConnectivity()
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        removeTransfer(for: task)?.didComplete(with: error)
    }
}

private struct MultipartUploadFile {
    var fileURL: URL
    var contentType: String
    var byteCount: Int64

    static func build(
        metadata: RemoteChunkRequestMetadata,
        flacURL: URL,
        directory: URL
    ) throws -> Self {
        let boundary = "MILK Transcribe-\(UUID().uuidString)"
        let bodyURL = directory.appendingPathComponent("request.multipart")
        FileManager.default.createFile(atPath: bodyURL.path, contents: nil)
        let output = try FileHandle(forWritingTo: bodyURL)
        defer { try? output.close() }

        func write(_ string: String) throws {
            try output.write(contentsOf: Data(string.utf8))
        }

        try write("--\(boundary)\r\n")
        try write("Content-Disposition: form-data; name=\"metadata\"\r\n")
        try write("Content-Type: application/json\r\n\r\n")
        try output.write(contentsOf: JSONEncoder.sorted.encode(metadata))
        try write("\r\n--\(boundary)\r\n")
        try write(
            "Content-Disposition: form-data; name=\"audio\"; filename=\"chunk.flac\"\r\n")
        try write("Content-Type: audio/flac\r\n\r\n")

        let input = try FileHandle(forReadingFrom: flacURL)
        defer { try? input.close() }
        while let data = try input.read(upToCount: 1024 * 1024), !data.isEmpty {
            try Task.checkCancellation()
            try output.write(contentsOf: data)
        }
        try write("\r\n--\(boundary)--\r\n")

        let byteCount =
            (try bodyURL.resourceValues(forKeys: [.fileSizeKey]).fileSize)
            .map(Int64.init) ?? 0
        return Self(
            fileURL: bodyURL,
            contentType: "multipart/form-data; boundary=\(boundary)",
            byteCount: byteCount)
    }
}

extension JSONEncoder {
    static var sorted: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return encoder
    }
}

private final class RemoteUploadTransfer: @unchecked Sendable {
    private let request: URLRequest
    private let uploadFileURL: URL
    private let session: SharedUploadSession
    private let limits: RemoteResponseLimits
    private let connectivityWaitSeconds: TimeInterval
    private let events: AsyncThrowingStream<EngineEvent, Error>.Continuation
    private let uploadProgress: @Sendable (Double) -> Void
    private let lock = NSLock()

    private var completion: CheckedContinuation<Void, Error>?
    private var task: URLSessionUploadTask?
    private var responseStatus: Int?
    private var retryAfterSeconds: Double?
    /// 只在非 2xx 時累積，且達 `maximumErrorBodyBytes` 就停。
    /// 一份 45 分鐘 chunk 的成功回應整份留在記憶體裡毫無用處。
    private var responseData = Data()
    private var eventDecoder: RemoteEventStreamDecoder
    private var completed = false
    private var cancellationRequested = false
    private var connectivityTimer: Task<Void, Never>?
    private var connectivityExpired = false

    init(
        request: URLRequest,
        uploadFileURL: URL,
        session: SharedUploadSession,
        limits: RemoteResponseLimits,
        connectivityWaitSeconds: TimeInterval,
        events: AsyncThrowingStream<EngineEvent, Error>.Continuation,
        uploadProgress: @escaping @Sendable (Double) -> Void
    ) {
        self.request = request
        self.uploadFileURL = uploadFileURL
        self.session = session
        self.limits = limits
        self.connectivityWaitSeconds = connectivityWaitSeconds
        self.events = events
        self.uploadProgress = uploadProgress
        self.eventDecoder = RemoteEventStreamDecoder(limits: limits)
    }

    func run() async throws {
        try Task.checkCancellation()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation {
                (continuation: CheckedContinuation<Void, Error>) in
                let wasCancelled = lock.withLock {
                    guard !cancellationRequested else { return true }
                    completion = continuation
                    return false
                }
                if wasCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                let uploadTask = session.makeUploadTask(
                    request: request,
                    fileURL: uploadFileURL,
                    transfer: self)
                let cancelImmediately = lock.withLock { () -> Bool in
                    task = uploadTask
                    return cancellationRequested
                }
                if cancelImmediately {
                    uploadTask.cancel()
                    // 未 resume 的 task 不保證會回 delegate；finish 是冪等的，
                    // 這裡補一刀確保 continuation 一定被 resume。
                    finish(CancellationError())
                } else {
                    uploadTask.resume()
                }
            }
        } onCancel: {
            self.cancel()
        }
    }

    private func cancel() {
        let currentTask = lock.withLock { () -> URLSessionUploadTask? in
            cancellationRequested = true
            return task
        }
        currentTask?.cancel()
    }

    // MARK: - delegate 轉發

    func didReceive(
        response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let response = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            finish(RemoteBackendError.invalidHTTPResponse)
            return
        }
        let timer: Task<Void, Never>? = lock.withLock {
            responseStatus = response.statusCode
            retryAfterSeconds = RemoteFailureClassifier.retryAfterSeconds(
                from: response.value(forHTTPHeaderField: "Retry-After"))
            let timer = connectivityTimer
            connectivityTimer = nil
            return timer
        }
        timer?.cancel()
        completionHandler(.allow)
    }

    func didReceive(data: Data) {
        enum Action {
            case decoded([EngineEvent])
            case failed(any Error)
            case ignore
        }
        let action: Action = lock.withLock {
            guard !completed else { return .ignore }
            guard let status = responseStatus else {
                return .failed(RemoteBackendError.invalidHTTPResponse)
            }
            guard (200..<300).contains(status) else {
                // 只保留錯誤訊息需要的前綴。
                let room = limits.maximumErrorBodyBytes - responseData.count
                if room > 0 {
                    responseData.append(data.prefix(room))
                }
                return .ignore
            }
            do {
                return .decoded(try eventDecoder.append(data))
            } catch {
                return .failed(error)
            }
        }
        switch action {
        case .decoded(let decoded):
            for event in decoded {
                events.yield(event)
            }
        case .failed(let error):
            // 先在鎖內取出 task 再 cancel：直接讀 `task?` 會與 finish() 的清空競態。
            let currentTask = lock.withLock { task }
            currentTask?.cancel()
            finish(error)
        case .ignore:
            break
        }
    }

    func didSendBodyData(totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        guard totalBytesExpectedToSend > 0 else { return }
        uploadProgress(
            min(max(Double(totalBytesSent) / Double(totalBytesExpectedToSend), 0), 1))
    }

    /// URLSession 沒有「等待連線」的上限旋鈕（`waitsForConnectivity` 的等待只受
    /// `timeoutIntervalForResource` 約束，而那是刻意設成一小時的），所以自己做。
    func didStartWaitingForConnectivity() {
        lock.withLock {
            guard !completed, connectivityTimer == nil else { return }
            let seconds = connectivityWaitSeconds
            connectivityTimer = Task { [weak self] in
                try? await Task.sleep(for: .seconds(seconds))
                guard !Task.isCancelled else { return }
                self?.expireConnectivityWait()
            }
        }
    }

    private func expireConnectivityWait() {
        let currentTask = lock.withLock { () -> URLSessionUploadTask? in
            guard !completed else { return nil }
            connectivityExpired = true
            connectivityTimer = nil
            return task
        }
        currentTask?.cancel()
        finish(
            RemoteBackendError.connectivityTimeout(seconds: connectivityWaitSeconds))
    }

    func didComplete(with error: Error?) {
        if let error {
            // 被連線逾時主動取消的，錯誤語意是逾時而不是 URLError.cancelled。
            let expired = lock.withLock { connectivityExpired }
            if expired {
                finish(
                    RemoteBackendError.connectivityTimeout(
                        seconds: connectivityWaitSeconds))
            } else {
                finish(error)
            }
            return
        }
        let terminalResult: Result<[EngineEvent], Error> = lock.withLock {
            guard let status = responseStatus else {
                return .failure(RemoteBackendError.invalidHTTPResponse)
            }
            if !(200..<300).contains(status) {
                return .failure(
                    RemoteBackendError.httpStatus(
                        status,
                        String(
                            decoding: responseData.prefix(limits.maximumErrorBodyBytes),
                            as: UTF8.self)))
            }
            do {
                return .success(try eventDecoder.finish())
            } catch {
                return .failure(error)
            }
        }
        switch terminalResult {
        case .success(let decoded):
            for event in decoded {
                events.yield(event)
            }
            finish(nil)
        case .failure(let error):
            finish(error)
        }
    }

    private func finish(_ error: Error?) {
        let outcome:
            (
                continuation: CheckedContinuation<Void, Error>?,
                timer: Task<Void, Never>?,
                retryAfter: Double?
            )? = lock.withLock {
                guard !completed else { return nil }
                completed = true
                let continuation = completion
                let timer = connectivityTimer
                completion = nil
                connectivityTimer = nil
                task = nil
                return (continuation, timer, retryAfterSeconds)
            }
        guard let outcome else { return }
        outcome.timer?.cancel()
        guard let continuation = outcome.continuation else { return }
        if let error {
            // 分類在這一層：只有 transport 看得到 HTTP 狀態與 Retry-After。
            let classified = RemoteFailureClassifier.classify(
                error, retryAfterSeconds: outcome.retryAfter)
            events.finish(throwing: classified)
            continuation.resume(throwing: classified)
        } else {
            events.finish()
            continuation.resume()
        }
    }
}
