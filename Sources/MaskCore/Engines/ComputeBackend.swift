import Foundation

public enum ComputeLocation: String, Codable, Sendable {
    case local
    case remote
}

public struct BackendState: Codable, Sendable, Equatable {
    public var location: ComputeLocation
    public var isAvailable: Bool
    /// Immutable `repository@revision` identity of the weights used by this backend.
    public var modelId: String
    public var needsDownload: Bool
    public var downloadFraction: Double?
    public var unavailableReason: String?

    public init(
        location: ComputeLocation,
        isAvailable: Bool,
        modelId: String,
        needsDownload: Bool,
        downloadFraction: Double? = nil,
        unavailableReason: String? = nil
    ) {
        self.location = location
        self.isAvailable = isAvailable
        self.modelId = modelId
        self.needsDownload = needsDownload
        self.downloadFraction = downloadFraction
        self.unavailableReason = unavailableReason
    }
}

/// A compute implementation and its lifecycle, independent of where it executes.
public protocol ComputeBackend: Sendable {
    var location: ComputeLocation { get }
    func state() async -> BackendState
    func prepare() async throws
    func release() async
}

/// Stable model-management identity paired with a lifecycle backend.
///
/// `BackendState.modelId` identifies immutable weights and can legitimately be
/// shared by local and remote implementations. It must therefore never be used
/// as a settings-row key.
public struct ComputeBackendRegistration: Sendable {
    public let id: String
    public let backend: any ComputeBackend

    public init(id: String, backend: any ComputeBackend) {
        precondition(
            !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            "compute backend registration id must not be empty")
        self.id = id
        self.backend = backend
    }
}

public struct ComputeBackendPreparationFailure: Sendable, Equatable {
    public let id: String
    public let modelId: String
    public let message: String

    public init(id: String, modelId: String, message: String) {
        self.id = id
        self.modelId = modelId
        self.message = message
    }
}

/// The backend used by the file-transcription pipeline.
public protocol TranscriptionBackend: ComputeBackend, ChunkTranscribing {
    /// Freezes one prepared backend for the complete planner fan-out.
    func beginTranscriptionRun() async throws -> BackendState
    /// Replaces a failed remote backend with a prepared local backend so the
    /// caller can rerun the entire chunk plan from the beginning.
    ///
    /// The caller must first cancel and await every in-flight chunk. Returning
    /// `nil` means that this backend has no run-level fallback. Cancellation
    /// must never call this method.
    func recoverTranscriptionRun(
        from failedState: BackendState
    ) async throws -> BackendState?
    /// Releases the run-level freeze after every chunk has finished or failed.
    func endTranscriptionRun() async
}

/// Explicit proof that a remote backend can await cleanup after its streams are
/// cancelled. Runtime fallback is unsafe without this capability.
public protocol TranscriptionRunQuiescing: Sendable {
    func awaitTranscriptionQuiescence() async throws
}

extension TranscriptionBackend {
    public func beginTranscriptionRun() async throws -> BackendState {
        try await prepare()
        return await state()
    }

    public func recoverTranscriptionRun(
        from failedState: BackendState
    ) async throws -> BackendState? {
        nil
    }

    public func endTranscriptionRun() async {}
}

/// Upload boundary implemented only by a remote transcription backend.
public protocol ChunkTransport: Sendable {
    func send(
        _ audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions,
        uploadProgress: @escaping @Sendable (Double) -> Void
    ) -> AsyncThrowingStream<EngineEvent, Error>

    /// Returns only after every stream producer created by this transport has
    /// finished cleanup following completion or cancellation.
    func awaitQuiescence() async
}
