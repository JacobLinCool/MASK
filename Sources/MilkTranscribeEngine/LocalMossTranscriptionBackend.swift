import Foundation
import MilkTranscribeCore

/// Local file-transcription backend. It resolves MILK Transcribe-owned audio by recording
/// identifier and exposes exactly one planner-owned chunk per inference call.
///
/// 互斥不在這一層：lease 已經下沉到 `MossTranscriber`（唯一持有 MLX model 的 actor）。
/// 在這裡再取得一次 lease 會 100% 死鎖，也會讓 45 分鐘 chunk 的 86MB
/// `AudioSliceReader.read` 白白佔住互斥區。
public struct LocalMossTranscriptionBackend: TranscriptionBackend {
    public let location: ComputeLocation = .local

    private let transcriber: MossTranscriber
    private let audioStore: ManagedAudioStore

    public init(
        transcriber: MossTranscriber,
        dataDirectory: URL
    ) {
        self.transcriber = transcriber
        self.audioStore = ManagedAudioStore(dataDirectory: dataDirectory)
    }

    public func state() async -> BackendState {
        let downloaded = ModelCatalog.isPinnedAudioSnapshotComplete(
            ModelCatalog.modelDirectory(
                repo: transcriber.modelRepo,
                revision: transcriber.modelRevision),
            minimumWeightBytes: ModelCatalog.mossMinimumWeightBytes,
            requiresTokenizer: true)
        return BackendState(
            location: .local,
            isAvailable: true,
            modelId: transcriber.modelId,
            needsDownload: !downloaded,
            downloadFraction: ModelCatalog.statuses()
                .first(where: { $0.id == "moss" })?
                .fraction)
    }

    public func prepare() async throws {
        try await transcriber.preload()
    }

    public func release() async {
        await transcriber.unload()
    }

    public func transcribeChunk(
        audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try Task.checkCancellation()
                    let audioURL = try audioStore.resolve(audio)
                    let samples = try AudioSliceReader.read(
                        url: audioURL,
                        start: chunk.startSeconds,
                        end: chunk.endSeconds)
                    guard !samples.isEmpty else {
                        throw MilkTranscribeError.audioDecodeFailed(
                            "第 \(chunk.index) 塊沒有可轉錄的音訊")
                    }
                    for try await event in transcriber.transcribeChunkSamples(
                        samples, options: options)
                    {
                        try Task.checkCancellation()
                        continuation.yield(event)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
