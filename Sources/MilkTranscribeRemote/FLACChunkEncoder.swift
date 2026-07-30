@preconcurrency import AVFoundation
import Foundation
import MilkTranscribeCore

public struct EncodedFLACChunk: Sendable, Equatable {
    public var fileURL: URL
    public var frameCount: Int64
    public var byteCount: Int64

    public init(fileURL: URL, frameCount: Int64, byteCount: Int64) {
        self.fileURL = fileURL
        self.frameCount = frameCount
        self.byteCount = byteCount
    }
}

protocol FLACChunkEncoding: Sendable {
    func encode(
        _ audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        outputDirectory: URL
    ) throws -> EncodedFLACChunk
}

/// Encodes only the requested range. The local transcription path never constructs this type.
public struct FLACChunkEncoder: Sendable, FLACChunkEncoding {
    /// 允許 chunk 終點超出檔案長度的上限（frame 數）。
    ///
    /// `ChunkPlan.validated` 已經把計畫的最後一塊夾在錄音長度的一個 frame 內，
    /// 幾個 frame 的餘裕足以吸收 `Double(frame) / Double(sampleRate)` 來回換算的尾差。
    /// 再多就不是浮點誤差，而是計畫與檔案不一致——那時候**不能**靜默夾斷：
    /// 送出去的音訊比 chunk 短，回來的逐字稿卻會被貼回整段時間範圍。
    static let truncationToleranceFrames: AVAudioFramePosition = 8

    private let audioStore: ManagedAudioStore

    public init(audioStore: ManagedAudioStore) {
        self.audioStore = audioStore
    }

    public func encode(
        _ audio: AudioRef,
        chunk: ChunkPlan.Chunk,
        outputDirectory: URL
    ) throws -> EncodedFLACChunk {
        _ = try audio.validated()
        guard
            chunk.startSeconds.isFinite,
            chunk.endSeconds.isFinite,
            chunk.startSeconds >= 0,
            chunk.endSeconds > chunk.startSeconds
        else {
            throw RemoteBackendError.invalidAudioRange
        }
        if let start = audio.startSeconds, chunk.startSeconds < start {
            throw RemoteBackendError.invalidAudioRange
        }
        if let end = audio.endSeconds, chunk.endSeconds > end {
            throw RemoteBackendError.invalidAudioRange
        }

        let sourceURL = try audioStore.resolve(audio)
        let input = try AVAudioFile(forReading: sourceURL)
        let sampleRate = input.processingFormat.sampleRate
        guard sampleRate > 0 else { throw RemoteBackendError.invalidAudioRange }

        let startFrame = AVAudioFramePosition(chunk.startSeconds * sampleRate)
        let requestedEnd = AVAudioFramePosition(chunk.endSeconds * sampleRate)
        // 計畫器的最後一塊常常因為浮點換算多算幾個 frame，那種尾差夾斷即可，
        // 不必讓整份錄音失敗；但真的超出檔案的請求要當成錯誤。
        guard requestedEnd - input.length <= Self.truncationToleranceFrames else {
            throw RemoteBackendError.invalidAudioRange
        }
        let endFrame = min(requestedEnd, input.length)
        guard startFrame >= 0, startFrame < endFrame else {
            throw RemoteBackendError.invalidAudioRange
        }

        try FileManager.default.createDirectory(
            at: outputDirectory, withIntermediateDirectories: true)
        let outputURL = outputDirectory.appendingPathComponent(
            "\(audio.recordingId)-\(chunk.index).flac")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatFLAC,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: 1,
            AVEncoderBitDepthHintKey: 16,
        ]
        input.framePosition = startFrame
        let capacity: AVAudioFrameCount = 65_536
        try autoreleasepool {
            let output = try AVAudioFile(
                forWriting: outputURL,
                settings: settings,
                commonFormat: input.processingFormat.commonFormat,
                interleaved: input.processingFormat.isInterleaved)
            guard
                let buffer = AVAudioPCMBuffer(
                    pcmFormat: input.processingFormat,
                    frameCapacity: capacity)
            else {
                throw RemoteBackendError.invalidAudioRange
            }

            var remaining = endFrame - startFrame
            while remaining > 0 {
                try Task.checkCancellation()
                let count = AVAudioFrameCount(min(Int64(capacity), remaining))
                buffer.frameLength = 0
                try input.read(into: buffer, frameCount: count)
                guard buffer.frameLength > 0 else { break }
                try output.write(from: buffer)
                remaining -= AVAudioFramePosition(buffer.frameLength)
            }
            guard remaining == 0 else {
                throw RemoteBackendError.invalidAudioRange
            }
        }

        let byteCount =
            (try outputURL.resourceValues(forKeys: [.fileSizeKey]).fileSize)
            .map(Int64.init) ?? 0
        return EncodedFLACChunk(
            fileURL: outputURL,
            frameCount: Int64(endFrame - startFrame),
            byteCount: byteCount)
    }
}
