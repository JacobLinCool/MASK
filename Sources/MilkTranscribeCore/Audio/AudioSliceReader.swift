@preconcurrency import AVFoundation
import Foundation

/// 從標準化 16kHz mono wav 讀出指定時間範圍的樣本（聲紋抽取用）。
public enum AudioSliceReader {

    public static func read(url: URL, start: Double, end: Double) throws -> [Float] {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw MilkTranscribeError.audioDecodeFailed("無法開啟 \(url.lastPathComponent)")
        }
        let sampleRate = file.processingFormat.sampleRate
        let startFrame = AVAudioFramePosition(max(0, start) * sampleRate)
        let endFrame = min(AVAudioFramePosition(end * sampleRate), file.length)
        let frameCount = AVAudioFrameCount(max(0, endFrame - startFrame))
        guard frameCount > 0 else { return [] }

        guard
            let buffer = AVAudioPCMBuffer(
                pcmFormat: file.processingFormat, frameCapacity: frameCount)
        else {
            throw MilkTranscribeError.audioDecodeFailed("緩衝區配置失敗")
        }
        file.framePosition = startFrame
        try file.read(into: buffer, frameCount: frameCount)

        guard let channel = buffer.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
    }
}
