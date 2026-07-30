@preconcurrency import AVFoundation
import Foundation

/// 把記憶體中的 16kHz mono 樣本寫成標準 wav 與 peaks 檔（即時錄音存檔用）。
public enum AudioFileWriter {

    public static func writeWav16kMono(_ samples: [Float], to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let writeSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16000,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
        ]
        let file = try AVAudioFile(
            forWriting: url, settings: writeSettings,
            commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!

        var offset = 0
        let chunkSize = 65536
        while offset < samples.count {
            let count = min(chunkSize, samples.count - offset)
            guard
                let buffer = AVAudioPCMBuffer(
                    pcmFormat: format, frameCapacity: AVAudioFrameCount(count))
            else { throw MilkTranscribeError.audioDecodeFailed("緩衝區配置失敗") }
            buffer.frameLength = AVAudioFrameCount(count)
            samples.withUnsafeBufferPointer { pointer in
                buffer.floatChannelData![0].update(
                    from: pointer.baseAddress! + offset, count: count)
            }
            try file.write(from: buffer)
            offset += count
        }
    }

    public static func writePeaks(_ samples: [Float], to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var peaks: [Float] = []
        peaks.reserveCapacity(samples.count / AudioPreparer.peaksBucketSize * 2 + 2)
        var index = 0
        while index < samples.count {
            let end = min(index + AudioPreparer.peaksBucketSize, samples.count)
            var minValue: Float = .greatestFiniteMagnitude
            var maxValue: Float = -.greatestFiniteMagnitude
            for i in index..<end {
                minValue = min(minValue, samples[i])
                maxValue = max(maxValue, samples[i])
            }
            peaks.append(minValue)
            peaks.append(maxValue)
            index = end
        }
        let data = peaks.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: url)
    }
}
