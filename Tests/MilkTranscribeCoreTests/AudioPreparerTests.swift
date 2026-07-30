import AVFoundation
import Foundation
import Testing

@testable import MilkTranscribeCore

/// 產生測試用音訊檔：44.1kHz 立體聲 1 秒 440Hz 正弦波。
func makeTestWav(at url: URL, seconds: Double = 1.0) throws {
    let sampleRate = 44100.0
    let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 2, interleaved: false)!
    let file = try AVAudioFile(
        forWriting: url,
        settings: format.settings,
        commonFormat: .pcmFormatFloat32,
        interleaved: false)
    let frames = AVAudioFrameCount(sampleRate * seconds)
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
    buffer.frameLength = frames
    for channel in 0..<2 {
        let data = buffer.floatChannelData![channel]
        for i in 0..<Int(frames) {
            data[i] = sin(2 * .pi * 440 * Double(i) / sampleRate) > 0 ? 0.5 : -0.5
        }
    }
    try file.write(from: buffer)
}

@Suite("AudioPreparer")
struct AudioPreparerTests {

    @Test("44.1k 立體聲 → 16k mono wav + peaks")
    func preparesTo16kMono() throws {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)

        let source = temp.appendingPathComponent("source.wav")
        try makeTestWav(at: source, seconds: 1.0)

        let preparer = AudioPreparer(dataDirectory: temp)
        let prepared = try preparer.prepare(source: source, recordingId: "test-rec")

        // 時長 ~1 秒
        #expect(abs(prepared.durationSeconds - 1.0) < 0.02)

        // 輸出檔為 16kHz mono
        let output = try AVAudioFile(forReading: prepared.wavURL)
        #expect(output.processingFormat.sampleRate == 16000)
        #expect(output.processingFormat.channelCount == 1)

        // peaks：16000 frames / 512 → 32 buckets × (min,max) × Float32
        let peaksData = try Data(contentsOf: prepared.peaksURL)
        let pairCount = peaksData.count / (2 * MemoryLayout<Float>.size)
        #expect(pairCount >= 31 && pairCount <= 33)

        // 峰值應反映方波振幅（converter 濾波後略低於 0.5）
        let floats = peaksData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let maxPeak = floats.max() ?? 0
        #expect(maxPeak > 0.2)
    }

    @Test("來源不存在 → fileNotFound")
    func missingSource() {
        let temp = FileManager.default.temporaryDirectory
        let preparer = AudioPreparer(dataDirectory: temp)
        #expect(throws: MilkTranscribeError.self) {
            _ = try preparer.prepare(
                source: temp.appendingPathComponent("nope-\(UUID().uuidString).wav"),
                recordingId: "x")
        }
    }
}
