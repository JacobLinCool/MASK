@preconcurrency import AVFoundation
import Foundation
import MilkTranscribeCore

/// 麥克風擷取：AVAudioEngine tap → 16kHz mono Float 塊的 AsyncStream。
/// tap 在 audio thread 回呼，只做格式轉換與 yield；後續處理在 LiveSessionActor。
final class MicCapture: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private var continuation: AsyncStream<[Float]>.Continuation?

    func start() throws -> AsyncStream<[Float]> {
        let input = engine.inputNode
        let inputFormat = input.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0 else {
            throw MilkTranscribeError.liveSession(String(localized: "找不到可用的麥克風輸入"))
        }
        guard
            let outputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1,
                interleaved: false),
            let converter = AVAudioConverter(from: inputFormat, to: outputFormat)
        else {
            throw MilkTranscribeError.liveSession(String(localized: "無法建立 16kHz 轉換器"))
        }

        let (stream, continuation) = AsyncStream.makeStream(
            of: [Float].self, bufferingPolicy: .unbounded)
        self.continuation = continuation

        let ratio = 16000.0 / inputFormat.sampleRate
        input.installTap(onBus: 0, bufferSize: 2048, format: inputFormat) { buffer, _ in
            let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
            guard
                let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity)
            else { return }
            nonisolated(unsafe) var fed = false
            var error: NSError?
            converter.convert(to: output, error: &error) { _, status in
                if fed {
                    status.pointee = .noDataNow
                    return nil
                }
                fed = true
                status.pointee = .haveData
                return buffer
            }
            guard error == nil, output.frameLength > 0,
                let channel = output.floatChannelData?[0]
            else { return }
            continuation.yield(
                Array(UnsafeBufferPointer(start: channel, count: Int(output.frameLength))))
        }

        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw MilkTranscribeError.liveSession(
                String(localized: "麥克風啟動失敗：\(error.localizedDescription)"))
        }
        return stream
    }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        continuation?.finish()
        continuation = nil
    }
}
