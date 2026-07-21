@preconcurrency import AVFoundation
import Foundation

/// AVAudioConverterInputBlock 是 @Sendable，讀檔錯誤要經 box 帶出來。
/// 實際上 input block 只在 convert() 呼叫期間同步執行，無並發存取。
private final class ErrorBox: @unchecked Sendable {
    var error: Error?
}

public struct PreparedAudio: Sendable, Equatable {
    public var wavURL: URL
    public var peaksURL: URL
    public var durationSeconds: Double
}

/// 把任意音訊檔轉成 pipeline 的標準格式：16kHz mono int16 wav ＋ 波形峰值快取。
/// 純 AVFoundation，無 MLX 依賴。
public struct AudioPreparer: Sendable {
    /// 每 bucket 的樣本數（16kHz 下 512 samples = 32ms）。
    public static let peaksBucketSize = 512

    public let dataDirectory: URL

    public init(dataDirectory: URL) {
        self.dataDirectory = dataDirectory
    }

    /// 同步阻塞（呼叫端請包在背景 Task）。回傳標準化 wav 與 peaks 檔位置。
    public func prepare(source: URL, recordingId: String) throws -> PreparedAudio {
        guard FileManager.default.fileExists(atPath: source.path) else {
            throw MaskError.fileNotFound(source.path)
        }
        let audioDir = dataDirectory.appendingPathComponent("audio")
        let peaksDir = dataDirectory.appendingPathComponent("peaks")
        try FileManager.default.createDirectory(at: audioDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: peaksDir, withIntermediateDirectories: true)

        let wavURL = audioDir.appendingPathComponent("\(recordingId).wav")
        let peaksURL = peaksDir.appendingPathComponent("\(recordingId).peaks")

        let input: AVAudioFile
        do {
            input = try AVAudioFile(forReading: source)
        } catch {
            throw MaskError.audioDecodeFailed("無法開啟 \(source.lastPathComponent)：\(error.localizedDescription)")
        }
        let inFormat = input.processingFormat

        guard
            let outFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
            let converter = AVAudioConverter(from: inFormat, to: outFormat)
        else {
            throw MaskError.audioDecodeFailed("無法建立 16kHz mono 轉換器（來源格式 \(inFormat)）")
        }

        let writeSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16000,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        let output = try AVAudioFile(
            forWriting: wavURL, settings: writeSettings,
            commonFormat: .pcmFormatFloat32, interleaved: false)

        guard
            let inBuffer = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: 65536),
            let outBuffer = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: 65536)
        else {
            throw MaskError.audioDecodeFailed("緩衝區配置失敗")
        }

        let readErrorBox = ErrorBox()
        let inputBlock: AVAudioConverterInputBlock = { _, status in
            do {
                // EOF 後再 read 會丟 GenericObjCError，必須先用 framePosition 擋
                guard input.framePosition < input.length else {
                    status.pointee = .endOfStream
                    return nil
                }
                inBuffer.frameLength = 0
                try input.read(into: inBuffer)
                if inBuffer.frameLength == 0 {
                    status.pointee = .endOfStream
                    return nil
                }
                status.pointee = .haveData
                return inBuffer
            } catch {
                readErrorBox.error = error
                status.pointee = .endOfStream
                return nil
            }
        }

        var peaks: [Float] = []
        var bucketMin: Float = .greatestFiniteMagnitude
        var bucketMax: Float = -.greatestFiniteMagnitude
        var bucketFill = 0
        var totalFrames: Int64 = 0

        conversion: while true {
            outBuffer.frameLength = 0
            var convertError: NSError?
            let status = converter.convert(to: outBuffer, error: &convertError, withInputFrom: inputBlock)
            if let convertError {
                throw MaskError.audioDecodeFailed(convertError.localizedDescription)
            }
            if let readError = readErrorBox.error {
                throw MaskError.audioDecodeFailed(readError.localizedDescription)
            }

            let frames = Int(outBuffer.frameLength)
            if frames > 0, let channel = outBuffer.floatChannelData?[0] {
                try output.write(from: outBuffer)
                totalFrames += Int64(frames)
                for i in 0..<frames {
                    let sample = channel[i]
                    bucketMin = min(bucketMin, sample)
                    bucketMax = max(bucketMax, sample)
                    bucketFill += 1
                    if bucketFill == Self.peaksBucketSize {
                        peaks.append(bucketMin)
                        peaks.append(bucketMax)
                        bucketMin = .greatestFiniteMagnitude
                        bucketMax = -.greatestFiniteMagnitude
                        bucketFill = 0
                    }
                }
            }

            switch status {
            case .endOfStream, .error:
                break conversion
            default:
                continue
            }
        }
        if bucketFill > 0 {
            peaks.append(bucketMin)
            peaks.append(bucketMax)
        }

        let peaksData = peaks.withUnsafeBufferPointer { Data(buffer: $0) }
        try peaksData.write(to: peaksURL)

        return PreparedAudio(
            wavURL: wavURL,
            peaksURL: peaksURL,
            durationSeconds: Double(totalFrames) / 16000.0
        )
    }
}
