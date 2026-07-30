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
    ///
    /// 原子寫入：兩個檔案都先寫成 `.tmp`，wav 與 peaks 都成功之後才 rename 就位。
    /// 中途失敗（解碼錯誤、磁碟滿、取消）不會留下截斷的 wav——那種檔案的檔名正好對得上
    /// 一個存在的 recording，`cleanupOrphanFiles` 永遠不會清掉它，而下游只會拿到
    /// 一份長度不對的音訊。
    public func prepare(source: URL, recordingId: String) throws -> PreparedAudio {
        guard FileManager.default.fileExists(atPath: source.path) else {
            throw MilkTranscribeError.fileNotFound(source.path)
        }
        _ = try AudioRef(recordingId: recordingId).validated()
        let store = ManagedAudioStore(dataDirectory: dataDirectory)
        try store.createDirectories()
        let wavURL = store.audioURL(for: recordingId)
        let peaksURL = store.peaksURL(for: recordingId)
        let wavTempURL = wavURL.appendingPathExtension("tmp")
        let peaksTempURL = peaksURL.appendingPathExtension("tmp")

        var committed = false
        defer {
            if !committed {
                try? FileManager.default.removeItem(at: wavTempURL)
                try? FileManager.default.removeItem(at: peaksTempURL)
            }
        }
        // AVAudioFile(forWriting:) 不會覆寫既有檔案的殘留內容，所以先清掉上一次
        // 中斷留下的 tmp。
        try? FileManager.default.removeItem(at: wavTempURL)
        try? FileManager.default.removeItem(at: peaksTempURL)

        // 轉換與 wav 寫入包在自己的 scope 裡：AVAudioFile 沒有顯式 close，
        // 必須讓它先解構才保證 header（frameLength）已經補完，rename 出去的檔案才完整。
        let converted = try convert(source: source, destination: wavTempURL)

        let peaksData = converted.peaks.withUnsafeBufferPointer { Data(buffer: $0) }
        try peaksData.write(to: peaksTempURL)

        // 兩份 tmp 都寫成功了才就位。rename 在同一個 volume 上是原子操作。
        try commit(wavTempURL, to: wavURL)
        try commit(peaksTempURL, to: peaksURL)
        committed = true

        return PreparedAudio(
            wavURL: wavURL,
            peaksURL: peaksURL,
            durationSeconds: Double(converted.totalFrames) / 16000.0
        )
    }

    private func commit(_ temporary: URL, to destination: URL) throws {
        if FileManager.default.fileExists(atPath: destination.path) {
            _ = try FileManager.default.replaceItemAt(
                destination, withItemAt: temporary)
        } else {
            try FileManager.default.moveItem(at: temporary, to: destination)
        }
    }

    private func convert(
        source: URL,
        destination: URL
    ) throws -> (peaks: [Float], totalFrames: Int64) {
        let input: AVAudioFile
        do {
            input = try AVAudioFile(forReading: source)
        } catch {
            throw MilkTranscribeError.audioDecodeFailed("無法開啟 \(source.lastPathComponent)：\(error.localizedDescription)")
        }
        let inFormat = input.processingFormat

        guard
            let outFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
            let converter = AVAudioConverter(from: inFormat, to: outFormat)
        else {
            throw MilkTranscribeError.audioDecodeFailed("無法建立 16kHz mono 轉換器（來源格式 \(inFormat)）")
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
            forWriting: destination, settings: writeSettings,
            commonFormat: .pcmFormatFloat32, interleaved: false)

        guard
            let inBuffer = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: 65536),
            let outBuffer = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: 65536)
        else {
            throw MilkTranscribeError.audioDecodeFailed("緩衝區配置失敗")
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
                throw MilkTranscribeError.audioDecodeFailed(convertError.localizedDescription)
            }
            if let readError = readErrorBox.error {
                throw MilkTranscribeError.audioDecodeFailed(readError.localizedDescription)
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
        return (peaks, totalFrames)
    }
}
