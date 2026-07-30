@preconcurrency import AVFoundation
import CoreAudio
import Foundation
import MilkTranscribeCore

/// 系統音訊擷取（Core Audio process tap，macOS 14.4+）。
/// - 全域 tap 收所有 process 的輸出混音；首次使用會跳「系統音訊錄製」授權
/// - includeMicrophone＝true 時把預設輸入裝置也放進同一個 aggregate device，
///   同一個 IO callback 內取樣層級混音（各 sub-device 開 drift compensation，長時間不飄移）
final class SystemAudioCapture: @unchecked Sendable {
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?
    private let ioQueue = DispatchQueue(label: "milk-transcribe.system-audio.io")
    private var rawContinuation: AsyncStream<[Float]>.Continuation?
    private var outputContinuation: AsyncStream<[Float]>.Continuation?
    private var convertTask: Task<Void, Never>?

    /// 回傳 16kHz mono Float 塊的串流。
    func start(includeMicrophone: Bool) throws -> AsyncStream<[Float]> {
        // 1. 建全域 tap（所有 process 的立體聲 mixdown）
        // `stereoMixdownOfProcesses` is an allow-list initializer.  An empty list taps
        // no processes and produces valid-looking, permanently silent buffers.  The
        // global initializer treats this list as exclusions, so an empty list captures
        // every process that is currently producing audio.
        let description = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        description.name = "MILK Transcribe 系統音訊"
        description.isPrivate = true
        description.muteBehavior = .unmuted
        var newTapID = AudioObjectID(kAudioObjectUnknown)
        var status = AudioHardwareCreateProcessTap(description, &newTapID)
        guard status == noErr else {
            throw MilkTranscribeError.liveSession(
                String.localizedStringWithFormat(
                    String(localized: "無法建立系統音訊擷取（%d）。請到「系統設定 → 隱私權與安全性 → 系統音訊錄製」允許 MILK Transcribe 錄製系統音訊。"),
                    status)
            )
        }
        tapID = newTapID

        // 2. aggregate device：tap（＋可選的預設麥克風），全部開 drift compensation
        var subDevices: [[String: Any]] = []
        if includeMicrophone {
            guard let micUID = Self.defaultInputDeviceUID() else {
                cleanupCoreAudio()
                throw MilkTranscribeError.liveSession(String(localized: "找不到預設麥克風裝置"))
            }
            subDevices.append([
                kAudioSubDeviceUIDKey: micUID,
                kAudioSubDeviceDriftCompensationKey: 1,
            ])
        }
        let aggregateDescription: [String: Any] = [
            kAudioAggregateDeviceNameKey: "MILK Transcribe Capture",
            kAudioAggregateDeviceUIDKey: "milk-transcribe-capture-\(UUID().uuidString)",
            kAudioAggregateDeviceIsPrivateKey: 1,
            kAudioAggregateDeviceSubDeviceListKey: subDevices,
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: description.uuid.uuidString,
                    kAudioSubTapDriftCompensationKey: 1,
                ]
            ],
            kAudioAggregateDeviceTapAutoStartKey: 1,
        ]
        var newAggregateID = AudioObjectID(kAudioObjectUnknown)
        status = AudioHardwareCreateAggregateDevice(
            aggregateDescription as CFDictionary, &newAggregateID)
        guard status == noErr else {
            cleanupCoreAudio()
            throw MilkTranscribeError.liveSession(String.localizedStringWithFormat(
                String(localized: "無法建立擷取裝置（%d）"), status))
        }
        aggregateID = newAggregateID

        let deviceRate = Self.nominalSampleRate(aggregateID) ?? 48000

        // 3. raw（裝置取樣率 mono）→ 轉 16k 的兩段串流
        let (rawStream, rawContinuation) = AsyncStream.makeStream(
            of: [Float].self, bufferingPolicy: .unbounded)
        self.rawContinuation = rawContinuation
        let (outputStream, outputContinuation) = AsyncStream.makeStream(
            of: [Float].self, bufferingPolicy: .unbounded)
        self.outputContinuation = outputContinuation

        // 4. IO callback：把所有輸入 buffer（tap＋麥克風）等權重混成 mono
        var procID: AudioDeviceIOProcID?
        status = AudioDeviceCreateIOProcIDWithBlock(&procID, aggregateID, ioQueue) {
            _, inInputData, _, _, _ in
            let bufferList = UnsafeMutableAudioBufferListPointer(
                UnsafeMutablePointer(mutating: inInputData))
            var mono: [Float] = []
            for buffer in bufferList {
                guard let data = buffer.mData else { continue }
                let channels = Int(buffer.mNumberChannels)
                guard channels > 0 else { continue }
                let sampleCount = Int(buffer.mDataByteSize) / MemoryLayout<Float>.size
                let frames = sampleCount / channels
                guard frames > 0 else { continue }
                let samples = data.assumingMemoryBound(to: Float.self)
                if mono.count < frames {
                    mono.append(contentsOf: [Float](repeating: 0, count: frames - mono.count))
                }
                for frame in 0..<frames {
                    var sum: Float = 0
                    for channel in 0..<channels {
                        sum += samples[frame * channels + channel]
                    }
                    mono[frame] += sum / Float(channels)
                }
            }
            if !mono.isEmpty {
                rawContinuation.yield(mono)
            }
        }
        guard status == noErr, let procID else {
            cleanupCoreAudio()
            throw MilkTranscribeError.liveSession(String.localizedStringWithFormat(
                String(localized: "無法建立音訊 IO（%d）"), status))
        }
        ioProcID = procID

        // 5. 消費端：裝置取樣率 → 16kHz mono（串流轉換，off IO thread）
        guard
            let inputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: deviceRate, channels: 1,
                interleaved: false),
            let outputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1,
                interleaved: false),
            let converter = AVAudioConverter(from: inputFormat, to: outputFormat)
        else {
            cleanupCoreAudio()
            throw MilkTranscribeError.liveSession(String(localized: "無法建立 16kHz 轉換器"))
        }
        let ratio = 16000.0 / deviceRate
        convertTask = Task.detached(priority: .userInitiated) {
            for await chunk in rawStream {
                guard
                    let inputBuffer = AVAudioPCMBuffer(
                        pcmFormat: inputFormat, frameCapacity: AVAudioFrameCount(chunk.count))
                else { continue }
                inputBuffer.frameLength = AVAudioFrameCount(chunk.count)
                chunk.withUnsafeBufferPointer { pointer in
                    inputBuffer.floatChannelData![0].update(
                        from: pointer.baseAddress!, count: chunk.count)
                }
                let capacity = AVAudioFrameCount(Double(chunk.count) * ratio) + 64
                guard
                    let outputBuffer = AVAudioPCMBuffer(
                        pcmFormat: outputFormat, frameCapacity: capacity)
                else { continue }
                nonisolated(unsafe) var fed = false
                var error: NSError?
                converter.convert(to: outputBuffer, error: &error) { _, statusPointer in
                    if fed {
                        statusPointer.pointee = .noDataNow
                        return nil
                    }
                    fed = true
                    statusPointer.pointee = .haveData
                    return inputBuffer
                }
                guard error == nil, outputBuffer.frameLength > 0,
                    let channel = outputBuffer.floatChannelData?[0]
                else { continue }
                outputContinuation.yield(
                    Array(
                        UnsafeBufferPointer(
                            start: channel, count: Int(outputBuffer.frameLength))))
            }
            outputContinuation.finish()
        }

        status = AudioDeviceStart(aggregateID, procID)
        guard status == noErr else {
            stop()
            throw MilkTranscribeError.liveSession(String.localizedStringWithFormat(
                String(localized: "擷取裝置啟動失敗（%d）"), status))
        }
        return outputStream
    }

    func stop() {
        if let ioProcID, aggregateID != AudioObjectID(kAudioObjectUnknown) {
            AudioDeviceStop(aggregateID, ioProcID)
            AudioDeviceDestroyIOProcID(aggregateID, ioProcID)
        }
        ioProcID = nil
        cleanupCoreAudio()
        rawContinuation?.finish()
        rawContinuation = nil
        convertTask?.cancel()
        convertTask = nil
        outputContinuation = nil
    }

    private func cleanupCoreAudio() {
        if aggregateID != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyAggregateDevice(aggregateID)
            aggregateID = AudioObjectID(kAudioObjectUnknown)
        }
        if tapID != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyProcessTap(tapID)
            tapID = AudioObjectID(kAudioObjectUnknown)
        }
    }

    // MARK: - Core Audio 屬性

    static func defaultInputDeviceUID() -> String? {
        var deviceID = AudioObjectID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        guard
            AudioObjectGetPropertyData(
                AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &deviceID)
                == noErr,
            deviceID != kAudioObjectUnknown
        else { return nil }

        var uid: CFString = "" as CFString
        var uidSize = UInt32(MemoryLayout<CFString>.size)
        var uidAddress = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        guard
            withUnsafeMutablePointer(to: &uid, { pointer in
                AudioObjectGetPropertyData(deviceID, &uidAddress, 0, nil, &uidSize, pointer)
            }) == noErr
        else { return nil }
        return uid as String
    }

    static func nominalSampleRate(_ deviceID: AudioObjectID) -> Double? {
        var rate: Double = 0
        var size = UInt32(MemoryLayout<Double>.size)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        guard
            AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, &rate) == noErr,
            rate > 0
        else { return nil }
        return rate
    }
}
