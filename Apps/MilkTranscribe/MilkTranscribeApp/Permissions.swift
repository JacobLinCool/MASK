import AVFoundation
import AppKit
import CoreAudio
import SwiftUI

/// 錄音需要的兩個 TCC 授權。App 過去只在收音失敗後丟字串，
/// 使用者無從得知是權限問題還是模型問題——這裡把狀態變成可查、可請求、可跳設定。
enum PermissionState: Equatable {
    /// 尚未探測，或探測遇到與權限無關的錯誤。
    case unknown
    case notDetermined
    case granted
    case denied

    var label: String {
        switch self {
        case .unknown: return String(localized: "未知")
        case .granted: return String(localized: "已允許")
        case .denied: return String(localized: "已拒絕")
        case .notDetermined: return String(localized: "尚未詢問")
        }
    }

    var symbol: String {
        switch self {
        case .unknown: return "circle.dotted"
        case .granted: return "checkmark.circle.fill"
        case .denied: return "xmark.circle.fill"
        case .notDetermined: return "questionmark.circle"
        }
    }

    var tint: Color {
        switch self {
        case .granted: return .green
        case .denied: return .red
        case .notDetermined, .unknown: return .secondary
        }
    }
}

@MainActor
enum Permissions {
    // MARK: 麥克風

    static var microphone: PermissionState {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return .granted
        case .notDetermined: return .notDetermined
        default: return .denied
        }
    }

    /// 只有 notDetermined 時系統才會跳出對話框；已拒絕的必須自己去系統設定改。
    static func requestMicrophone() async -> PermissionState {
        if microphone != .notDetermined { return microphone }
        _ = await AVCaptureDevice.requestAccess(for: .audio)
        return microphone
    }

    // MARK: 系統音訊（Core Audio process tap）

    /// Core Audio 沒有 system-audio capture 的 preflight API。建立 process tap
    /// 本身就是唯一可靠的探測；第一次呼叫也會觸發系統授權對話框。
    /// 這比一般 TCC 查詢重，所以只在目前 process 內快取，由 UI 的明確入口觸發。
    private static var cachedSystemAudioState: PermissionState?

    static var cachedSystemAudio: PermissionState {
        cachedSystemAudioState ?? .unknown
    }

    @discardableResult
    static func probeSystemAudio(forceRefresh: Bool = false) -> PermissionState {
        if !forceRefresh, let cachedSystemAudioState {
            return cachedSystemAudioState
        }

        let description = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        description.name = "MILK Transcribe 權限檢查"
        description.isPrivate = true

        var tapID = AudioObjectID(kAudioObjectUnknown)
        let status = AudioHardwareCreateProcessTap(description, &tapID)
        let state: PermissionState
        switch status {
        case noErr:
            AudioHardwareDestroyProcessTap(tapID)
            state = .granted
        case kAudioDevicePermissionsError:
            state = .denied
        default:
            // 裝置或 Core Audio 的其他錯誤不是權限拒絕，不能誤導使用者。
            state = .unknown
        }
        cachedSystemAudioState = state
        return state
    }

    // MARK: 系統設定捷徑

    static func openMicrophoneSettings() {
        open("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
    }

    static func openSystemAudioSettings() {
        open("x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture")
    }

    private static func open(_ string: String) {
        guard let url = URL(string: string) else { return }
        NSWorkspace.shared.open(url)
    }
}
