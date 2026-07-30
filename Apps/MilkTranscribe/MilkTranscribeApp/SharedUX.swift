import SwiftUI

/// 選單列指令與錄音詳情頁播放器之間的橋：RecordingDetailView 以
/// `.focusedSceneValue(\.playback, playback)` 提供，MilkTranscribeApp 的 CommandMenu 以
/// `@FocusedValue(\.playback)` 取用——播放狀態是 per-recording 的，不進 AppModel。
struct PlaybackFocusedKey: FocusedValueKey {
    typealias Value = PlaybackModel
}

extension FocusedValues {
    var playback: PlaybackModel? {
        get { self[PlaybackFocusedKey.self] }
        set { self[PlaybackFocusedKey.self] = newValue }
    }
}
