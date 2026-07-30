import Foundation

/// 即時錄音 session 對 UI／WebSocket 發布的事件。
public enum LiveEvent: Sendable {
    case stateChanged(LiveSessionState)
    /// 麥克風音量（RMS 0–1，節流後約 10Hz）
    case level(Double)
    /// 偵測到開始說話
    case turnStarted(turnId: Int, atSeconds: Double)
    /// turn 轉錄完成（segments 帶 session 絕對時間）
    case turnFinal(
        turnId: Int, segments: [MossSegment],
        personId: String?, personName: String?, confidence: Double?)
    case failed(String)
    /// stop 後存檔完成
    case saved(recordingId: String)
}

public enum LiveSessionState: String, Sendable, Codable {
    case idle
    case preparingModels = "preparing"
    case listening
    case inTurn = "speaking"
    case transcribingTurn = "transcribing"
    case finalizing
    case done
}

/// 即時錄音的音訊來源。
public enum LiveAudioSource: String, Sendable, Codable, CaseIterable, Identifiable {
    /// 只收麥克風（面對面訪談）
    case microphone
    /// 只收系統音訊（純聽線上內容）
    case system
    /// 麥克風＋系統音訊混合（線上會議：自己與遠端都收）
    case both

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .microphone: return String(localized: "麥克風")
        case .system: return String(localized: "系統音訊")
        case .both: return String(localized: "麥克風＋系統音訊")
        }
    }
}

/// 即時 session 控制介面。MilkTranscribeCore 的 LiveSessionManager 實作；server／UI 透過它操作。
public protocol LiveSessionControlling: Sendable {
    /// 啟動 session（同時只允許一個）。回傳 sessionId。
    func start(collectionId: String?, source: LiveAudioSource) async throws -> String
    /// 目前 session 的事件流（多訂閱者各自獨立）。無 active session 回 nil。
    func subscribe() async -> AsyncStream<LiveEvent>?
    /// 停止並存檔為 recording，回傳 recordingId。
    func stop() async throws -> String
    /// 放棄（不存檔）。
    func cancel() async
    var isActive: Bool { get async }
}
