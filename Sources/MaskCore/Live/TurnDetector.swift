import Foundation

/// Turn 邊界偵測狀態機（純邏輯、可單元測試）。
/// 時序採 pipecat 官方參數：VAD 停頓 ~600ms 觸發 SmartTurn 語意判斷；
/// incomplete 則繼續等、每多 400ms 靜音重判；累積 2.5s 硬切；判斷中使用者開口則作廢。
public struct TurnDetector: Sendable {

    public struct Config: Sendable {
        /// 連續多少 ms 語音機率 ≥ startProbability 開 turn
        public var startMs: Double = 64
        public var startProbability: Float = 0.5
        /// 低於此機率視為靜音
        public var silenceProbability: Float = 0.35
        /// 靜音多久後第一次跑 SmartTurn
        public var endpointCheckMs: Double = 600
        /// incomplete 後每多多少靜音重跑
        public var endpointRecheckMs: Double = 400
        /// 靜音累積上限（強制收 turn）
        public var hardSilenceMs: Double = 2500
        /// turn 長度上限（防止永不收尾）
        public var maxTurnSeconds: Double = 120

        public init() {}
    }

    public enum Action: Sendable, Equatable {
        case none
        /// 開新 turn（呼叫端要把 pre-roll 塞進 turn buffer）
        case startTurn
        /// 請對 turn 尾端 ≤8 秒跑 SmartTurn，之後回報 endpointResult(...)
        case requestEndpointCheck
        case closeTurn(reason: CloseReason)
    }

    public enum CloseReason: String, Sendable {
        case endpointDetected
        case hardSilence
        case maxDuration
    }

    private enum State: Sendable, Equatable {
        case listening
        case inTurn
    }

    public let config: Config
    private var state: State = .listening
    private var speechRunMs: Double = 0
    private var silenceRunMs: Double = 0
    private var turnElapsedSeconds: Double = 0
    private var checkPending = false
    private var lastCheckAtSilenceMs: Double = -1

    public var isInTurn: Bool { state == .inTurn }
    public var currentSilenceMs: Double { silenceRunMs }

    public init(config: Config = Config()) {
        self.config = config
    }

    /// 每個 VAD hop（例如 32ms）呼叫一次。
    public mutating func process(speechProbability: Float, hopMs: Double) -> Action {
        switch state {
        case .listening:
            if speechProbability >= config.startProbability {
                speechRunMs += hopMs
                if speechRunMs >= config.startMs {
                    state = .inTurn
                    speechRunMs = 0
                    silenceRunMs = 0
                    turnElapsedSeconds = 0
                    checkPending = false
                    lastCheckAtSilenceMs = -1
                    return .startTurn
                }
            } else {
                speechRunMs = 0
            }
            return .none

        case .inTurn:
            turnElapsedSeconds += hopMs / 1000

            if turnElapsedSeconds >= config.maxTurnSeconds {
                return close(reason: .maxDuration)
            }

            if speechProbability >= config.startProbability {
                // 使用者（繼續）說話：靜音歸零、進行中的判斷作廢
                silenceRunMs = 0
                checkPending = false
                lastCheckAtSilenceMs = -1
                return .none
            }
            if speechProbability >= config.silenceProbability {
                return .none  // 模糊區間：不累積也不歸零
            }

            silenceRunMs += hopMs
            if silenceRunMs >= config.hardSilenceMs {
                return close(reason: .hardSilence)
            }
            if !checkPending {
                let dueForFirst =
                    lastCheckAtSilenceMs < 0 && silenceRunMs >= config.endpointCheckMs
                let dueForRecheck =
                    lastCheckAtSilenceMs >= 0
                    && silenceRunMs - lastCheckAtSilenceMs >= config.endpointRecheckMs
                if dueForFirst || dueForRecheck {
                    checkPending = true
                    lastCheckAtSilenceMs = silenceRunMs
                    return .requestEndpointCheck
                }
            }
            return .none
        }
    }

    /// SmartTurn 判斷結果回報。isComplete＝turn 已結束。
    public mutating func endpointResult(isComplete: Bool) -> Action {
        guard state == .inTurn, checkPending else { return .none }
        checkPending = false
        if isComplete {
            return close(reason: .endpointDetected)
        }
        return .none
    }

    private mutating func close(reason: CloseReason) -> Action {
        state = .listening
        speechRunMs = 0
        silenceRunMs = 0
        turnElapsedSeconds = 0
        checkPending = false
        lastCheckAtSilenceMs = -1
        return .closeTurn(reason: reason)
    }
}
