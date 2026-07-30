import Foundation
import Testing

@testable import MilkTranscribeCore

@Suite("TurnDetector")
struct TurnDetectorTests {

    private let hop = 32.0  // ms

    private func feed(
        _ detector: inout TurnDetector, probability: Float, ms: Double
    ) -> [TurnDetector.Action] {
        var actions: [TurnDetector.Action] = []
        var elapsed = 0.0
        while elapsed < ms {
            let action = detector.process(speechProbability: probability, hopMs: hop)
            if action != .none { actions.append(action) }
            elapsed += hop
        }
        return actions
    }

    @Test("連續語音 → startTurn；靜音 600ms → 請求 SmartTurn；complete → closeTurn")
    func happyPath() {
        var detector = TurnDetector()

        // 說話 1 秒：先 startTurn
        var actions = feed(&detector, probability: 0.9, ms: 1000)
        #expect(actions.first == .startTurn)
        #expect(detector.isInTurn)

        // 靜音 650ms：觸發一次 endpoint check
        actions = feed(&detector, probability: 0.1, ms: 650)
        #expect(actions == [.requestEndpointCheck])

        // SmartTurn 判定完成 → closeTurn
        let closeAction = detector.endpointResult(isComplete: true)
        #expect(closeAction == .closeTurn(reason: .endpointDetected))
        #expect(!detector.isInTurn)
    }

    @Test("incomplete → 每 +400ms 重判；累積 2.5 秒硬切")
    func recheckAndHardSilence() {
        var detector = TurnDetector()
        _ = feed(&detector, probability: 0.9, ms: 500)

        // 600ms 靜音 → 第一次 check，判 incomplete
        var actions = feed(&detector, probability: 0.1, ms: 640)
        #expect(actions.count == 1)
        #expect(detector.endpointResult(isComplete: false) == .none)
        #expect(detector.isInTurn)

        // 再 400ms → 重判，仍 incomplete
        actions = feed(&detector, probability: 0.1, ms: 440)
        #expect(actions == [.requestEndpointCheck])
        _ = detector.endpointResult(isComplete: false)

        // 靜音累積到 2.5s → 硬切（1040 已累積，再 1500）
        actions = feed(&detector, probability: 0.1, ms: 1500)
        #expect(actions.contains(.closeTurn(reason: .hardSilence)))
        #expect(!detector.isInTurn)
    }

    @Test("判斷等待期間使用者又開口 → 作廢、turn 繼續")
    func resumeCancelsCheck() {
        var detector = TurnDetector()
        _ = feed(&detector, probability: 0.9, ms: 500)
        let actions = feed(&detector, probability: 0.1, ms: 640)
        #expect(actions == [.requestEndpointCheck])

        // 還沒回報結果，使用者繼續說話
        _ = feed(&detector, probability: 0.9, ms: 200)
        // 遲到的判斷結果應被忽略
        #expect(detector.endpointResult(isComplete: true) == .none)
        #expect(detector.isInTurn)

        // 再次靜音仍能正常收 turn
        let again = feed(&detector, probability: 0.1, ms: 640)
        #expect(again == [.requestEndpointCheck])
        #expect(detector.endpointResult(isComplete: true) == .closeTurn(reason: .endpointDetected))
    }

    @Test("短促雜音不會開 turn")
    func noiseIgnored() {
        var detector = TurnDetector()
        // 單一 hop（32ms）的高機率不足以開 turn（需 64ms）
        var action = detector.process(speechProbability: 0.9, hopMs: hop)
        #expect(action == .none)
        action = detector.process(speechProbability: 0.1, hopMs: hop)
        #expect(action == .none)
        #expect(!detector.isInTurn)
    }

    @Test("超長 turn 到上限強制收尾")
    func maxDuration() {
        var config = TurnDetector.Config()
        config.maxTurnSeconds = 2
        var detector = TurnDetector(config: config)
        _ = feed(&detector, probability: 0.9, ms: 100)
        let actions = feed(&detector, probability: 0.9, ms: 2100)
        #expect(actions.contains(.closeTurn(reason: .maxDuration)))
    }
}
