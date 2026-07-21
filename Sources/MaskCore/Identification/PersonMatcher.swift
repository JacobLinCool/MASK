import Foundation

/// cluster centroid ↔ 已知人物 voiceprint centroid 的比對。
public enum PersonMatcher {

    public struct Thresholds: Sendable {
        /// cosine ≥ auto 且與第二名差距 ≥ margin → 自動指派
        public var auto: Double
        public var margin: Double
        /// cosine ≥ suggest → 顯示「可能是 X？」待確認
        public var suggest: Double

        /// suggest 預設 0.50：實測同一支麥克風的「不同」語者 cosine 約 0.48，
        /// 0.45 會產生誤建議（2026-07 訪談語料校準）。
        public init(auto: Double = 0.62, margin: Double = 0.08, suggest: Double = 0.50) {
            self.auto = auto
            self.margin = margin
            self.suggest = suggest
        }

        /// live 模式單 turn 噪音較大，門檻提高。
        public static let live = Thresholds(auto: 0.66, margin: 0.08, suggest: 0.50)
    }

    public struct Candidate: Sendable {
        public var personId: String
        public var centroid: [Float]

        public init(personId: String, centroid: [Float]) {
            self.personId = personId
            self.centroid = centroid
        }
    }

    public enum Result: Sendable, Equatable {
        case auto(personId: String, score: Double)
        case suggested(personId: String, score: Double)
        case none
    }

    public static func match(
        centroid: [Float],
        candidates: [Candidate],
        thresholds: Thresholds = Thresholds()
    ) -> Result {
        guard !centroid.isEmpty, !candidates.isEmpty else { return .none }
        let scored = candidates
            .map { (id: $0.personId, score: VectorMath.cosine(centroid, $0.centroid)) }
            .sorted { $0.score > $1.score }
        let top = scored[0]
        let runnerUp = scored.count > 1 ? scored[1].score : -1

        if top.score >= thresholds.auto, top.score - runnerUp >= thresholds.margin {
            return .auto(personId: top.id, score: top.score)
        }
        if top.score >= thresholds.suggest {
            return .suggested(personId: top.id, score: top.score)
        }
        return .none
    }
}
