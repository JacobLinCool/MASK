import Foundation

/// 高維 embedding → 低維座標的確定性 PCA（聲紋空間視覺化用）。
///
/// Power iteration ＋ deflation 取前 k 個主成分——d=256、幾百點時毫秒級，
/// 純 Swift 無外部依賴；固定種子起始向量，同輸入必得同輸出（可測試、UI 不跳動）。
public enum PCAProjector {

    public struct Projection: Sendable {
        /// n × k 座標（依輸入順序）
        public var coordinates: [[Double]]
        /// 各主成分解釋的變異比例（遞減）
        public var varianceExplained: [Double]
    }

    public static func project(_ vectors: [[Float]], components k: Int = 3) -> Projection {
        let n = vectors.count
        guard n > 0, let d = vectors.first?.count, d > 0 else {
            return Projection(coordinates: [], varianceExplained: [])
        }
        let k = min(k, d)

        // 置中（Double 累加避免精度流失）
        var mean = [Double](repeating: 0, count: d)
        for vector in vectors {
            for i in 0..<d { mean[i] += Double(vector[i]) }
        }
        for i in 0..<d { mean[i] /= Double(n) }
        let centered = vectors.map { vector in
            (0..<d).map { Double(vector[$0]) - mean[$0] }
        }

        // 共變異數矩陣 C = XᵀX / n（對稱，只算上三角再鏡射）
        var covariance = [Double](repeating: 0, count: d * d)
        for row in centered {
            for i in 0..<d {
                let ri = row[i]
                if ri == 0 { continue }
                for j in i..<d {
                    covariance[i * d + j] += ri * row[j]
                }
            }
        }
        for i in 0..<d {
            for j in i..<d {
                let value = covariance[i * d + j] / Double(n)
                covariance[i * d + j] = value
                covariance[j * d + i] = value
            }
        }
        let totalVariance = (0..<d).reduce(0.0) { $0 + covariance[$1 * d + $1] }

        // Power iteration ＋ deflation
        var rng = SeededGenerator(seed: 0x9CA5)
        var componentVectors: [[Double]] = []
        var eigenvalues: [Double] = []
        for _ in 0..<k {
            var v = (0..<d).map { _ in
                Double(rng.next() % 2_000_000) / 1_000_000 - 1.0
            }
            normalize(&v)
            for _ in 0..<200 {
                var w = multiply(covariance, v, d: d)
                let norm = magnitude(w)
                if norm < 1e-12 { break }  // 已無變異（rank 不足）
                for i in 0..<d { w[i] /= norm }
                let convergence = abs(dot(w, v))
                v = w
                if convergence > 1 - 1e-10 { break }
            }
            let cv = multiply(covariance, v, d: d)
            let eigenvalue = max(dot(v, cv), 0)
            eigenvalues.append(eigenvalue)
            componentVectors.append(v)
            // deflate: C -= λ v vᵀ
            for i in 0..<d {
                let vi = eigenvalue * v[i]
                if vi == 0 { continue }
                for j in 0..<d {
                    covariance[i * d + j] -= vi * v[j]
                }
            }
        }

        let coordinates = centered.map { row in
            componentVectors.map { dot(row, $0) }
        }
        let varianceExplained = eigenvalues.map {
            totalVariance > 0 ? $0 / totalVariance : 0
        }
        return Projection(coordinates: coordinates, varianceExplained: varianceExplained)
    }

    // MARK: - 小工具

    private static func multiply(_ matrix: [Double], _ vector: [Double], d: Int) -> [Double] {
        var result = [Double](repeating: 0, count: d)
        for i in 0..<d {
            var sum = 0.0
            let base = i * d
            for j in 0..<d { sum += matrix[base + j] * vector[j] }
            result[i] = sum
        }
        return result
    }

    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var sum = 0.0
        for i in a.indices { sum += a[i] * b[i] }
        return sum
    }

    private static func magnitude(_ v: [Double]) -> Double {
        dot(v, v).squareRoot()
    }

    private static func normalize(_ v: inout [Double]) {
        let norm = magnitude(v)
        guard norm > 0 else { return }
        for i in v.indices { v[i] /= norm }
    }

    /// 固定種子的 LCG，讓 power iteration 起點可重現。
    private struct SeededGenerator {
        private var state: UInt64

        init(seed: UInt64) {
            state = seed
        }

        mutating func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 16
        }
    }
}
