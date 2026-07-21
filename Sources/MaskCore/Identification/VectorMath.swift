import Foundation

public enum VectorMath {

    public static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Double = 0
        var normA: Double = 0
        var normB: Double = 0
        for i in 0..<a.count {
            dot += Double(a[i]) * Double(b[i])
            normA += Double(a[i]) * Double(a[i])
            normB += Double(b[i]) * Double(b[i])
        }
        let denominator = (normA.squareRoot() * normB.squareRoot())
        return denominator > 0 ? dot / denominator : 0
    }

    public static func normalize(_ vector: [Float]) -> [Float] {
        let norm = vector.reduce(into: 0.0) { $0 += Double($1) * Double($1) }.squareRoot()
        guard norm > 0 else { return vector }
        return vector.map { Float(Double($0) / norm) }
    }

    /// 權重平均後 L2 normalize（權重通常是音長或品質）。
    public static func weightedMean(_ items: [(vector: [Float], weight: Double)]) -> [Float] {
        guard let dims = items.first?.vector.count, dims > 0 else { return [] }
        var sum = [Double](repeating: 0, count: dims)
        for (vector, weight) in items {
            guard vector.count == dims else { continue }
            for i in 0..<dims {
                sum[i] += Double(vector[i]) * weight
            }
        }
        return normalize(sum.map(Float.init))
    }

    /// 歐氏距離平方（KMeans 用）。
    static func squaredDistance(_ a: [Float], _ b: [Float]) -> Double {
        var total: Double = 0
        for i in 0..<min(a.count, b.count) {
            let diff = Double(a[i]) - Double(b[i])
            total += diff * diff
        }
        return total
    }
}
