import Foundation

/// 人物持久配色：建立人物時分配、存進 persons.colorHex，UI／API 各處一致。
/// 10 色在深淺背景都可辨識（Tableau 10 微調）；配色策略＝取目前用量最少的第一色，
/// 前 10 位人物保證不撞色。
public enum PersonColorPalette {
    public static let hexes: [String] = [
        "#4E79A7",  // 藍
        "#F28E2B",  // 橘
        "#59A14F",  // 綠
        "#E15759",  // 紅
        "#B07AA1",  // 紫
        "#76B7B2",  // 青
        "#EDC948",  // 黃
        "#FF9DA7",  // 粉
        "#9C755F",  // 棕
        "#A0CBE8",  // 淺藍
    ]

    /// 下一個建議色：palette 中目前使用次數最少者（同次數取序位靠前者）。
    public static func next(existing: [String?]) -> String {
        var counts: [String: Int] = [:]
        for hex in existing {
            guard let hex else { continue }
            counts[hex.uppercased(), default: 0] += 1
        }
        return hexes.min { lhs, rhs in
            let l = counts[lhs.uppercased()] ?? 0
            let r = counts[rhs.uppercased()] ?? 0
            if l != r { return l < r }
            return hexes.firstIndex(of: lhs)! < hexes.firstIndex(of: rhs)!
        }!
    }
}
