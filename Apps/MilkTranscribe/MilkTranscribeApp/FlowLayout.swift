import SwiftUI

/// 左對齊、自動換行的流式排版：子視圖取自然寬度；自然寬超過容器時改以容器寬
/// 重新量測與放置（讓過長的 chip 內部截斷／換行，而不是溢出版面被剪掉）。
/// 橫向與縱向間隔一致。用於詞彙表／成員之類的 chip 牆。
struct FlowLayout: Layout {
    var spacing: CGFloat = 8

    /// 自然寬超過 `maxWidth` 時用受限寬度重新量測。量測與放置必須走同一套，
    /// 否則 sizeThatFits 與 placeSubviews 的行高會對不上。回報的寬度另外夾在
    /// `maxWidth` 內：子視圖若無視提案（如 .fixedSize），行寬記帳才不會被撐爆。
    private func fittedSize(
        for subview: LayoutSubview, maxWidth: CGFloat
    ) -> (size: CGSize, proposal: ProposedViewSize) {
        var size = subview.sizeThatFits(.unspecified)
        guard size.width > maxWidth else { return (size, ProposedViewSize(size)) }
        let constrained = ProposedViewSize(width: maxWidth, height: nil)
        size = subview.sizeThatFits(constrained)
        size.width = min(size.width, maxWidth)
        return (size, constrained)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout Void) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var widest: CGFloat = 0

        for subview in subviews {
            let (size, _) = fittedSize(for: subview, maxWidth: maxWidth)
            if x > 0, x + size.width > maxWidth {
                y += rowHeight + spacing
                x = 0
                rowHeight = 0
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
            widest = max(widest, x - spacing)
        }
        return CGSize(width: maxWidth.isFinite ? maxWidth : widest, height: y + rowHeight)
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout Void
    ) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0

        for subview in subviews {
            let (size, sizeProposal) = fittedSize(for: subview, maxWidth: bounds.width)
            if x > bounds.minX, x + size.width > bounds.maxX {
                y += rowHeight + spacing
                x = bounds.minX
                rowHeight = 0
            }
            subview.place(
                at: CGPoint(x: x, y: y), anchor: .topLeading, proposal: sizeProposal)
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}
