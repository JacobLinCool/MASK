import Foundation
import MilkTranscribeData

/// 統計字數的 MilkTranscribeCore 入口。
///
/// 規則的正本在 `MilkTranscribeData.TranscriptTextMetrics`——`segments.charCount` 是
/// `textCurrent` 的物化投影，唯一的寫入者是 `ArtifactRepository.activate`，
/// 所以規則必須由投影的維護者持有。這裡只轉呼叫，**不要**在此重寫一份：
/// 兩份實作漂開之後，使用者會看到「切個版本字數就跳掉」。
public enum TextMetrics {
    /// 統計用字數：CJK（漢字／假名／諺文）逐字計，拉丁與數字以詞計，忽略標點空白。
    public static func charCount(_ text: String) -> Int {
        TranscriptTextMetrics.charCount(text)
    }
}
