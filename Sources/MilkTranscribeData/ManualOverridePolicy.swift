import Foundation

/// 重跑流程遇到人工結果時的處置方式。
///
/// 產品原則：隱含的自動流程一律 `.preserve`；`.overwrite` 只能來自使用者明示且
/// 已在 UI 確認過的動作。因此本型別在每一層的預設值都是 `.preserve`，
/// 且缺欄位／解不出來一律視為 `.preserve`。
///
/// `rawValue` 同時是 SQLite 欄位值與 HTTP／job payload 的字面值，三者刻意共用同一組字串。
public enum ManualOverridePolicy: String, Codable, Sendable, CaseIterable, Equatable {
    /// 預設。人工結果原封保留，自動結果只填補非人工的部分。
    case preserve
    /// 破壞性。人工結果會被自動結果取代；文字層可由 lineage 還原，語者層不可還原。
    case overwrite

    /// 缺欄位／未知值一律退回安全值。讀舊 job payload 與舊 DB 列都走這裡。
    ///
    /// HTTP 層是例外：未知字串要回 400，不要靜默退回 `.preserve`，
    /// 否則打錯字的破壞性請求會變成無聲的 no-op。
    public static func lenient(_ raw: String?) -> ManualOverridePolicy {
        guard let raw else { return .preserve }
        return ManualOverridePolicy(rawValue: raw) ?? .preserve
    }
}
