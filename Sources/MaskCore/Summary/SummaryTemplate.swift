import Foundation

/// 摘要模板＝prompt 預設集。
public enum SummaryTemplate: String, Sendable, CaseIterable, Codable, Identifiable {
    case meetingMinutes = "meeting_minutes"
    case tldr
    case perSpeaker = "per_speaker"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .meetingMinutes: return String(localized: "會議紀錄")
        case .tldr: return String(localized: "重點摘要")
        case .perSpeaker: return String(localized: "每人觀點")
        }
    }

    public var detail: String {
        switch self {
        case .meetingMinutes:
            return String(localized: "決議、行動項目（含負責人）、待辦與下次議題")
        case .tldr:
            return String(localized: "三句話總結＋重點條列")
        case .perSpeaker:
            return String(localized: "每位發言者的立場、主要論點與提問")
        }
    }

    /// reduce 階段（最終輸出）的指示。
    public var reduceInstructions: String {
        switch self {
        case .meetingMinutes:
            return """
                你是專業的會議記錄員。根據提供的會議內容筆記，輸出正體中文（台灣用語）的會議紀錄，Markdown 格式：
                ## 摘要（2–3 句）
                ## 討論重點（條列，每點一句）
                ## 決議（有明確結論的事項；沒有就寫「無」）
                ## 行動項目（格式「- [ ] 事項——負責人」，從發言內容推斷負責人名字；不確定就標「未定」）
                ## 待釐清／下次議題
                只根據筆記內容，不得虛構。
                """
        case .tldr:
            return """
                你是精煉的摘要寫手。根據提供的內容筆記，輸出正體中文（台灣用語）摘要，Markdown 格式：
                先用三句話總結整段錄音（不加標題），接著「## 重點」條列 5–8 點，每點一句話。
                只根據筆記內容，不得虛構。
                """
        case .perSpeaker:
            return """
                你是對話分析師。根據提供的內容筆記（每段都標了發言者），輸出正體中文（台灣用語）分析，Markdown 格式：
                每位發言者一節「## 名字」，底下條列：主要立場或角色、提出的重點論述、提出的問題或疑慮。
                只根據筆記內容，不得虛構；發言太少的人可以合併簡短帶過。
                """
        }
    }

    /// map 階段（逐段濃縮）的指示——所有模板共用，保留語者與時間資訊。
    static let mapInstructions = """
        你是逐字稿濃縮員。把使用者提供的一段逐字稿濃縮成筆記（正體中文），要求：
        - 保留誰說了什麼：每個要點以「名字：」開頭
        - 保留具體的數字、名稱、決定與行動事項
        - 保留段落開頭的時間標記
        - 條列輸出，總長不超過原文三分之一
        不得加入逐字稿以外的內容。
        """
}
