import Foundation

/// 資料層自身的驗證錯誤（不依賴上層的 MilkTranscribeError）。
public enum MilkTranscribeDataError: Error, LocalizedError, Equatable {
    case invalidTiming(start: Double, end: Double)
    case invalidModelIdentifier(String)
    case inconsistentModelIdentifiers
    case recordingNotFound(String)
    case artifactNotFound(String)
    case invalidPipelineWriteSet(String)
    case stalePipelineResult(recordingId: String, expectedTranscriptId: String, actualTranscriptId: String?)
    /// 處理期間使用者編修了逐字稿：run 開跑時的 active artifact 已不是現在的。
    /// 這次結果不自動套用，但 step 產出的 artifact 全部留在 lineage 裡供手動選用。
    case staleActiveArtifact(
        transcriptId: String, expectedArtifactId: String, actualArtifactId: String?)
    case defaultCollectionImmutable
    /// 人工指派語者時，segment 不存在或 cluster 屬於另一段錄音（呼叫端可修正的輸入問題）。
    case segmentClusterMismatch(segmentId: String, clusterId: String?)

    public var errorDescription: String? {
        switch self {
        case .invalidTiming(let start, let end):
            return String(
                localized: "片段時間無效：結束（\(end)）必須大於開始（\(start)）")
        case .invalidModelIdentifier(let value):
            return String(localized: "模型識別碼必須是 repository@immutable-revision：\(value)")
        case .inconsistentModelIdentifiers:
            return String(localized: "不可混用不同模型產生的向量")
        case .recordingNotFound(let id):
            return String(localized: "找不到錄音：\(id)")
        case .artifactNotFound(let id):
            return String(localized: "找不到文字版本：\(id)")
        case .invalidPipelineWriteSet(let reason):
            return String(localized: "pipeline 寫入內容無效：\(reason)")
        case .stalePipelineResult(let recordingId, let expected, let actual):
            return String(
                localized:
                    "錄音 \(recordingId) 的 active transcript 已從 \(expected) 變成 \(actual ?? "nil")，拒絕寫入過期結果"
            )
        case .staleActiveArtifact(let transcriptId, let expected, let actual):
            return String(
                localized:
                    "逐字稿 \(transcriptId) 的目前版本已從 \(expected) 變成 \(actual ?? "nil")，這次處理結果未自動套用"
            )
        case .defaultCollectionImmutable:
            return String(localized: "預設場景不可刪除")
        case .segmentClusterMismatch(let segmentId, let clusterId):
            return String(
                localized:
                    "找不到片段 \(segmentId)，或語者 \(clusterId ?? "nil") 不屬於同一段錄音")
        }
    }
}
