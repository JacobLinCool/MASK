import Foundation
import GRDB

/// 語者層「人工優先」不變式的**唯一** SQL 來源。
///
/// 這裡每一句 SQL 都在呼叫端已開好的 transaction 內執行（吃 `Database`，不自己開
/// writer），所以 `PipelineWriteRepository` 的原子性不受影響。
/// 產品路徑一律經過這裡；`SpeakerRepository` 上的同名方法只是薄包裝。
///
/// 動到這個檔案 = 動到「人工結果永遠贏過自動結果」的定義，改之前先讀 CLAUDE.md。
enum SpeakerClusterCleanup {

    /// 依政策清除某段錄音的 speaker clusters。
    ///
    /// - `.preserve`（**所有隱含／自動流程的預設**）：帶有任一種人工痕跡的 cluster 都保留——
    ///   1. `assignmentMethod = 'manual'`（人工指派給人物，或人工確認「不是任何人」）
    ///   2. 被 `clusterAssignedBy = 'manual'` 的 segment 引用（人工搬過句子進來）
    ///   3. `displayLabelOverride` 非 null（人工改過名）
    ///   其餘 cluster 刪除，`segments.clusterId` 由 FK SET NULL 歸零。
    ///
    /// - `.overwrite`（**只能來自明示且已確認的使用者動作**）：先解除人工鎖再全部刪除。
    ///   語者層沒有 lineage，**這是不可逆的**——UI 必須先取得明確確認。
    ///
    /// 兩種政策最後都會清掉殘留的提案信心值。
    static func deleteClusters(
        _ db: Database,
        recordingId: String,
        policy: ManualOverridePolicy
    ) throws {
        switch policy {
        case .overwrite:
            // 順序不可調換：cluster 被刪除後 FK 只把 clusterId 設為 NULL，
            // clusterAssignedBy 仍留在 'manual'，後續自動指派會被 `assignSegmentAuto`
            // 的 guard 擋掉 → 這些 segment 會永遠沒有語者。先解鎖再刪。
            try db.execute(
                sql: """
                    UPDATE segments
                    SET clusterAssignedBy = 'auto',
                        suggestedClusterId = NULL,
                        suggestionConfidence = NULL
                    WHERE clusterAssignedBy = 'manual'
                      AND transcriptId IN (
                        SELECT id FROM transcripts WHERE recordingId = ?
                      )
                    """,
                arguments: [recordingId])
            try db.execute(
                sql: "DELETE FROM speaker_clusters WHERE recordingId = ?",
                arguments: [recordingId])

        case .preserve:
            // NOT EXISTS 取代原本的 NOT IN：語義等價（原式靠 `clusterId IS NOT NULL`
            // 迴避 NOT IN 的三值邏輯陷阱——少了那個條件整句會一列都刪不掉），
            // 但 NULL-safe 且吃得到 idx_segments_cluster。
            //
            // 子查詢刻意「不」限制 recordingId：任何錄音的人工段落引用到這個 cluster
            // 都要保留它。加上限制在資料乾淨時等價，但真有跨錄音引用時會把資料瑕疵
            // 升級成資料遺失。
            try db.execute(
                sql: """
                    DELETE FROM speaker_clusters
                    WHERE recordingId = ?
                      AND (assignmentMethod IS NULL OR assignmentMethod != 'manual')
                      AND displayLabelOverride IS NULL
                      AND NOT EXISTS (
                        SELECT 1 FROM segments s
                        WHERE s.clusterId = speaker_clusters.id
                          AND s.clusterAssignedBy = 'manual'
                      )
                    """,
                arguments: [recordingId])
        }
        try clearOrphanSuggestions(db, recordingId: recordingId)
    }

    /// 自動指派單一 segment 的 cluster。
    ///
    /// `AND clusterAssignedBy = 'auto'` 是「隱含流程不得覆寫人工」在 SQL 層的最後一道
    /// 防線——**任何**自動寫入都必須經過這裡。要覆寫人工，唯一合法途徑是先呼叫
    /// `deleteClusters(policy: .overwrite)` 解鎖；這條 guard 永遠不移除。
    ///
    /// `transcriptId` 傳 nil 表示不額外限制 transcript（僅供不在 pipeline
    /// transaction 內的呼叫端使用）。
    static func assignSegmentAuto(
        _ db: Database,
        segmentId: String,
        clusterId: String,
        transcriptId: String?
    ) throws {
        try db.execute(
            sql: """
                UPDATE segments SET clusterId = :clusterId
                WHERE id = :segmentId
                  AND clusterAssignedBy = 'auto'
                  AND (:transcriptId IS NULL OR transcriptId = :transcriptId)
                """,
            arguments: [
                "clusterId": clusterId,
                "segmentId": segmentId,
                "transcriptId": transcriptId,
            ])
    }

    /// cluster 被刪除後 `suggestedClusterId` 由 FK 歸零，但 `suggestionConfidence`
    /// 不會——會留下「沒有提案卻有信心值」的髒列。
    private static func clearOrphanSuggestions(
        _ db: Database, recordingId: String
    ) throws {
        try db.execute(
            sql: """
                UPDATE segments SET suggestionConfidence = NULL
                WHERE suggestedClusterId IS NULL
                  AND suggestionConfidence IS NOT NULL
                  AND transcriptId IN (
                    SELECT id FROM transcripts WHERE recordingId = ?
                  )
                """,
            arguments: [recordingId])
    }
}
