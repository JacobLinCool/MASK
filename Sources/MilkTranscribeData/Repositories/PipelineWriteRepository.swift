import Foundation
import GRDB

/// 辨識 pipeline 在模型運算完成後一次提交的完整 write-set。
///
/// 所有推論、音訊讀取與人物比對都必須在 transaction 外完成；這個型別只描述
/// 可快速寫入 SQLite 的最終結果。
public struct IdentificationWriteSet: Sendable {
    public struct PreservedClusterUpdate: Sendable {
        public var clusterId: String
        public var displayLabel: String
        public var totalSeconds: Double
        public var centroid: Data
        public var dims: Int
        public var centroidModelId: String

        public init(
            clusterId: String,
            displayLabel: String,
            totalSeconds: Double,
            centroid: Data,
            dims: Int,
            centroidModelId: String
        ) {
            self.clusterId = clusterId
            self.displayLabel = displayLabel
            self.totalSeconds = totalSeconds
            self.centroid = centroid
            self.dims = dims
            self.centroidModelId = centroidModelId
        }
    }

    public struct SegmentAssignment: Sendable {
        public var segmentId: String
        public var clusterId: String

        public init(segmentId: String, clusterId: String) {
            self.segmentId = segmentId
            self.clusterId = clusterId
        }
    }

    /// A person explicitly linked to a preserved manual cluster can be moved into the
    /// current embedding space from freshly computed windows in the same identification
    /// commit. Legacy vectors are never inputs to this refresh.
    public struct PersonIdentityRefresh: Sendable {
        public var personId: String
        public var modelId: String
        public var voiceprints: [VoiceprintRecord]

        public init(
            personId: String,
            modelId: String,
            voiceprints: [VoiceprintRecord]
        ) {
            self.personId = personId
            self.modelId = modelId
            self.voiceprints = voiceprints
        }
    }

    public var embeddings: [SegmentEmbeddingRecord]
    public var preservedClusterUpdates: [PreservedClusterUpdate]
    public var newClusters: [SpeakerClusterRecord]
    public var automaticAssignments: [SegmentAssignment]
    public var personIdentityRefreshes: [PersonIdentityRefresh]

    public init(
        embeddings: [SegmentEmbeddingRecord],
        preservedClusterUpdates: [PreservedClusterUpdate],
        newClusters: [SpeakerClusterRecord],
        automaticAssignments: [SegmentAssignment],
        personIdentityRefreshes: [PersonIdentityRefresh] = []
    ) {
        self.embeddings = embeddings
        self.preservedClusterUpdates = preservedClusterUpdates
        self.newClusters = newClusters
        self.automaticAssignments = automaticAssignments
        self.personIdentityRefreshes = personIdentityRefreshes
    }
}

/// 跨 repository 的 pipeline transaction 邊界。
///
/// Repository 的細粒度 CRUD 仍供互動式 UI 使用；上游重跑與辨識 commit 則必須經過
/// 這裡，避免資料庫對讀者暴露只完成一半的 pipeline 狀態。
public struct PipelineWriteRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    /// 原子替換逐字稿並清除由舊逐字稿衍生的所有 clusters。
    ///
    /// 新 transcript 或任一 segment 寫入失敗時，舊 transcript、segments、embeddings、
    /// clusters 與 activeTranscriptId 會完整回滾。
    ///
    /// **刻意不吃 policy 參數。** 重新轉錄會整批重建 segments（全新 id），掛在舊 segments
    /// 上的人工語者指派在結構上已無對應目標，`.preserve` 在語義上無法定義；
    /// 同時 `DELETE FROM transcripts` 會 cascade 掉整棵 text_artifacts 樹，
    /// 所以這條路徑本來就等同兩層同時 overwrite，而且**文字 lineage 一併銷毀**。
    public func replaceTranscriptAndResetDownstream(
        recordingId: String,
        transcript: TranscriptRecord,
        segments: [SegmentRecord]
    ) async throws {
        guard transcript.recordingId == recordingId else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("transcript.recordingId 不符")
        }
        guard segments.allSatisfy({ $0.transcriptId == transcript.id }) else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("segment.transcriptId 不符")
        }
        try ModelIdentifier.requireCurrent(transcript.modelRevision)

        try await db.writer.write { database in
            guard
                try Bool.fetchOne(
                    database,
                    sql: "SELECT EXISTS(SELECT 1 FROM recordings WHERE id = ?)",
                    arguments: [recordingId]) == true
            else {
                throw MilkTranscribeDataError.recordingNotFound(recordingId)
            }

            // 這裡的 .overwrite 會先解鎖那些幾行後就被 CASCADE 刪掉的 segments。
            // 這份冗餘是刻意接受的，換取「不變式 SQL 只有一份」；
            // 請不要把它「優化」回裸 DELETE，那就是第三份會各自漂移的複本。
            try SpeakerClusterCleanup.deleteClusters(
                database, recordingId: recordingId, policy: .overwrite)
            try database.execute(
                sql: "DELETE FROM transcripts WHERE recordingId = ?",
                arguments: [recordingId])

            try transcript.insert(database)
            for segment in segments {
                try segment.insert(database)
            }
            try ArtifactRepository.insertRootArtifact(
                database: database,
                transcript: transcript,
                segments: segments)
            try database.execute(
                sql: "UPDATE recordings SET activeTranscriptId = ?, updatedAt = ? WHERE id = ?",
                arguments: [transcript.id, Date(), recordingId])
        }
    }

    /// 原子提交完整辨識結果；若 active transcript 在推論期間改變，整份結果會被拒絕。
    ///
    /// `manualOverride` 預設 `.preserve`：所有隱含／自動流程不改一行就仍然正確，
    /// 忘記傳參數永遠倒向安全側。`.overwrite` 只能來自使用者明示且已確認的動作，
    /// 而且**語者層沒有 lineage，它是不可還原的**。
    ///
    /// `expectedActiveTranscriptId` 的 staleness 檢查兩種政策都執行：
    /// overwrite 是「覆寫人工結果」的授權，不是「覆寫別的逐字稿」的授權。
    public func commitIdentification(
        recordingId: String,
        expectedActiveTranscriptId transcriptId: String,
        writeSet: IdentificationWriteSet,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws {
        try validate(
            writeSet: writeSet, recordingId: recordingId, policy: manualOverride)

        try await db.writer.write { database in
            guard
                let recording = try Row.fetchOne(
                    database,
                    sql: "SELECT activeTranscriptId FROM recordings WHERE id = ?",
                    arguments: [recordingId])
            else {
                throw MilkTranscribeDataError.recordingNotFound(recordingId)
            }
            let activeTranscriptId: String? = recording["activeTranscriptId"]
            guard activeTranscriptId == transcriptId else {
                throw MilkTranscribeDataError.stalePipelineResult(
                    recordingId: recordingId,
                    expectedTranscriptId: transcriptId,
                    actualTranscriptId: activeTranscriptId)
            }

            guard
                try Bool.fetchOne(
                    database,
                    sql: """
                        SELECT EXISTS(
                          SELECT 1 FROM transcripts
                          WHERE id = ? AND recordingId = ?
                        )
                        """,
                    arguments: [transcriptId, recordingId]) == true
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "active transcript 不屬於指定錄音")
            }

            let expectedSegmentIds = Set(
                try String.fetchAll(
                    database,
                    sql: "SELECT id FROM segments WHERE transcriptId = ?",
                    arguments: [transcriptId]))
            let writtenSegmentIds =
                Set(writeSet.embeddings.map(\.segmentId))
                .union(writeSet.automaticAssignments.map(\.segmentId))
                .union(
                    writeSet.personIdentityRefreshes.flatMap {
                        $0.voiceprints.compactMap(\.sourceSegmentId)
                    })
            guard writtenSegmentIds.isSubset(of: expectedSegmentIds) else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "write-set 含其他 transcript 的 segment")
            }

            try database.execute(
                sql: """
                    DELETE FROM segment_embeddings
                    WHERE segmentId IN (
                      SELECT id FROM segments WHERE transcriptId = ?
                    )
                    """,
                arguments: [transcriptId])
            for embedding in writeSet.embeddings {
                try embedding.insert(database)
            }

            // 位置不可下移：overwrite 分支要先把人工標記降級成 'auto'，
            // 下面 automaticAssignments 的 auto guard 才放行。
            try SpeakerClusterCleanup.deleteClusters(
                database, recordingId: recordingId, policy: manualOverride)

            // 檢查必須在 deleteClusters **之後**：`.preserve` 的保留條件是在 commit 當下
            // 對現行資料重新評估的，而 write set 是推論開始時的快照。推論期間使用者把
            // 「唯一那句人工指定的 segment」改指派到別的 cluster，這個 cluster 就失去了
            // 全部人工痕跡而被上面刪掉；先檢查的話它還在、檢查會通過，最後由
            // assignSegmentAuto 撞 FOREIGN KEY 讓整份結果回滾成一句原始 SQLite 訊息。
            // 放在這裡才會變成說得清楚的 invalidPipelineWriteSet。
            // 「屬於其他錄音」的情形照樣擋得住——deleteClusters 只動本錄音的 cluster。
            for update in writeSet.preservedClusterUpdates {
                guard
                    try Bool.fetchOne(
                        database,
                        sql: """
                            SELECT EXISTS(
                              SELECT 1 FROM speaker_clusters
                              WHERE id = ? AND recordingId = ?
                            )
                            """,
                        arguments: [update.clusterId, recordingId]) == true
                else {
                    throw MilkTranscribeDataError.invalidPipelineWriteSet(
                        "要保留的 cluster 已不存在或屬於其他錄音")
                }
            }

            for update in writeSet.preservedClusterUpdates {
                try database.execute(
                    sql: """
                        UPDATE speaker_clusters
                        SET displayLabel = ?, totalSeconds = ?, centroid = ?, dims = ?,
                            centroidModelId = ?
                        WHERE id = ? AND recordingId = ?
                        """,
                    arguments: [
                        update.displayLabel,
                        update.totalSeconds,
                        update.centroid,
                        update.dims,
                        update.centroidModelId,
                        update.clusterId,
                        recordingId,
                    ])
            }
            for cluster in writeSet.newClusters {
                try cluster.insert(database)
            }
            // 兩種政策共用同一句 UPDATE（含 `clusterAssignedBy = 'auto'` guard），
            // 不需要任何 if：overwrite 已在上面把人工標記降級，preserve 則讓 guard
            // 自然擋下人工段落。這是本設計的關鍵，不要拆開。
            for assignment in writeSet.automaticAssignments {
                try SpeakerClusterCleanup.assignSegmentAuto(
                    database,
                    segmentId: assignment.segmentId,
                    clusterId: assignment.clusterId,
                    transcriptId: transcriptId)
            }

            for refresh in writeSet.personIdentityRefreshes {
                guard
                    try Bool.fetchOne(
                        database,
                        sql: "SELECT EXISTS(SELECT 1 FROM persons WHERE id = ?)",
                        arguments: [refresh.personId]) == true
                else {
                    throw MilkTranscribeDataError.invalidPipelineWriteSet(
                        "要刷新聲紋的人物不存在")
                }

                // A person centroid represents exactly one embedding space. Drop every
                // incompatible sample and replace samples from this recording so reruns
                // cannot accumulate stale or duplicate windows.
                try database.execute(
                    sql: "DELETE FROM voiceprints WHERE personId = ? AND modelId != ?",
                    arguments: [refresh.personId, refresh.modelId])
                try database.execute(
                    sql: """
                        DELETE FROM voiceprints
                        WHERE personId = ? AND sourceRecordingId = ?
                        """,
                    arguments: [refresh.personId, recordingId])
                for voiceprint in refresh.voiceprints {
                    try voiceprint.insert(database)
                }
                try database.execute(
                    sql: """
                        DELETE FROM voiceprints WHERE personId = :pid AND id NOT IN (
                          SELECT id FROM voiceprints WHERE personId = :pid
                          ORDER BY quality DESC, createdAt DESC LIMIT 50
                        )
                        """,
                    arguments: ["pid": refresh.personId])

                let retained = try VoiceprintRecord
                    .filter(
                        Column("personId") == refresh.personId
                            && Column("modelId") == refresh.modelId)
                    .fetchAll(database)
                let centroid = try weightedCentroid(retained)
                try database.execute(
                    sql: """
                        UPDATE persons
                        SET centroid = ?, dims = ?, centroidModelId = ?,
                            voiceprintCount = ?
                        WHERE id = ?
                        """,
                    arguments: [
                        EmbeddingCodec.encode(centroid),
                        centroid.count,
                        refresh.modelId,
                        retained.count,
                        refresh.personId,
                    ])
            }
        }
    }

    private func validate(
        writeSet: IdentificationWriteSet,
        recordingId: String,
        policy: ManualOverridePolicy
    ) throws {
        // overwrite 已把所有 cluster 刪光，保留式 UPDATE 會靜默更新 0 列，
        // 刷新人物聲紋也失去依據（它的輸入是被保留的人工 cluster）。
        // 這種「看起來成功、其實沒發生」的路徑正是這次要消滅的東西，寧可明確拒絕。
        if policy == .overwrite {
            guard writeSet.preservedClusterUpdates.isEmpty,
                writeSet.personIdentityRefreshes.isEmpty
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "overwrite 模式不得保留 cluster 或刷新人物聲紋")
            }
        }

        let embeddingModelIds = Set(writeSet.embeddings.map(\.modelId))
        let centroidModelIds = Set(
            writeSet.preservedClusterUpdates.map(\.centroidModelId)
                + writeSet.newClusters.compactMap(\.centroidModelId))
        let refreshModelIds = Set(
            writeSet.personIdentityRefreshes.map(\.modelId))
        let modelIds = embeddingModelIds
            .union(centroidModelIds)
            .union(refreshModelIds)
        guard modelIds.count <= 1 else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        for modelId in modelIds {
            try ModelIdentifier.requireCurrent(modelId)
        }
        guard writeSet.embeddings.allSatisfy({
            $0.dims > 0
                && $0.embedding.count == $0.dims * MemoryLayout<Float>.size
        }) else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("embedding 維度不符")
        }
        guard writeSet.preservedClusterUpdates.allSatisfy({
            $0.dims > 0 && $0.centroid.count == $0.dims * MemoryLayout<Float>.size
        }) else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("保留 cluster 的 centroid 維度不符")
        }
        guard writeSet.newClusters.allSatisfy({
            $0.recordingId == recordingId
                && $0.centroid != nil
                && ($0.dims ?? 0) > 0
                && $0.centroidModelId != nil
                && $0.centroid?.count == ($0.dims ?? 0) * MemoryLayout<Float>.size
        }) else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("新 cluster 的錄音或 centroid 無效")
        }

        let validClusterIds =
            Set(writeSet.preservedClusterUpdates.map(\.clusterId))
            .union(writeSet.newClusters.map(\.id))
        guard writeSet.automaticAssignments.allSatisfy({
            validClusterIds.contains($0.clusterId)
        }) else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("segment 指派到 write-set 外的 cluster")
        }

        let refreshPersonIds = writeSet.personIdentityRefreshes.map(\.personId)
        guard Set(refreshPersonIds).count == refreshPersonIds.count else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("同一人物有重複的 identity refresh")
        }
        let embeddingSegmentIds = writeSet.embeddings.map(\.segmentId)
        guard Set(embeddingSegmentIds).count == embeddingSegmentIds.count else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet("同一 segment 有重複的 embedding")
        }
        let embeddingBySegmentId = Dictionary(
            uniqueKeysWithValues:
                writeSet.embeddings.map { ($0.segmentId, $0) })
        guard writeSet.personIdentityRefreshes.allSatisfy({ refresh in
            !refresh.voiceprints.isEmpty
                && refresh.voiceprints.allSatisfy { voiceprint in
                    guard
                        voiceprint.personId == refresh.personId,
                        voiceprint.modelId == refresh.modelId,
                        voiceprint.sourceRecordingId == recordingId,
                        voiceprint.dims > 0,
                        voiceprint.embedding.count
                            == voiceprint.dims * MemoryLayout<Float>.size,
                        let sourceSegmentId = voiceprint.sourceSegmentId,
                        let embedding = embeddingBySegmentId[sourceSegmentId]
                    else {
                        return false
                    }
                    return embedding.embedding == voiceprint.embedding
                        && embedding.dims == voiceprint.dims
                        && embedding.modelId == voiceprint.modelId
                }
        }) else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet(
                "person identity refresh 必須來自本次的新模型 embeddings")
        }
    }

    // MARK: - 人工痕跡

    /// 一段錄音上「使用者親手做過的事」的計數。
    ///
    /// 破壞性確認對話框必須講真話——沒有這些數字，UI 只能寫「可能會遺失一些東西」，
    /// 那樣的確認框沒有意義。
    public struct ManualFootprint: Sendable, Equatable {
        /// 人工編修過的句子（以目前啟用的文字版本為準）。
        public var editedSegmentCount: Int
        /// 人工搬過語者的句子。
        public var manualSpeakerSegmentCount: Int
        /// `assignmentMethod = 'manual'` 的 cluster（人工指派人物，或人工確認「不是任何人」）。
        public var manualClusterCount: Int
        /// 人工改過名字的 cluster。
        public var renamedClusterCount: Int

        public init(
            editedSegmentCount: Int = 0,
            manualSpeakerSegmentCount: Int = 0,
            manualClusterCount: Int = 0,
            renamedClusterCount: Int = 0
        ) {
            self.editedSegmentCount = editedSegmentCount
            self.manualSpeakerSegmentCount = manualSpeakerSegmentCount
            self.manualClusterCount = manualClusterCount
            self.renamedClusterCount = renamedClusterCount
        }

        public var hasTextEdits: Bool { editedSegmentCount > 0 }

        public var hasSpeakerEdits: Bool {
            manualSpeakerSegmentCount > 0 || manualClusterCount > 0
                || renamedClusterCount > 0
        }
    }

    /// 這段錄音上的人工痕跡計數。
    ///
    /// 放在這個型別而不是 `StatsRepository` 的唯一理由：它必須與
    /// `SpeakerClusterCleanup.deleteClusters(policy: .preserve)` 的保留條件
    /// 共用同一組謂詞，兩者一起改才不會讓對話框說謊。
    public func manualFootprint(recordingId: String) async throws -> ManualFootprint {
        try await db.reader.read { database in
            let editedSegmentCount =
                try Int.fetchOne(
                    database,
                    sql: """
                        SELECT COUNT(*) FROM artifact_segments a
                        JOIN transcripts t ON t.activeArtifactId = a.artifactId
                        JOIN recordings r ON r.activeTranscriptId = t.id
                        WHERE r.id = ? AND a.isHumanEdited = 1
                        """,
                    arguments: [recordingId]) ?? 0
            let manualSpeakerSegmentCount =
                try Int.fetchOne(
                    database,
                    sql: """
                        SELECT COUNT(*) FROM segments s
                        JOIN transcripts t ON t.id = s.transcriptId
                        JOIN recordings r ON r.activeTranscriptId = t.id
                        WHERE r.id = ? AND s.clusterAssignedBy = 'manual'
                        """,
                    arguments: [recordingId]) ?? 0
            let clusterRow = try Row.fetchOne(
                database,
                sql: """
                    SELECT
                      COALESCE(SUM(CASE WHEN assignmentMethod = 'manual' THEN 1 ELSE 0 END), 0)
                        AS manualCount,
                      COALESCE(SUM(CASE WHEN displayLabelOverride IS NOT NULL THEN 1 ELSE 0 END), 0)
                        AS renamedCount
                    FROM speaker_clusters WHERE recordingId = ?
                    """,
                arguments: [recordingId])
            return ManualFootprint(
                editedSegmentCount: editedSegmentCount,
                manualSpeakerSegmentCount: manualSpeakerSegmentCount,
                manualClusterCount: clusterRow?["manualCount"] ?? 0,
                renamedClusterCount: clusterRow?["renamedCount"] ?? 0)
        }
    }

    /// Computes a normalized quality-weighted centroid without ever combining model
    /// spaces. The caller has already filtered records to one immutable model id.
    private func weightedCentroid(
        _ records: [VoiceprintRecord]
    ) throws -> [Float] {
        guard let dimensions = records.first?.dims,
            dimensions > 0,
            records.allSatisfy({ $0.dims == dimensions })
        else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet(
                "人物聲紋維度不一致")
        }

        var sum = [Double](repeating: 0, count: dimensions)
        var totalWeight = 0.0
        for record in records {
            guard let vector = EmbeddingCodec.decode(
                record.embedding,
                dims: dimensions
            ), vector.allSatisfy(\.isFinite)
            else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "人物聲紋內容無效")
            }
            let weight = max(record.quality, 0.1)
            guard weight.isFinite else {
                throw MilkTranscribeDataError.invalidPipelineWriteSet(
                    "人物聲紋品質無效")
            }
            totalWeight += weight
            for index in vector.indices {
                sum[index] += Double(vector[index]) * weight
            }
        }
        guard totalWeight > 0 else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet(
                "人物聲紋權重無效")
        }

        let mean = sum.map { $0 / totalWeight }
        let norm = mean.reduce(0) { $0 + $1 * $1 }.squareRoot()
        guard norm.isFinite, norm > 0 else {
            throw MilkTranscribeDataError.invalidPipelineWriteSet(
                "人物 centroid 無法正規化")
        }
        return mean.map { Float($0 / norm) }
    }
}
