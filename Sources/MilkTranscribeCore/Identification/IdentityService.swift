import Foundation
import MilkTranscribeData

/// 人物身分操作：人工指派 cluster、voiceprint 回寫、centroid 重算、合併、建議重評。
public struct IdentityService: Sendable {
    // internal：EmbeddingSpace.swift 的 extension 也要用
    let persons: PersonRepository
    let speakers: SpeakerRepository
    let recordings: RecordingRepository
    let collections: CollectionRepository
    let settings: SettingsRepository

    public init(_ database: AppDatabase) {
        self.persons = PersonRepository(database)
        self.speakers = SpeakerRepository(database)
        self.recordings = RecordingRepository(database)
        self.collections = CollectionRepository(database)
        self.settings = SettingsRepository(database)
    }

    public func thresholds() async -> PersonMatcher.Thresholds {
        let auto =
            (try? await settings.double(
                SettingsRepository.Key.identifyAutoThreshold, default: 0.62)) ?? 0.62
        let suggest =
            (try? await settings.double(
                SettingsRepository.Key.identifySuggestThreshold, default: 0.50)) ?? 0.50
        return PersonMatcher.Thresholds(auto: auto, margin: 0.08, suggest: suggest)
    }

    /// 人工把 cluster 指派給人物（personId），或用 newPersonName 建新人物。
    /// 回寫 voiceprints 並重算 centroid；之後重評同錄音其他 suggested cluster。
    @discardableResult
    public func assign(
        clusterId: String, personId: String?, newPersonName: String?
    ) async throws -> String {
        guard let cluster = try await speakers.fetchCluster(id: clusterId) else {
            throw MilkTranscribeError.jobNotFound("cluster \(clusterId)")
        }

        let targetPersonId: String
        if let personId {
            targetPersonId = personId
        } else if let newPersonName, !newPersonName.isEmpty {
            let person = PersonRecord(
                name: newPersonName, colorHex: try await nextPersonColor())
            try await persons.insert(person)
            targetPersonId = person.id
        } else {
            throw MilkTranscribeError.jobNotFound("需要 personId 或 newPersonName")
        }

        // 使用者親手指派：必須能改掉先前的人工指派，否則「改錯了想改回來」會靜默失效。
        try await speakers.updateAssignment(
            clusterId: clusterId,
            personId: targetPersonId,
            method: .manual,
            confidence: nil,
            manualOverride: .overwrite)
        if let modelId = try await addVoiceprints(
            from: cluster, personId: targetPersonId)
        {
            try await recomputeCentroid(
                personId: targetPersonId, modelId: modelId)
        }
        try await reevaluateSuggestions(
            recordingId: cluster.recordingId, excluding: clusterId)
        return targetPersonId
    }

    /// 下一個人物配色（palette 中用量最少者）。
    public func nextPersonColor() async throws -> String {
        let existing = try await persons.list(includeArchived: true).map(\.colorHex)
        return PersonColorPalette.next(existing: existing)
    }

    /// 補配色：把還沒有 colorHex 的人物依 palette 補上（舊資料遷移；冪等）。
    public func ensurePersonColors() async throws {
        let all = try await persons.list(includeArchived: true)
        var existing = all.map(\.colorHex)
        for var person in all where person.colorHex == nil {
            person.colorHex = PersonColorPalette.next(existing: existing)
            existing.append(person.colorHex)
            try await persons.updateProfile(
                id: person.id,
                name: person.name,
                colorHex: person.colorHex)
        }
    }

    /// 解除指派（回到未知）。
    ///
    /// 寫成 `method: .manual` 而不是 `nil` 是刻意的：「人工確認過這個 cluster 不是任何人」
    /// 本身就是必須被記住的人工決定。寫 `nil` 會讓下次重跑辨識又把人自動指派回去，
    /// 使用者的否決被靜默忘記。
    public func unassign(clusterId: String) async throws {
        try await speakers.updateAssignment(
            clusterId: clusterId,
            personId: nil,
            method: .manual,
            confidence: nil,
            manualOverride: .overwrite)
    }

    /// 從 cluster 挑至多 5 個「最長且最靠近 centroid」的視窗 embedding 寫入 voiceprints。
    func addVoiceprints(
        from cluster: SpeakerClusterRecord, personId: String
    ) async throws -> String? {
        let rows = try await speakers.embeddingRows(clusterId: cluster.id)
        guard !rows.isEmpty else { return nil }
        guard let modelId = cluster.centroidModelId,
            Set(rows.map(\.modelId)) == [modelId]
        else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        try ModelIdentifier.requireCurrent(modelId)
        let centroid = cluster.centroid.flatMap {
            EmbeddingCodec.decode($0, dims: cluster.dims ?? 256)
        }
        let ranked = rows.sorted { lhs, rhs in
            guard let centroid,
                let lhsVector = EmbeddingCodec.decode(lhs.embedding, dims: lhs.dims),
                let rhsVector = EmbeddingCodec.decode(rhs.embedding, dims: rhs.dims)
            else { return lhs.windowSeconds > rhs.windowSeconds }
            let lhsScore = VectorMath.cosine(lhsVector, centroid) + lhs.windowSeconds / 20
            let rhsScore = VectorMath.cosine(rhsVector, centroid) + rhs.windowSeconds / 20
            return lhsScore > rhsScore
        }
        let selected = ranked.prefix(5).map { row in
            VoiceprintRecord(
                personId: personId,
                embedding: row.embedding,
                dims: row.dims,
                modelId: row.modelId,
                sourceSegmentId: row.segmentId,
                sourceRecordingId: cluster.recordingId,
                quality: row.windowSeconds
            )
        }
        try await persons.addVoiceprints(Array(selected))
        return modelId
    }

    /// person centroid 只由同一個 embedding space 的 voiceprints 加權計算。
    public func recomputeCentroid(
        personId: String, modelId: String
    ) async throws {
        try ModelIdentifier.requireCurrent(modelId)
        let prints = try await persons.voiceprints(
            personId: personId, modelId: modelId)
        guard !prints.isEmpty else {
            try await persons.setCentroid(
                personId: personId, centroid: nil, dims: nil, modelId: nil)
            return
        }
        let items = prints.compactMap { print -> (vector: [Float], weight: Double)? in
            guard let vector = EmbeddingCodec.decode(print.embedding, dims: print.dims) else {
                return nil
            }
            return (vector, max(print.quality, 0.1))
        }
        let centroid = VectorMath.weightedMean(items)
        try await persons.setCentroid(
            personId: personId,
            centroid: EmbeddingCodec.encode(centroid),
            dims: centroid.count,
            modelId: modelId)
    }

    /// 確認一位後，同錄音其餘 suggested／未知 cluster 用最新 centroid 重比對。
    public func reevaluateSuggestions(recordingId: String, excluding: String? = nil) async throws {
        guard let recording = try await recordings.fetch(id: recordingId) else { return }
        let candidates = try await matchCandidates(collectionId: recording.collectionId)
        guard !candidates.isEmpty else { return }
        let thresholds = await thresholds()

        for cluster in try await speakers.clusters(recordingId: recordingId) {
            guard cluster.id != excluding,
                cluster.assignmentMethod != .manual,
                let centroidData = cluster.centroid,
                let centroid = EmbeddingCodec.decode(centroidData, dims: cluster.dims ?? 256),
                let modelId = cluster.centroidModelId
            else { continue }
            switch PersonMatcher.match(
                centroid: centroid, modelId: modelId,
                candidates: candidates, thresholds: thresholds)
            {
            // 三處都是自動比對的結果（隱含流程）：一律 .preserve，讓 SQL guard 擋住
            // 已經是 manual 的 cluster。
            case .auto(let personId, let score):
                try await speakers.updateAssignment(
                    clusterId: cluster.id, personId: personId, method: .auto,
                    confidence: score, manualOverride: .preserve)
            case .suggested(let personId, let score):
                try await speakers.updateAssignment(
                    clusterId: cluster.id, personId: personId, method: .suggested,
                    confidence: score, manualOverride: .preserve)
            case .none:
                if cluster.personId != nil {
                    try await speakers.updateAssignment(
                        clusterId: cluster.id, personId: nil, method: nil,
                        confidence: nil, manualOverride: .preserve)
                }
            }
        }
    }

    /// 合併人物並重算 target centroid。
    public func mergePersons(from sourceId: String, into targetId: String) async throws {
        guard let source = try await persons.fetch(id: sourceId),
            let target = try await persons.fetch(id: targetId)
        else {
            throw MilkTranscribeError.notFound("person")
        }
        let targetCurrent =
            target.centroidModelId.flatMap {
                $0 == ModelIdentifier.legacy ? nil : $0
            }
        let sourceCurrent =
            source.centroidModelId.flatMap {
                $0 == ModelIdentifier.legacy ? nil : $0
            }
        let retainedModelId = targetCurrent ?? sourceCurrent
        try await persons.merge(
            from: sourceId, into: targetId,
            retainingModelId: retainedModelId)
        if let retainedModelId {
            try await recomputeCentroid(
                personId: targetId, modelId: retainedModelId)
        } else {
            try await persons.setCentroid(
                personId: targetId, centroid: nil, dims: nil, modelId: nil)
        }
    }

    /// 比對候選。場景（collection）＝衍生成員（曾在場景錄音中被確認的人）∪ 預先加入者；
    /// 場景還沒有任何成員（第一段錄音）→ fallback 全部人物，之後場景自動收斂。
    /// 無場景 → 全部未封存人物。皆需有 centroid。
    public func matchCandidates(collectionId: String?) async throws -> [PersonMatcher.Candidate] {
        let pool: [PersonRecord]
        if let collectionId {
            let derived = try await persons.appearing(inCollection: collectionId)
            let preAdded = try await persons.members(ofCollection: collectionId)
            var seen = Set<String>()
            var combined: [PersonRecord] = []
            for person in derived + preAdded where seen.insert(person.id).inserted {
                combined.append(person)
            }
            pool = combined.isEmpty ? try await persons.list() : combined
        } else {
            pool = try await persons.list()
        }
        return pool.compactMap { person in
            guard let data = person.centroid,
                let vector = EmbeddingCodec.decode(data, dims: person.dims ?? 256),
                let modelId = person.centroidModelId,
                modelId != ModelIdentifier.legacy,
                ModelIdentifier.isValid(modelId)
            else { return nil }
            return PersonMatcher.Candidate(
                personId: person.id, centroid: vector, modelId: modelId)
        }
    }
}
