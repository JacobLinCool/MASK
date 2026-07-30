import Foundation
import MilkTranscribeData

/// Recording-level attribution, voiceprint extraction, identity matching, and
/// atomic persistence of the resulting identification write set.
struct IdentificationPipeline: Sendable {
    /// Same-recording/same-speaker centroids are typically ~0.99 while
    /// different speakers on one microphone are ~0.48.
    static let manualAbsorbThreshold = 0.8

    /// 一次送進引擎的聲紋視窗數。分批是為了讓 samples 可以中途釋放、
    /// 讓進度條在抽取期間會動，也讓取消能在批次邊界生效。
    static let embeddingBatchSize = 32

    private let engine: (any SpeakerAttributionEngine)?
    private let managedAudio: ManagedAudioStore
    private let recordings: RecordingRepository
    private let transcripts: TranscriptRepository
    private let speakers: SpeakerRepository
    private let pipelineWrites: PipelineWriteRepository
    private let identity: IdentityService
    private let lifecycle: JobLifecycle

    init(
        engine: (any SpeakerAttributionEngine)?,
        managedAudio: ManagedAudioStore,
        recordings: RecordingRepository,
        transcripts: TranscriptRepository,
        speakers: SpeakerRepository,
        pipelineWrites: PipelineWriteRepository,
        identity: IdentityService,
        lifecycle: JobLifecycle
    ) {
        self.engine = engine
        self.managedAudio = managedAudio
        self.recordings = recordings
        self.transcripts = transcripts
        self.speakers = speakers
        self.pipelineWrites = pipelineWrites
        self.identity = identity
        self.lifecycle = lifecycle
    }

    var isAvailable: Bool {
        engine != nil
    }

    func executeStandalone(
        jobId: String,
        recordingId: String,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws {
        guard let recording = try await recordings.fetch(id: recordingId),
            let transcriptId = recording.activeTranscriptId
        else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId)")
        }

        try await lifecycle.transition(
            jobId: jobId,
            to: .embedding,
            progress: 0)
        try await execute(
            jobId: jobId,
            recordingId: recordingId,
            transcriptId: transcriptId,
            embeddingRange: 0.0..<0.5,
            identifyRange: 0.5..<1.0,
            manualOverride: manualOverride)
        await lifecycle.complete(
            jobId: jobId,
            recordingId: recordingId,
            transcriptId: transcriptId)
    }

    /// MOSS labels remain on segments for audit, but the recording-level
    /// attribution produced here is the final automatic identity boundary.
    ///
    /// `manualOverride` 預設 `.preserve`。`.overwrite` 是**不可還原**的：語者層沒有
    /// lineage，cluster 被刪就是刪了（`displayLabelOverride`、`assignmentMethod = manual`、
    /// cluster→person 關係都救不回來），所以只能來自使用者明示且已在 UI 確認過的動作。
    func execute(
        jobId: String,
        recordingId: String,
        transcriptId: String,
        embeddingRange: Range<Double>,
        identifyRange: Range<Double>,
        manualOverride: ManualOverridePolicy = .preserve
    ) async throws {
        guard let engine else { return }
        guard let recording = try await recordings.fetch(id: recordingId) else {
            throw MilkTranscribeError.jobNotFound("錄音 \(recordingId)")
        }
        let wavURL = try managedAudio.resolve(AudioRef(recordingId: recordingId))
        let segments = try await transcripts.segments(transcriptId: transcriptId)
        guard !segments.isEmpty else { return }

        let embeddingSpan =
            embeddingRange.upperBound - embeddingRange.lowerBound
        let attributionUpperBound =
            embeddingRange.lowerBound + embeddingSpan * 0.75
        let lifecycle = self.lifecycle
        let evidenceSegments = segments.map {
            SpeakerEvidenceSegment(
                id: $0.id,
                start: $0.startTime,
                end: $0.endTime,
                chunkIndex: $0.chunkIndex,
                localSpeakerLabel: $0.localSpeakerLabel)
        }
        let attribution = try await engine.attribute(
            audioURL: wavURL,
            segments: evidenceSegments,
            progress: { completed, total in
                let fraction = Double(completed) / Double(max(total, 1))
                let overall =
                    embeddingRange.lowerBound
                    + (attributionUpperBound - embeddingRange.lowerBound)
                    * fraction
                Task {
                    await lifecycle.reportProgress(
                        jobId: jobId,
                        fraction: overall,
                        detail: String(
                            localized:
                                "錄音級語者歸屬 \(completed)/\(total)"))
                }
            })

        let assignments = attribution.assignments
        guard Set(assignments.map(\.segmentId)) == Set(segments.map(\.id))
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                String(localized: "無法替每段文字建立 recording identity"))
        }
        let assignedSpeakerIds = Set(assignments.map(\.speakerId))
        guard assignedSpeakerIds.allSatisfy({
            guard let centroid = attribution.speakerCentroids[$0] else {
                return false
            }
            return !centroid.isEmpty && centroid.count == engine.dimensions
        }) else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                String(localized: "speaker centroid 不完整"))
        }
        let speakerBySegmentId = Dictionary(
            uniqueKeysWithValues:
                assignments.map { ($0.segmentId, $0.speakerId) })

        // 「哪些 segment 算人工」收斂成單一集合，所有分支都問它。
        // `.overwrite` 時人工範圍是空集合 → 每一段都當成可自動指派，其餘吸收／
        // 保留／聲紋刷新的邏輯自然全部退化成 no-op，不必在每處各加一個 if。
        let manualSegmentIds: Set<String> =
            manualOverride == .overwrite
            ? []
            : Set(
                segments.lazy
                    .filter { $0.clusterAssignedBy == .manual }
                    .map(\.id))

        // Automatic windows follow the current recording-level attribution. Manually
        // moved segments are embedded separately under their explicit cluster id: they
        // never influence automatic clustering, but remain valid evidence for refreshing
        // an explicitly assigned person's legacy identity.
        let automaticSegments = segments.filter {
            !manualSegmentIds.contains($0.id)
        }
        let automaticWindows = EmbeddingWindowBuilder.build(
            segments: automaticSegments,
            speakerBySegmentId: speakerBySegmentId)
        let manualSegments = segments.filter {
            manualSegmentIds.contains($0.id) && $0.clusterId != nil
        }
        let manualClusterBySegmentId = Dictionary(
            uniqueKeysWithValues:
                manualSegments.compactMap { segment in
                    segment.clusterId.map {
                        (segment.id, "manual-cluster:\($0)")
                    }
                })
        let manualWindows = EmbeddingWindowBuilder.build(
            segments: manualSegments,
            speakerBySegmentId: manualClusterBySegmentId)
        let windows = (automaticWindows + manualWindows).sorted {
            if $0.start != $1.start { return $0.start < $1.start }
            return $0.anchorSegmentId < $1.anchorSegmentId
        }

        // 聲紋視窗分批：一次 32 個。整份錄音的 samples 不再同時全部留在記憶體裡，
        // 而且進度條在批次之間會前進（原本整段抽取期間是完全凍結的）。
        var preparedWindows: [(anchorSegmentId: String, seconds: Double)] = []
        var vectors: [[Float]] = []
        preparedWindows.reserveCapacity(windows.count)
        vectors.reserveCapacity(windows.count)

        for batchStart in stride(
            from: 0, to: windows.count, by: Self.embeddingBatchSize)
        {
            let batchEnd = min(
                batchStart + Self.embeddingBatchSize, windows.count)
            var batchWindows: [(anchorSegmentId: String, seconds: Double)] = []
            var batchSamples: [[Float]] = []
            for window in windows[batchStart..<batchEnd] {
                // `AudioSliceReader.read` 跑在 Task.detached 的同步工作裡，取消不會自動
                // 傳進去，所以每個視窗都要自己檢查一次。
                try Task.checkCancellation()
                let start = window.start
                let end = window.end
                let samples = try await Task.detached(
                    priority: .userInitiated
                ) {
                    try AudioSliceReader.read(
                        url: wavURL,
                        start: start,
                        end: end)
                }.value
                guard samples.count >= 8000 else { continue }
                batchWindows.append(
                    (
                        anchorSegmentId: window.anchorSegmentId,
                        seconds: window.seconds
                    ))
                batchSamples.append(samples)
            }

            if !batchSamples.isEmpty {
                try Task.checkCancellation()
                let batchVectors = try await engine.embeddings(for: batchSamples)
                guard batchVectors.count == batchSamples.count else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        String(localized: "批次聲紋結果數量或維度不符"))
                }
                // 這一批的 samples 到此為止，離開迴圈前就釋放。
                batchSamples = []
                preparedWindows.append(contentsOf: batchWindows)
                vectors.append(contentsOf: batchVectors)
            }

            let fraction =
                attributionUpperBound
                + (embeddingRange.upperBound - attributionUpperBound)
                * Double(batchEnd) / Double(max(windows.count, 1))
            await lifecycle.reportProgress(
                jobId: jobId,
                fraction: fraction,
                detail: String(
                    localized: "聲紋 \(batchEnd)/\(windows.count)"))
        }

        guard
            vectors.allSatisfy({
                !$0.isEmpty && $0.count == engine.dimensions
            })
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                String(localized: "批次聲紋結果數量或維度不符"))
        }
        let embeddingRecords = zip(preparedWindows, vectors).map {
            window, vector in
            SegmentEmbeddingRecord(
                segmentId: window.anchorSegmentId,
                embedding: EmbeddingCodec.encode(vector),
                dims: vector.count,
                windowSeconds: window.seconds,
                modelId: engine.modelId)
        }

        try await lifecycle.transition(
            jobId: jobId,
            to: .identifying,
            progress: identifyRange.lowerBound)

        let manuallyReferencedClusterIds = Set(
            segments.compactMap {
                manualSegmentIds.contains($0.id) ? $0.clusterId : nil
            })
        // `.overwrite` 時直接是空集合：吸收、exactManual、聲紋刷新三段會因此
        // 自然全部退化為 no-op。
        let manualClusters: [SpeakerClusterRecord] =
            manualOverride == .overwrite
            ? []
            : try await speakers.clusters(recordingId: recordingId).filter {
                $0.assignmentMethod == .manual
                    || manuallyReferencedClusterIds.contains($0.id)
                    || $0.displayLabelOverride != nil
            }
        let candidates = try await identity.matchCandidates(
            collectionId: recording.collectionId)
        let thresholds = await identity.thresholds()

        struct RefinedSpeaker {
            var id: String
            var displayLabel: String
            var segmentIds: [String]
            var totalSeconds: Double
            var centroid: [Float]
        }

        let segmentById = Dictionary(
            uniqueKeysWithValues: segments.map { ($0.id, $0) })
        var orderedSpeakerIds: [String] = []
        var seenSpeakerIds = Set<String>()
        for segment in segments.sorted(by: { $0.idx < $1.idx }) {
            if let speakerId = speakerBySegmentId[segment.id],
                seenSpeakerIds.insert(speakerId).inserted
            {
                orderedSpeakerIds.append(speakerId)
            }
        }
        let displayLabelBySpeaker = Dictionary(
            uniqueKeysWithValues:
                orderedSpeakerIds.enumerated().map {
                    (
                        $0.element,
                        String(format: "S%02d", $0.offset + 1)
                    )
                })
        let refinedSpeakers: [RefinedSpeaker] =
            orderedSpeakerIds.compactMap { speakerId in
                let segmentIds = assignments
                    .filter {
                        $0.speakerId == speakerId
                            && !manualSegmentIds.contains($0.segmentId)
                    }
                    .map(\.segmentId)
                guard !segmentIds.isEmpty,
                    let centroid =
                        attribution.speakerCentroids[speakerId],
                    let displayLabel =
                        displayLabelBySpeaker[speakerId]
                else {
                    return nil
                }
                let seconds = segmentIds.reduce(0.0) {
                    partial, segmentId in
                    guard let segment = segmentById[segmentId] else {
                        return partial
                    }
                    return partial
                        + max(0, segment.endTime - segment.startTime)
                }
                return RefinedSpeaker(
                    id: speakerId,
                    displayLabel: displayLabel,
                    segmentIds: segmentIds,
                    totalSeconds: seconds,
                    centroid: centroid)
            }

        let manualCentroids:
            [(record: SpeakerClusterRecord, vector: [Float])] =
                manualClusters.compactMap { record in
                    guard let data = record.centroid,
                        record.centroidModelId == engine.modelId,
                        let vector = EmbeddingCodec.decode(
                            data,
                            dims: record.dims ?? 256)
                    else {
                        return nil
                    }
                    return (record, vector)
                }

        // Prefer the explicit persisted segment → manual-cluster relationship. This is
        // the only safe bridge out of a legacy embedding space: no old vector is compared
        // with a new vector. We only reuse the relation when one complete current speaker
        // still belongs to exactly one preserved manual cluster and that cluster maps to
        // exactly one current speaker.
        let manualClusterById = Dictionary(
            uniqueKeysWithValues: manualClusters.map { ($0.id, $0) })
        let exactManualCandidates = refinedSpeakers.compactMap { speaker
            -> (speakerId: String, manualId: String)? in
            let oldClusterIds = Set(
                speaker.segmentIds.compactMap {
                    segmentById[$0]?.clusterId
                })
            guard oldClusterIds.count == 1,
                let manualId = oldClusterIds.first,
                manualClusterById[manualId] != nil,
                speaker.segmentIds.allSatisfy({
                    segmentById[$0]?.clusterId == manualId
                })
            else {
                return nil
            }
            return (speaker.id, manualId)
        }
        let speakersByExactManualId = Dictionary(
            grouping: exactManualCandidates,
            by: \.manualId)
        var manualIdBySpeakerId: [String: String] = [:]
        for candidate in exactManualCandidates
        where speakersByExactManualId[candidate.manualId]?.count == 1 {
            manualIdBySpeakerId[candidate.speakerId] = candidate.manualId
        }
        var usedManualIds = Set(manualIdBySpeakerId.values)

        let absorptionCandidates = refinedSpeakers.flatMap { speaker in
            manualCentroids.map { manual in
                (
                    speakerId: speaker.id,
                    manualId: manual.record.id,
                    score: VectorMath.cosine(
                        speaker.centroid,
                        manual.vector)
                )
            }
        }.filter {
            $0.score >= Self.manualAbsorbThreshold
        }.sorted {
            if $0.score != $1.score { return $0.score > $1.score }
            if $0.speakerId != $1.speakerId {
                return $0.speakerId < $1.speakerId
            }
            return $0.manualId < $1.manualId
        }
        for candidate in absorptionCandidates
        where manualIdBySpeakerId[candidate.speakerId] == nil
            && !usedManualIds.contains(candidate.manualId)
        {
            manualIdBySpeakerId[candidate.speakerId] =
                candidate.manualId
            usedManualIds.insert(candidate.manualId)
        }

        var preservedClusterUpdates: [
            IdentificationWriteSet.PreservedClusterUpdate
        ] = []
        var newClusters: [SpeakerClusterRecord] = []
        var automaticAssignments: [
            IdentificationWriteSet.SegmentAssignment
        ] = []

        for speaker in refinedSpeakers {
            if let manualId = manualIdBySpeakerId[speaker.id] {
                let manualSeconds = segments.reduce(0.0) {
                    partial, segment in
                    guard manualSegmentIds.contains(segment.id),
                        segment.clusterId == manualId
                    else {
                        return partial
                    }
                    return partial
                        + max(0, segment.endTime - segment.startTime)
                }
                preservedClusterUpdates.append(
                    .init(
                        clusterId: manualId,
                        displayLabel: speaker.displayLabel,
                        totalSeconds:
                            speaker.totalSeconds + manualSeconds,
                        centroid:
                            EmbeddingCodec.encode(speaker.centroid),
                        dims: speaker.centroid.count,
                        centroidModelId: engine.modelId))
                automaticAssignments.append(
                    contentsOf: speaker.segmentIds.map {
                        .init(
                            segmentId: $0,
                            clusterId: manualId)
                    })
                continue
            }

            let personId: String?
            let assignmentMethod:
                SpeakerClusterRecord.AssignmentMethod?
            let assignmentConfidence: Double?
            switch PersonMatcher.match(
                centroid: speaker.centroid,
                modelId: engine.modelId,
                candidates: candidates,
                thresholds: thresholds)
            {
            case .auto(let matchedPersonId, let score):
                personId = matchedPersonId
                assignmentMethod = .auto
                assignmentConfidence = score
            case .suggested(let matchedPersonId, let score):
                personId = matchedPersonId
                assignmentMethod = .suggested
                assignmentConfidence = score
            case .none:
                personId = nil
                assignmentMethod = nil
                assignmentConfidence = nil
            }

            let record = SpeakerClusterRecord(
                recordingId: recordingId,
                displayLabel: speaker.displayLabel,
                centroid: EmbeddingCodec.encode(speaker.centroid),
                dims: speaker.centroid.count,
                centroidModelId: engine.modelId,
                totalSeconds: speaker.totalSeconds,
                personId: personId,
                assignmentMethod: assignmentMethod,
                assignmentConfidence: assignmentConfidence)
            newClusters.append(record)
            automaticAssignments.append(
                contentsOf: speaker.segmentIds.map {
                    .init(
                        segmentId: $0,
                        clusterId: record.id)
                })
        }

        // Refresh only identities backed by an explicit manual person assignment. The
        // samples are freshly computed in this run and are selected solely through the
        // retained segment/cluster relation, never by comparing against legacy vectors.
        let embeddingsByAnchor = Dictionary(
            uniqueKeysWithValues:
                zip(preparedWindows, embeddingRecords).map {
                    ($0.anchorSegmentId, ($1, $0.seconds))
                })
        var refreshVoiceprintsByPersonId: [
            String: [VoiceprintRecord]
        ] = [:]
        for cluster in manualClusters.sorted(by: { $0.id < $1.id }) {
            guard cluster.assignmentMethod == .manual,
                let personId = cluster.personId
            else {
                continue
            }
            let selected = embeddingsByAnchor
                .compactMap { anchorSegmentId, value
                    -> (SegmentEmbeddingRecord, Double)? in
                    guard
                        segmentById[anchorSegmentId]?.clusterId == cluster.id
                    else {
                        return nil
                    }
                    return value
                }
                .sorted {
                    if $0.1 != $1.1 { return $0.1 > $1.1 }
                    return $0.0.segmentId < $1.0.segmentId
                }
                .prefix(5)
            refreshVoiceprintsByPersonId[personId, default: []]
                .append(
                    contentsOf: selected.map { embedding, seconds in
                        VoiceprintRecord(
                            personId: personId,
                            embedding: embedding.embedding,
                            dims: embedding.dims,
                            modelId: embedding.modelId,
                            sourceSegmentId: embedding.segmentId,
                            sourceRecordingId: recordingId,
                            quality: seconds)
                    })
        }
        let personIdentityRefreshes =
            refreshVoiceprintsByPersonId
            .sorted(by: { $0.key < $1.key })
            .compactMap { personId, voiceprints
                -> IdentificationWriteSet.PersonIdentityRefresh? in
                guard !voiceprints.isEmpty else { return nil }
                return .init(
                    personId: personId,
                    modelId: engine.modelId,
                    voiceprints: voiceprints)
            }

        try await pipelineWrites.commitIdentification(
            recordingId: recordingId,
            expectedActiveTranscriptId: transcriptId,
            writeSet: IdentificationWriteSet(
                embeddings: embeddingRecords,
                preservedClusterUpdates: preservedClusterUpdates,
                newClusters: newClusters,
                automaticAssignments: automaticAssignments,
                personIdentityRefreshes: personIdentityRefreshes),
            manualOverride: manualOverride)
        let finalClusters = try await speakers.clusters(
            recordingId: recordingId)
        await lifecycle.bus.publish(
            .progress(
                jobId: jobId,
                fraction: identifyRange.upperBound,
                detail: String(
                    localized:
                        "高精度辨識出 \(finalClusters.count) 位語者")))
    }
}
