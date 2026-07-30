import Foundation
import GRDB
import Testing

@testable import MilkTranscribeData

/// 語者層人工／自動混合的最小場景。
///
/// 四段話、四個 cluster——每個 cluster 恰好帶一種「人工痕跡」，
/// 所以任何一條保留條件失守都只會讓對應的那個測試變紅，看得出是哪一條。
private struct SpeakerFixture {
    let db: AppDatabase
    let recordings: RecordingRepository
    let transcripts: TranscriptRepository
    let speakers: SpeakerRepository
    let persons: PersonRepository
    let writes: PipelineWriteRepository

    let recordingId: String
    let transcriptId: String
    /// idx 0…3，順序穩定。
    let segments: [SegmentRecord]

    static let speakerModelId = "pyannote/wespeaker-voxceleb-resnet34-LM@def456"

    static func make(segmentCount: Int = 4) async throws -> SpeakerFixture {
        let db = try AppDatabase.inMemory()
        let recordings = RecordingRepository(db)
        let transcripts = TranscriptRepository(db)

        let recording = RecordingRecord(title: "會議", sourceType: .file)
        try await recordings.insert(recording)
        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: "OpenMOSS-Team/MOSS-Transcribe-Diarize@abc123")
        let segments = (0..<segmentCount).map { index in
            SegmentRecord(
                transcriptId: transcript.id,
                idx: index,
                startTime: Double(index) * 4,
                endTime: Double(index) * 4 + 4,
                textRaw: "第\(index)段")
        }
        try await transcripts.insertTranscript(transcript, segments: segments)

        return SpeakerFixture(
            db: db,
            recordings: recordings,
            transcripts: transcripts,
            speakers: SpeakerRepository(db),
            persons: PersonRepository(db),
            writes: PipelineWriteRepository(db),
            recordingId: recording.id,
            transcriptId: transcript.id,
            segments: segments)
    }

    static func vector(_ value: Float) -> Data {
        EmbeddingCodec.encode([value, 1 - value])
    }

    /// 帶合法 centroid 的 cluster（write-set 的 newClusters 需要）。
    func makeCluster(
        label: String,
        displayLabelOverride: String? = nil,
        personId: String? = nil,
        assignmentMethod: SpeakerClusterRecord.AssignmentMethod? = nil,
        value: Float = 0.5
    ) -> SpeakerClusterRecord {
        SpeakerClusterRecord(
            recordingId: recordingId,
            displayLabel: label,
            displayLabelOverride: displayLabelOverride,
            centroid: Self.vector(value),
            dims: 2,
            centroidModelId: Self.speakerModelId,
            personId: personId,
            assignmentMethod: assignmentMethod)
    }

    /// 建立一批 cluster 並把 segment 以「自動」方式掛上去。
    func seed(
        clusters: [SpeakerClusterRecord],
        autoAssignments: [(segmentIndex: Int, clusterId: String)] = []
    ) async throws {
        for cluster in clusters {
            try await speakers.insert(cluster)
        }
        for assignment in autoAssignments {
            try await speakers.assignSegmentsAuto(
                segmentIds: [segments[assignment.segmentIndex].id],
                clusterId: assignment.clusterId)
        }
    }

    func writeSet(
        newClusters: [SpeakerClusterRecord],
        assignments: [(segmentIndex: Int, clusterId: String)],
        embeddingSegmentIndexes: [Int] = []
    ) -> IdentificationWriteSet {
        IdentificationWriteSet(
            embeddings: embeddingSegmentIndexes.map { index in
                SegmentEmbeddingRecord(
                    segmentId: segments[index].id,
                    embedding: Self.vector(0.25),
                    dims: 2,
                    windowSeconds: 4,
                    modelId: Self.speakerModelId)
            },
            preservedClusterUpdates: [],
            newClusters: newClusters,
            automaticAssignments: assignments.map {
                .init(
                    segmentId: segments[$0.segmentIndex].id,
                    clusterId: $0.clusterId)
            })
    }

    func segment(_ index: Int) async throws -> SegmentRecord {
        try #require(try await transcripts.fetchSegment(id: segments[index].id))
    }

    func clusterIds() async throws -> Set<String> {
        Set(try await speakers.clusters(recordingId: recordingId).map(\.id))
    }
}

@Suite("Pipeline write transactions")
struct PipelineWriteRepositoryTests {
    private let asrModelId = "OpenMOSS-Team/MOSS-Transcribe-Diarize@abc123"
    private let speakerModelId = "pyannote/wespeaker-voxceleb-resnet34-LM@def456"

    @Test("retranscribe 任一 insert 失敗會完整保留舊 pipeline")
    func retranscribeRollsBackAsAUnit() async throws {
        let db = try AppDatabase.inMemory()
        let recordings = RecordingRepository(db)
        let transcripts = TranscriptRepository(db)
        let speakers = SpeakerRepository(db)
        let writes = PipelineWriteRepository(db)

        let recording = RecordingRecord(title: "old", sourceType: .file)
        try await recordings.insert(recording)
        let oldTranscript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: asrModelId)
        let oldSegment = SegmentRecord(
            transcriptId: oldTranscript.id,
            idx: 0,
            startTime: 0,
            endTime: 1,
            textRaw: "保留")
        try await transcripts.insertTranscript(oldTranscript, segments: [oldSegment])
        let oldCluster = SpeakerClusterRecord(
            recordingId: recording.id,
            displayLabel: "人工",
            centroidModelId: nil,
            assignmentMethod: .manual)
        try await speakers.insert(oldCluster)
        try await speakers.assignSegment(
            segmentId: oldSegment.id,
            clusterId: oldCluster.id)

        let newTranscript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: asrModelId)
        let duplicateSegmentId = UUID().uuidString
        let invalidSegments = [
            SegmentRecord(
                id: duplicateSegmentId,
                transcriptId: newTranscript.id,
                idx: 0,
                startTime: 0,
                endTime: 1,
                textRaw: "new-1"),
            SegmentRecord(
                id: duplicateSegmentId,
                transcriptId: newTranscript.id,
                idx: 1,
                startTime: 1,
                endTime: 2,
                textRaw: "new-2"),
        ]

        await #expect(throws: Error.self) {
            try await writes.replaceTranscriptAndResetDownstream(
                recordingId: recording.id,
                transcript: newTranscript,
                segments: invalidSegments)
        }

        #expect(try await recordings.fetch(id: recording.id)?.activeTranscriptId == oldTranscript.id)
        #expect(try await transcripts.fetchTranscript(id: oldTranscript.id) != nil)
        #expect(try await transcripts.fetchTranscript(id: newTranscript.id) == nil)
        #expect(try await transcripts.fetchSegment(id: oldSegment.id)?.clusterId == oldCluster.id)
        #expect(try await speakers.fetchCluster(id: oldCluster.id) != nil)
    }

    @Test("identification 中途違反 constraint 會回滾 embeddings、clusters 與 assignments")
    func identificationRollsBackAsAUnit() async throws {
        let db = try AppDatabase.inMemory()
        let recordings = RecordingRepository(db)
        let transcripts = TranscriptRepository(db)
        let speakers = SpeakerRepository(db)
        let writes = PipelineWriteRepository(db)

        let recording = RecordingRecord(title: "meeting", sourceType: .file)
        try await recordings.insert(recording)
        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: asrModelId)
        let segment = SegmentRecord(
            transcriptId: transcript.id,
            idx: 0,
            startTime: 0,
            endTime: 2,
            textRaw: "hello")
        try await transcripts.insertTranscript(transcript, segments: [segment])

        let oldVector = EmbeddingCodec.encode([Float](repeating: 0.25, count: 2))
        let oldCluster = SpeakerClusterRecord(
            recordingId: recording.id,
            displayLabel: "old",
            centroid: oldVector,
            dims: 2,
            centroidModelId: speakerModelId)
        try await speakers.insert(oldCluster)
        try await speakers.assignSegmentsAuto(
            segmentIds: [segment.id],
            clusterId: oldCluster.id)
        try await speakers.replaceEmbeddings(
            transcriptId: transcript.id,
            with: [
                SegmentEmbeddingRecord(
                    segmentId: segment.id,
                    embedding: oldVector,
                    dims: 2,
                    windowSeconds: 2,
                    modelId: speakerModelId)
            ])

        let newVector = EmbeddingCodec.encode([Float](repeating: 0.75, count: 2))
        let duplicateClusterId = UUID().uuidString
        let duplicateClusters = (0..<2).map { _ in
            SpeakerClusterRecord(
                id: duplicateClusterId,
                recordingId: recording.id,
                displayLabel: "new",
                centroid: newVector,
                dims: 2,
                centroidModelId: speakerModelId)
        }
        let writeSet = IdentificationWriteSet(
            embeddings: [
                SegmentEmbeddingRecord(
                    segmentId: segment.id,
                    embedding: newVector,
                    dims: 2,
                    windowSeconds: 2,
                    modelId: speakerModelId)
            ],
            preservedClusterUpdates: [],
            newClusters: duplicateClusters,
            automaticAssignments: [
                .init(segmentId: segment.id, clusterId: duplicateClusterId)
            ])

        await #expect(throws: Error.self) {
            try await writes.commitIdentification(
                recordingId: recording.id,
                expectedActiveTranscriptId: transcript.id,
                writeSet: writeSet)
        }

        #expect(try await speakers.fetchCluster(id: oldCluster.id) != nil)
        #expect(try await speakers.fetchCluster(id: duplicateClusterId) == nil)
        #expect(try await transcripts.fetchSegment(id: segment.id)?.clusterId == oldCluster.id)
        let restoredEmbeddings = try await speakers.embeddingRows(clusterId: oldCluster.id)
        #expect(restoredEmbeddings.count == 1)
        #expect(restoredEmbeddings[0].embedding == oldVector)
    }

    @Test("active transcript 改變時拒絕過期 identification write-set")
    func staleIdentificationIsRejected() async throws {
        let db = try AppDatabase.inMemory()
        let recordings = RecordingRepository(db)
        let transcripts = TranscriptRepository(db)
        let speakers = SpeakerRepository(db)
        let writes = PipelineWriteRepository(db)

        let recording = RecordingRecord(title: "meeting", sourceType: .file)
        try await recordings.insert(recording)
        let superseded = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: asrModelId)
        try await transcripts.insertTranscript(superseded, segments: [])
        let current = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: asrModelId)
        try await transcripts.insertTranscript(current, segments: [])

        let vector = EmbeddingCodec.encode([Float](repeating: 0.5, count: 2))
        let staleCluster = SpeakerClusterRecord(
            recordingId: recording.id,
            displayLabel: "stale",
            centroid: vector,
            dims: 2,
            centroidModelId: speakerModelId)
        let writeSet = IdentificationWriteSet(
            embeddings: [],
            preservedClusterUpdates: [],
            newClusters: [staleCluster],
            automaticAssignments: [])

        await #expect(
            throws: MilkTranscribeDataError.stalePipelineResult(
                recordingId: recording.id,
                expectedTranscriptId: superseded.id,
                actualTranscriptId: current.id)
        ) {
            try await writes.commitIdentification(
                recordingId: recording.id,
                expectedActiveTranscriptId: superseded.id,
                writeSet: writeSet)
        }

        #expect(try await speakers.fetchCluster(id: staleCluster.id) == nil)
        #expect(try await recordings.fetch(id: recording.id)?.activeTranscriptId == current.id)
    }

    @Test("identity refresh 寫入失敗時 legacy person、voiceprint 與 cluster 全部回滾")
    func identityRefreshRollsBackAsAUnit() async throws {
        let db = try AppDatabase.inMemory()
        let recordings = RecordingRepository(db)
        let transcripts = TranscriptRepository(db)
        let speakers = SpeakerRepository(db)
        let persons = PersonRepository(db)
        let writes = PipelineWriteRepository(db)

        let recording = RecordingRecord(title: "legacy", sourceType: .file)
        try await recordings.insert(recording)
        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: asrModelId)
        let segment = SegmentRecord(
            transcriptId: transcript.id,
            idx: 0,
            startTime: 0,
            endTime: 4,
            textRaw: "legacy")
        try await transcripts.insertTranscript(transcript, segments: [segment])

        let person = PersonRecord(name: "既有人物")
        try await persons.insert(person)
        let cluster = SpeakerClusterRecord(
            recordingId: recording.id,
            displayLabel: "S01",
            centroidModelId: nil,
            personId: person.id,
            assignmentMethod: .manual)
        try await speakers.insert(cluster)
        try await speakers.assignSegmentsAuto(
            segmentIds: [segment.id],
            clusterId: cluster.id)

        let legacyVector = EmbeddingCodec.encode([Float(1), 0])
        try await db.writer.write { database in
            try database.execute(
                sql: """
                    UPDATE persons
                    SET centroid = ?, dims = 2, centroidModelId = 'legacy',
                        voiceprintCount = 1
                    WHERE id = ?
                    """,
                arguments: [legacyVector, person.id])
            try database.execute(
                sql: """
                    UPDATE speaker_clusters
                    SET centroid = ?, dims = 2, centroidModelId = 'legacy'
                    WHERE id = ?
                    """,
                arguments: [legacyVector, cluster.id])
            try database.execute(
                sql: """
                    INSERT INTO segment_embeddings
                      (segmentId, embedding, dims, windowSeconds, modelId)
                    VALUES (?, ?, 2, 4, 'legacy')
                    """,
                arguments: [segment.id, legacyVector])
            try database.execute(
                sql: """
                    INSERT INTO voiceprints
                      (id, personId, embedding, dims, modelId, sourceSegmentId,
                       sourceRecordingId, quality, createdAt)
                    VALUES ('legacy-print', ?, ?, 2, 'legacy', ?, ?, 4, ?)
                    """,
                arguments: [
                    person.id,
                    legacyVector,
                    segment.id,
                    recording.id,
                    Date(),
                ])
        }

        let currentVector = EmbeddingCodec.encode([Float(0), 1])
        let duplicateVoiceprintId = UUID().uuidString
        let duplicatedRefreshRecords = (0..<2).map { _ in
            VoiceprintRecord(
                id: duplicateVoiceprintId,
                personId: person.id,
                embedding: currentVector,
                dims: 2,
                modelId: speakerModelId,
                sourceSegmentId: segment.id,
                sourceRecordingId: recording.id,
                quality: 4)
        }
        let writeSet = IdentificationWriteSet(
            embeddings: [
                SegmentEmbeddingRecord(
                    segmentId: segment.id,
                    embedding: currentVector,
                    dims: 2,
                    windowSeconds: 4,
                    modelId: speakerModelId)
            ],
            preservedClusterUpdates: [
                .init(
                    clusterId: cluster.id,
                    displayLabel: "S01",
                    totalSeconds: 4,
                    centroid: currentVector,
                    dims: 2,
                    centroidModelId: speakerModelId)
            ],
            newClusters: [],
            automaticAssignments: [
                .init(segmentId: segment.id, clusterId: cluster.id)
            ],
            personIdentityRefreshes: [
                .init(
                    personId: person.id,
                    modelId: speakerModelId,
                    voiceprints: duplicatedRefreshRecords)
            ])

        await #expect(throws: Error.self) {
            try await writes.commitIdentification(
                recordingId: recording.id,
                expectedActiveTranscriptId: transcript.id,
                writeSet: writeSet)
        }

        let restoredPerson = try #require(
            try await persons.fetch(id: person.id))
        let restoredCluster = try #require(
            try await speakers.fetchCluster(id: cluster.id))
        let restoredVoiceprints = try await persons.voiceprints(
            personId: person.id)
        let restoredEmbeddings = try await speakers.embeddingRows(
            clusterId: cluster.id)
        #expect(restoredPerson.centroidModelId == ModelIdentifier.legacy)
        #expect(restoredPerson.centroid == legacyVector)
        #expect(restoredPerson.voiceprintCount == 1)
        #expect(restoredCluster.centroidModelId == ModelIdentifier.legacy)
        #expect(restoredCluster.centroid == legacyVector)
        #expect(restoredVoiceprints.map(\.modelId) == [ModelIdentifier.legacy])
        #expect(restoredEmbeddings.map(\.modelId) == [ModelIdentifier.legacy])
    }

    // MARK: - preserve：隱含流程不得覆寫人工結果
    //
    // 以下每個測試都只放**一種**人工痕跡，這樣拿掉
    // `SpeakerClusterCleanup.deleteClusters(policy: .preserve)` 裡的任一條保留條件，
    // 只有對應那一條會變紅——合成一個測試就看不出是哪一條失守了。

    @Test("preserve：人工搬過的段落不被自動指派覆寫，自動段落照常落地")
    func preserveKeepsManualSegmentAssignment() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 2)
        let manualHome = fixture.makeCluster(label: "人工的家", value: 0.1)
        let autoHome = fixture.makeCluster(label: "S01", value: 0.9)
        try await fixture.seed(clusters: [manualHome, autoHome])
        // segment 0 由使用者親手搬進 manualHome；segment 1 維持自動。
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[0].id, clusterId: manualHome.id)
        try await fixture.speakers.assignSegmentsAuto(
            segmentIds: [fixture.segments[1].id], clusterId: autoHome.id)

        // 自動結果想把兩段一起搬到新 cluster。
        let fresh = fixture.makeCluster(label: "S02", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh],
                assignments: [(0, fresh.id), (1, fresh.id)]))

        let manualSegment = try await fixture.segment(0)
        #expect(
            manualSegment.clusterId == manualHome.id,
            "拿掉 assignSegmentAuto 的 `AND clusterAssignedBy = 'auto'` guard → 這裡會變成 fresh")
        #expect(manualSegment.clusterAssignedBy == .manual)
        let autoSegment = try await fixture.segment(1)
        #expect(autoSegment.clusterId == fresh.id, "非人工段落必須吃到自動結果")
        #expect(autoSegment.clusterAssignedBy == .auto)
    }

    @Test("preserve 保留條件 (a)：assignmentMethod = manual 的 cluster")
    func preserveKeepsManuallyAssignedCluster() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 2)
        let person = PersonRecord(name: "王小明")
        try await fixture.persons.insert(person)
        let manual = fixture.makeCluster(
            label: "S01", personId: person.id, assignmentMethod: .manual, value: 0.1)
        let pureAuto = fixture.makeCluster(label: "S02", value: 0.9)
        try await fixture.seed(
            clusters: [manual, pureAuto],
            autoAssignments: [(0, manual.id), (1, pureAuto.id)])

        let fresh = fixture.makeCluster(label: "S03", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh], assignments: [(1, fresh.id)]))

        #expect(
            try await fixture.clusterIds() == [manual.id, fresh.id],
            "assignmentMethod = 'manual' 的保留條件失守")
        #expect(try await fixture.speakers.fetchCluster(id: manual.id)?.personId == person.id)
    }

    @Test("preserve 保留條件 (b)：被人工段落引用的 cluster")
    func preserveKeepsClusterReferencedByManualSegment() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 2)
        let referenced = fixture.makeCluster(label: "S01", value: 0.1)
        let pureAuto = fixture.makeCluster(label: "S02", value: 0.9)
        try await fixture.seed(
            clusters: [referenced, pureAuto],
            autoAssignments: [(1, pureAuto.id)])
        // 這個 cluster 身上沒有任何人工旗標，唯一的人工痕跡是「有人親手把句子搬進來」。
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[0].id, clusterId: referenced.id)

        let fresh = fixture.makeCluster(label: "S03", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh], assignments: [(1, fresh.id)]))

        #expect(
            try await fixture.clusterIds() == [referenced.id, fresh.id],
            "「被 clusterAssignedBy = 'manual' 的段落引用」的保留條件失守")
        #expect(try await fixture.segment(0).clusterId == referenced.id)
    }

    /// write set 是推論開始時的快照，`.preserve` 的保留條件卻是 commit 當下對現行資料
    /// 重新評估的。推論期間使用者把「唯一那句人工指定的 segment」搬到別的 cluster，
    /// 被保留的那個 cluster 就失去全部人工痕跡而在同一個 transaction 內被刪掉。
    /// 存在性檢查若跑在刪除之前，最後會由 assignSegmentAuto 撞 FOREIGN KEY，
    /// 使用者拿到的是一句原始 SQLite 訊息而不是說得清楚的原因。
    @Test("preserve：推論期間人工痕跡被搬走 → 明確的 write-set 錯誤，不是 FK 崩潰")
    func preservedClusterLosingItsManualTraceFailsExplicitly() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 3)
        // C 的唯一人工痕跡：segment 0 被人親手搬進來（旗標本身都是 auto）。
        let preserved = fixture.makeCluster(label: "S01", value: 0.1)
        let moveTarget = fixture.makeCluster(label: "S02", value: 0.9)
        try await fixture.seed(clusters: [preserved, moveTarget])
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[0].id, clusterId: preserved.id)

        var writeSet = fixture.writeSet(newClusters: [], assignments: [(1, preserved.id)])
        writeSet.preservedClusterUpdates = [
            .init(
                clusterId: preserved.id,
                displayLabel: "S01",
                totalSeconds: 8,
                centroid: SpeakerFixture.vector(0.1),
                dims: 2,
                centroidModelId: SpeakerFixture.speakerModelId)
        ]

        // 併發的人工編修：那句話被搬到別的 cluster，C 從此沒有任何人工痕跡。
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[0].id, clusterId: moveTarget.id)

        await #expect(throws: MilkTranscribeDataError.self) {
            try await fixture.writes.commitIdentification(
                recordingId: fixture.recordingId,
                expectedActiveTranscriptId: fixture.transcriptId,
                writeSet: writeSet)
        }
        // 回滾必須完整：人工搬過去的指派原封不動。
        #expect(try await fixture.segment(0).clusterId == moveTarget.id)
        #expect(try await fixture.clusterIds().contains(moveTarget.id))
    }

    @Test("preserve 保留條件 (c)：displayLabelOverride 非 null 的 cluster")
    func preserveKeepsRenamedCluster() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 2)
        let renamed = fixture.makeCluster(
            label: "S01", displayLabelOverride: "主持人", value: 0.1)
        let pureAuto = fixture.makeCluster(label: "S02", value: 0.9)
        try await fixture.seed(
            clusters: [renamed, pureAuto],
            autoAssignments: [(0, renamed.id), (1, pureAuto.id)])

        let fresh = fixture.makeCluster(label: "S03", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh], assignments: [(1, fresh.id)]))

        #expect(
            try await fixture.clusterIds() == [renamed.id, fresh.id],
            "displayLabelOverride 的保留條件失守")
        #expect(
            try await fixture.speakers.fetchCluster(id: renamed.id)?.effectiveLabel
                == "主持人")
    }

    @Test("preserve：四類 cluster 一起提交時只有純 auto 被刪")
    func preserveKeepsEveryManualFootprintAtOnce() async throws {
        let fixture = try await SpeakerFixture.make()
        let person = PersonRecord(name: "王小明")
        try await fixture.persons.insert(person)
        let assigned = fixture.makeCluster(
            label: "S01", personId: person.id, assignmentMethod: .manual, value: 0.1)
        let renamed = fixture.makeCluster(
            label: "S02", displayLabelOverride: "主持人", value: 0.2)
        let referenced = fixture.makeCluster(label: "S03", value: 0.3)
        let pureAuto = fixture.makeCluster(label: "S04", value: 0.9)
        try await fixture.seed(
            clusters: [assigned, renamed, referenced, pureAuto],
            autoAssignments: [
                (0, assigned.id), (1, renamed.id), (3, pureAuto.id),
            ])
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[2].id, clusterId: referenced.id)

        let fresh = fixture.makeCluster(label: "S05", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh], assignments: [(3, fresh.id)]))

        #expect(
            try await fixture.clusterIds()
                == [assigned.id, renamed.id, referenced.id, fresh.id])
        #expect(try await fixture.segment(3).clusterId == fresh.id)
    }

    // MARK: - overwrite：明示且已確認的使用者動作可以覆寫

    @Test("overwrite：三類人工 cluster 全部清除，且自動指派全部落地")
    func overwriteClearsManualClustersAndLandsEveryAssignment() async throws {
        let fixture = try await SpeakerFixture.make()
        let person = PersonRecord(name: "王小明")
        try await fixture.persons.insert(person)
        let assigned = fixture.makeCluster(
            label: "S01", personId: person.id, assignmentMethod: .manual, value: 0.1)
        let renamed = fixture.makeCluster(
            label: "S02", displayLabelOverride: "主持人", value: 0.2)
        let referenced = fixture.makeCluster(label: "S03", value: 0.3)
        let pureAuto = fixture.makeCluster(label: "S04", value: 0.9)
        try await fixture.seed(
            clusters: [assigned, renamed, referenced, pureAuto],
            autoAssignments: [
                (0, assigned.id), (1, renamed.id), (3, pureAuto.id),
            ])
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[2].id, clusterId: referenced.id)

        let fresh = fixture.makeCluster(label: "S05", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh],
                assignments: [(0, fresh.id), (1, fresh.id), (2, fresh.id), (3, fresh.id)]),
            manualOverride: .overwrite)

        #expect(try await fixture.clusterIds() == [fresh.id])
        for index in 0..<4 {
            let segment = try await fixture.segment(index)
            #expect(
                segment.clusterId == fresh.id,
                """
                segment \(index) 沒有落到新 cluster。\
                overwrite 若只 DELETE cluster 而忘了先把 clusterAssignedBy 降級成 'auto'，\
                自動指派會被 auto guard 靜默擋掉、clusterId 由 FK 變成 NULL。
                """)
            #expect(segment.clusterAssignedBy == .auto)
        }
    }

    @Test("overwrite：清掉待處理的語者提案")
    func overwriteClearsPendingSuggestions() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 2)
        let current = fixture.makeCluster(label: "S01", value: 0.1)
        let suggested = fixture.makeCluster(label: "S02", value: 0.9)
        try await fixture.seed(
            clusters: [current, suggested],
            autoAssignments: [(0, current.id), (1, suggested.id)])
        try await fixture.speakers.replaceSuggestions(
            transcriptId: fixture.transcriptId,
            suggestions: [
                (segmentId: fixture.segments[0].id, clusterId: suggested.id, confidence: 0.42)
            ])
        #expect(try await fixture.segment(0).suggestedClusterId == suggested.id)

        let fresh = fixture.makeCluster(label: "S03", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh], assignments: [(0, fresh.id), (1, fresh.id)]),
            manualOverride: .overwrite)

        let segment = try await fixture.segment(0)
        #expect(segment.suggestedClusterId == nil)
        #expect(segment.suggestionConfidence == nil)
    }

    @Test("overwrite 攜帶 preservedClusterUpdates 或 personIdentityRefreshes → 直接拒絕")
    func overwriteRejectsPreservationBearingWriteSets() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 1)
        let existing = fixture.makeCluster(label: "S01", value: 0.1)
        try await fixture.seed(clusters: [existing])
        let fresh = fixture.makeCluster(label: "S02", value: 0.5)

        var withPreserved = fixture.writeSet(
            newClusters: [fresh], assignments: [(0, fresh.id)])
        withPreserved.preservedClusterUpdates = [
            .init(
                clusterId: existing.id,
                displayLabel: "S01",
                totalSeconds: 4,
                centroid: SpeakerFixture.vector(0.1),
                dims: 2,
                centroidModelId: speakerModelId)
        ]
        await #expect(
            throws: MilkTranscribeDataError.invalidPipelineWriteSet(
                "overwrite 模式不得保留 cluster 或刷新人物聲紋")
        ) {
            try await fixture.writes.commitIdentification(
                recordingId: fixture.recordingId,
                expectedActiveTranscriptId: fixture.transcriptId,
                writeSet: withPreserved,
                manualOverride: .overwrite)
        }

        let person = PersonRecord(name: "王小明")
        try await fixture.persons.insert(person)
        let embedding = SegmentEmbeddingRecord(
            segmentId: fixture.segments[0].id,
            embedding: SpeakerFixture.vector(0.25),
            dims: 2,
            windowSeconds: 4,
            modelId: speakerModelId)
        var withRefresh = fixture.writeSet(
            newClusters: [fresh], assignments: [(0, fresh.id)],
            embeddingSegmentIndexes: [0])
        withRefresh.personIdentityRefreshes = [
            .init(
                personId: person.id,
                modelId: speakerModelId,
                voiceprints: [
                    VoiceprintRecord(
                        personId: person.id,
                        embedding: embedding.embedding,
                        dims: 2,
                        modelId: speakerModelId,
                        sourceSegmentId: fixture.segments[0].id,
                        sourceRecordingId: fixture.recordingId,
                        quality: 4)
                ])
        ]
        await #expect(
            throws: MilkTranscribeDataError.invalidPipelineWriteSet(
                "overwrite 模式不得保留 cluster 或刷新人物聲紋")
        ) {
            try await fixture.writes.commitIdentification(
                recordingId: fixture.recordingId,
                expectedActiveTranscriptId: fixture.transcriptId,
                writeSet: withRefresh,
                manualOverride: .overwrite)
        }

        #expect(try await fixture.clusterIds() == [existing.id], "被拒絕的 write-set 不得留下痕跡")
    }

    @Test("overwrite 不動人物與聲紋——它只清語者層的錄音內結果")
    func overwriteLeavesPersonsAndVoiceprintsIntact() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 2)
        let person = PersonRecord(name: "王小明")
        try await fixture.persons.insert(person)
        try await fixture.persons.addVoiceprints([
            VoiceprintRecord(
                personId: person.id,
                embedding: SpeakerFixture.vector(0.3),
                dims: 2,
                modelId: speakerModelId,
                sourceSegmentId: fixture.segments[0].id,
                sourceRecordingId: fixture.recordingId,
                quality: 4)
        ])
        let manual = fixture.makeCluster(
            label: "S01", personId: person.id, assignmentMethod: .manual, value: 0.1)
        try await fixture.seed(
            clusters: [manual], autoAssignments: [(0, manual.id), (1, manual.id)])

        let fresh = fixture.makeCluster(label: "S02", value: 0.5)
        try await fixture.writes.commitIdentification(
            recordingId: fixture.recordingId,
            expectedActiveTranscriptId: fixture.transcriptId,
            writeSet: fixture.writeSet(
                newClusters: [fresh], assignments: [(0, fresh.id), (1, fresh.id)]),
            manualOverride: .overwrite)

        #expect(try await fixture.persons.fetch(id: person.id)?.name == "王小明")
        #expect(try await fixture.persons.voiceprints(personId: person.id).count == 1)
    }

    @Test("overwrite 仍然檢查 expectedActiveTranscriptId")
    func overwriteStillRejectsStaleTranscript() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 1)
        // 推論期間 active transcript 換了一份。
        let newer = TranscriptRecord(
            recordingId: fixture.recordingId,
            engine: "moss",
            modelRevision: asrModelId)
        try await fixture.transcripts.insertTranscript(newer, segments: [])

        let fresh = fixture.makeCluster(label: "S01", value: 0.5)
        await #expect(
            throws: MilkTranscribeDataError.stalePipelineResult(
                recordingId: fixture.recordingId,
                expectedTranscriptId: fixture.transcriptId,
                actualTranscriptId: newer.id)
        ) {
            try await fixture.writes.commitIdentification(
                recordingId: fixture.recordingId,
                expectedActiveTranscriptId: fixture.transcriptId,
                writeSet: fixture.writeSet(newClusters: [fresh], assignments: []),
                manualOverride: .overwrite)
        }
        #expect(
            try await fixture.clusterIds().isEmpty,
            "overwrite 是覆寫人工結果的授權，不是覆寫別份逐字稿的授權")
    }

    // MARK: - 人工痕跡統計（確認對話框的數字來源）

    @Test("manualFootprint：沒有人工痕跡時四個數字全為 0")
    func manualFootprintIsZeroWithoutManualWork() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 2)
        let auto = fixture.makeCluster(label: "S01", value: 0.5)
        try await fixture.seed(
            clusters: [auto], autoAssignments: [(0, auto.id), (1, auto.id)])

        let footprint = try await fixture.writes.manualFootprint(
            recordingId: fixture.recordingId)
        #expect(footprint == PipelineWriteRepository.ManualFootprint())
        #expect(!footprint.hasTextEdits)
        #expect(!footprint.hasSpeakerEdits)
    }

    @Test("manualFootprint：四個數字各自對應一種人工痕跡")
    func manualFootprintCountsEveryManualTrace() async throws {
        let fixture = try await SpeakerFixture.make()
        let artifacts = ArtifactRepository(fixture.db)
        let person = PersonRecord(name: "王小明")
        try await fixture.persons.insert(person)
        let assigned = fixture.makeCluster(
            label: "S01", personId: person.id, assignmentMethod: .manual, value: 0.1)
        let renamed = fixture.makeCluster(
            label: "S02", displayLabelOverride: "主持人", value: 0.2)
        let plain = fixture.makeCluster(label: "S03", value: 0.3)
        try await fixture.seed(
            clusters: [assigned, renamed, plain],
            autoAssignments: [(0, assigned.id), (1, renamed.id)])
        // 兩句人工搬過語者
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[2].id, clusterId: plain.id)
        try await fixture.speakers.assignSegment(
            segmentId: fixture.segments[3].id, clusterId: plain.id)
        // 一句人工編修過文字
        _ = try await artifacts.createHumanEdit(
            segmentId: fixture.segments[0].id, text: "我親手改的")

        let footprint = try await fixture.writes.manualFootprint(
            recordingId: fixture.recordingId)
        #expect(footprint.editedSegmentCount == 1)
        #expect(footprint.manualSpeakerSegmentCount == 2)
        #expect(footprint.manualClusterCount == 1)
        #expect(footprint.renamedClusterCount == 1)
        #expect(footprint.hasTextEdits)
        #expect(footprint.hasSpeakerEdits)
    }

    // MARK: - DATA-4

    @Test("DATA-4：跨錄音的人工語者指派必須失敗，不得靜默成功")
    func assignSegmentRejectsForeignCluster() async throws {
        let fixture = try await SpeakerFixture.make(segmentCount: 1)
        // 另一段錄音的 cluster——把它掛到本錄音的句子上會做出一筆跨錄音的髒資料。
        let otherRecording = RecordingRecord(title: "另一場", sourceType: .file)
        try await fixture.recordings.insert(otherRecording)
        let foreign = SpeakerClusterRecord(
            recordingId: otherRecording.id,
            displayLabel: "外人",
            centroidModelId: nil)
        try await fixture.speakers.insert(foreign)

        await #expect(
            throws: MilkTranscribeDataError.segmentClusterMismatch(
                segmentId: fixture.segments[0].id, clusterId: foreign.id)
        ) {
            try await fixture.speakers.assignSegment(
                segmentId: fixture.segments[0].id, clusterId: foreign.id)
        }
        #expect(try await fixture.segment(0).clusterId == nil)

        // 不存在的 segment 同樣要丟錯（影響 0 列 ≠ 成功）。
        await #expect(throws: MilkTranscribeDataError.self) {
            try await fixture.speakers.assignSegment(
                segmentId: "ghost-segment", clusterId: nil)
        }
    }
}
