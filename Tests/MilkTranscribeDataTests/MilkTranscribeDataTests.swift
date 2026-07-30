import Foundation
import GRDB
import Testing

@testable import MilkTranscribeData

@Suite("AppDatabase")
struct AppDatabaseTests {

    @Test("migration 建齊所有資料表")
    func migrationCreatesTables() async throws {
        let db = try AppDatabase.inMemory()
        let tables = try await db.reader.read { database in
            try String.fetchAll(
                database,
                sql: "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        }
        for expected in [
            "collections", "collection_members", "collection_vocabulary", "jobs",
            "persons", "recordings", "segment_embeddings", "segments", "settings",
            "speaker_clusters", "transcripts", "voiceprints", "text_artifacts",
            "artifact_segments", "artifact_documents", "processing_runs",
            "processing_step_runs",
        ] {
            #expect(tables.contains(expected), "缺表 \(expected)")
        }
    }

    @Test("model provenance schema is present and unused columns are removed")
    func provenanceAndCleanupSchema() async throws {
        let db = try AppDatabase.inMemory()
        let columns = try await db.reader.read { database in
            (
                segmentEmbeddings: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('segment_embeddings')"),
                voiceprints: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('voiceprints')"),
                persons: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('persons')"),
                clusters: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('speaker_clusters')"),
                recordings: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('recordings')"),
                vocabulary: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('collection_vocabulary')"),
                transcripts: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('transcripts')"),
                segments: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('segments')"),
                processingRuns: try String.fetchAll(
                    database,
                    sql: "SELECT name FROM pragma_table_info('processing_runs')")
            )
        }
        #expect(columns.segmentEmbeddings.contains("modelId"))
        #expect(columns.voiceprints.contains("modelId"))
        #expect(columns.persons.contains("centroidModelId"))
        #expect(columns.clusters.contains("centroidModelId"))
        #expect(!columns.recordings.contains("language"))
        #expect(!columns.recordings.contains("storedAudioPath"))
        #expect(!columns.recordings.contains("peaksPath"))
        #expect(!columns.vocabulary.contains("useCount"))
        #expect(columns.transcripts.contains("rootArtifactId"))
        #expect(columns.transcripts.contains("activeArtifactId"))
        #expect(!columns.transcripts.contains("postprocessChain"))
        #expect(columns.segments.contains("textCurrent"))
        #expect(columns.segments.contains("textCurrentIsEdited"))
        #expect(!columns.segments.contains("textProcessed"))
        #expect(!columns.segments.contains("textEdited"))
        // v10：run 必須自己記得「這次是保留還是覆寫人工編修」，以及開跑當下的
        // active artifact（overlay 的來源＋completeRun 的 staleness token）。
        #expect(columns.processingRuns.contains("manualOverride"))
        #expect(columns.processingRuns.contains("baseActiveArtifactId"))
    }

    @Test("v10：舊 run 落在安全預設；manualOverride 只接受兩個值")
    func manualOverrideMigrationDefaultsToPreserve() throws {
        let queue = try DatabaseQueue()
        let migrator = Migrations.migrator
        try migrator.migrate(queue, upTo: "v9-text-artifact-lineage")
        let now = Date()
        try queue.write { database in
            try database.execute(
                sql: """
                    INSERT INTO recordings
                      (id, title, sourceType, durationSeconds, createdAt, updatedAt)
                    VALUES ('r', '既有錄音', 'file', 1, ?, ?)
                    """,
                arguments: [now, now])
            try database.execute(
                sql: """
                    INSERT INTO transcripts (id, recordingId, engine, modelRevision, createdAt)
                    VALUES ('t', 'r', 'moss', 'repo/model@abc123', ?)
                    """,
                arguments: [now])
            try database.execute(
                sql: """
                    INSERT INTO text_artifacts
                      (id, transcriptId, scope, kind, label, mediaType, processorId,
                       processorRevision, contentHash, createdAt)
                    VALUES ('a', 't', 'segment_set', 'transcript', '原始轉錄',
                            'application/vnd.mask.transcript-segments+json',
                            'moss', 'repo/model@abc123', 'hash', ?)
                    """,
                arguments: [now])
            try database.execute(
                sql: """
                    INSERT INTO processing_runs
                      (id, transcriptId, sourceArtifactId, recipe, state, createdAt)
                    VALUES ('run', 't', 'a', '{}', 'done', ?)
                    """,
                arguments: [now])
        }

        try migrator.migrate(queue)

        let row = try queue.read { database in
            try Row.fetchOne(
                database,
                sql: """
                    SELECT manualOverride, baseActiveArtifactId
                    FROM processing_runs WHERE id = 'run'
                    """)
        }
        let migrated = try #require(row)
        #expect(migrated["manualOverride"] == "preserve", "舊 run 必須落在安全側")
        #expect(
            (migrated["baseActiveArtifactId"] as String?) == nil,
            "NULL 代表沒有 baseline，completeRun 的 staleness check 要跳過")

        // CHECK constraint：只有 preserve/overwrite 兩個值進得去。
        #expect(throws: (any Error).self) {
            try queue.write { database in
                try database.execute(
                    sql: """
                        INSERT INTO processing_runs
                          (id, transcriptId, sourceArtifactId, recipe, manualOverride,
                           state, createdAt)
                        VALUES ('bogus', 't', 'a', '{}', 'sometimes', 'done', ?)
                        """,
                    arguments: [Date()])
            }
        }
    }

    @Test("v9 把既有 raw、processed、edited 內容完整拆成不可變版本")
    func textArtifactMigrationPreservesEveryLayer() throws {
        let queue = try DatabaseQueue()
        let migrator = Migrations.migrator
        try migrator.migrate(queue, upTo: "v8-remove-derived-audio-paths")
        let now = Date()
        try queue.write { database in
            try database.execute(
                sql: """
                    INSERT INTO recordings
                      (id, title, sourceType, durationSeconds, createdAt, updatedAt)
                    VALUES ('r', '既有錄音', 'file', 1, ?, ?)
                    """,
                arguments: [now, now])
            try database.execute(
                sql: """
                    INSERT INTO transcripts
                      (id, recordingId, engine, modelRevision, postprocessChain, createdAt)
                    VALUES ('t', 'r', 'moss', 'repo/model@abc123',
                            '["opencc_s2twp"]', ?)
                    """,
                arguments: [now])
            try database.execute(
                sql: """
                    INSERT INTO segments
                      (id, transcriptId, idx, startTime, endTime, textRaw,
                       textProcessed, textEdited)
                    VALUES ('s', 't', 0, 0, 1, '简体', '簡體', '人工')
                    """)
        }

        try migrator.migrate(queue)
        let snapshot = try queue.read { database in
            (
                artifacts: try TextArtifactRecord
                    .filter(Column("transcriptId") == "t")
                    .fetchAll(database),
                current: try String.fetchOne(
                    database,
                    sql: "SELECT textCurrent FROM segments WHERE id = 's'"),
                active: try String.fetchOne(
                    database,
                    sql: "SELECT activeArtifactId FROM transcripts WHERE id = 't'")
            )
        }
        #expect(snapshot.artifacts.count == 3)
        #expect(Set(snapshot.artifacts.map(\.kind)) == [.transcript, .processed, .humanEdit])
        #expect(snapshot.current == "人工")
        #expect(snapshot.active == "t:edited")
    }

    /// charCount 與 textCurrent 是同一份投影（唯一維護者是 `ArtifactRepository.activate`）。
    /// v9 物化 textCurrent 時若不一起回填，從 v8 升上來的資料庫在下一次 activate 之前
    /// 統計頁顯示的是原始轉錄的字數，畫面上卻是編修後的版本；只讀不改的舊錄音永遠不會自癒。
    @Test("v9 把 charCount 一併回填成 textCurrent 的字數")
    func textArtifactMigrationBackfillsCharCount() throws {
        let queue = try DatabaseQueue()
        let migrator = Migrations.migrator
        try migrator.migrate(queue, upTo: "v8-remove-derived-audio-paths")
        let now = Date()
        try queue.write { database in
            try database.execute(
                sql: """
                    INSERT INTO recordings
                      (id, title, sourceType, durationSeconds, createdAt, updatedAt)
                    VALUES ('r', '既有錄音', 'file', 1, ?, ?)
                    """,
                arguments: [now, now])
            try database.execute(
                sql: """
                    INSERT INTO transcripts
                      (id, recordingId, engine, modelRevision, createdAt)
                    VALUES ('t', 'r', 'moss', 'repo/model@abc123', ?)
                    """,
                arguments: [now])
            // charCount 是轉錄當下由 textRaw 算的舊值。
            try database.execute(
                sql: """
                    INSERT INTO segments
                      (id, transcriptId, idx, startTime, endTime, textRaw,
                       textEdited, charCount)
                    VALUES ('s', 't', 0, 0, 1, '我们用软件', '我們用 MLX 做軟體', 5)
                    """)
        }

        try migrator.migrate(queue)
        let row = try #require(
            try queue.read {
                try Row.fetchOne(
                    $0,
                    sql: "SELECT textCurrent, charCount FROM segments WHERE id = 's'")
            })
        let current: String = row["textCurrent"]
        let charCount: Int = row["charCount"]
        #expect(current == "我們用 MLX 做軟體")
        #expect(charCount == TranscriptTextMetrics.charCount(current))
        #expect(charCount != 5, "沒有回填的話會停在 textRaw 的舊字數")
    }

    @Test("v6 migration marks every pre-provenance vector artifact as legacy")
    func provenanceMigrationMarksExistingVectorsLegacy() throws {
        let queue = try DatabaseQueue()
        let migrator = Migrations.migrator
        try migrator.migrate(queue, upTo: "v5-manual-overrides")

        let vector = EmbeddingCodec.encode([1, 0])
        let now = Date()
        try queue.write { database in
            try database.execute(
                sql: """
                    INSERT INTO persons
                      (id, name, aliases, isSelf, centroid, dims,
                       voiceprintCount, createdAt)
                    VALUES ('person', '既有人物', '[]', 0, ?, 2, 1, ?)
                    """,
                arguments: [vector, now])
            try database.execute(
                sql: """
                    INSERT INTO recordings
                      (id, title, sourceType, durationSeconds, createdAt, updatedAt)
                    VALUES ('recording', '既有錄音', 'file', 10, ?, ?)
                    """,
                arguments: [now, now])
            try database.execute(
                sql: """
                    INSERT INTO transcripts
                      (id, recordingId, engine, modelRevision, createdAt)
                    VALUES ('transcript', 'recording', 'moss', NULL, ?)
                    """,
                arguments: [now])
            try database.execute(
                sql: """
                    INSERT INTO speaker_clusters
                      (id, recordingId, displayLabel, centroid, dims,
                       totalSeconds, personId, assignmentMethod)
                    VALUES
                      ('cluster', 'recording', 'S01', ?, 2, 10,
                       'person', 'manual')
                    """,
                arguments: [vector])
            try database.execute(
                sql: """
                    INSERT INTO segments
                      (id, transcriptId, idx, startTime, endTime, textRaw,
                       clusterId, clusterAssignedBy)
                    VALUES
                      ('segment', 'transcript', 0, 0, 10, '內容',
                       'cluster', 'auto')
                    """)
            try database.execute(
                sql: """
                    INSERT INTO segment_embeddings
                      (segmentId, embedding, dims, windowSeconds)
                    VALUES ('segment', ?, 2, 10)
                    """,
                arguments: [vector])
            try database.execute(
                sql: """
                    INSERT INTO voiceprints
                      (id, personId, embedding, dims, sourceSegmentId,
                       sourceRecordingId, quality, createdAt)
                    VALUES
                      ('voiceprint', 'person', ?, 2, 'segment',
                       'recording', 10, ?)
                    """,
                arguments: [vector, now])
        }

        try migrator.migrate(queue)
        let provenance = try queue.read { database in
            (
                segment: try String.fetchOne(
                    database,
                    sql: "SELECT modelId FROM segment_embeddings WHERE segmentId = 'segment'"),
                voiceprint: try String.fetchOne(
                    database,
                    sql: "SELECT modelId FROM voiceprints WHERE id = 'voiceprint'"),
                person: try String.fetchOne(
                    database,
                    sql: "SELECT centroidModelId FROM persons WHERE id = 'person'"),
                cluster: try String.fetchOne(
                    database,
                    sql: "SELECT centroidModelId FROM speaker_clusters WHERE id = 'cluster'"),
                transcript: try String.fetchOne(
                    database,
                    sql: "SELECT modelRevision FROM transcripts WHERE id = 'transcript'")
            )
        }
        #expect(provenance.segment == ModelIdentifier.legacy)
        #expect(provenance.voiceprint == ModelIdentifier.legacy)
        #expect(provenance.person == ModelIdentifier.legacy)
        #expect(provenance.cluster == ModelIdentifier.legacy)
        #expect(provenance.transcript == ModelIdentifier.legacy)
    }

    @Test("model identifier requires an immutable revision")
    func immutableModelIdentifiers() throws {
        #expect(ModelIdentifier.isValid(ModelIdentifier.legacy))
        #expect(ModelIdentifier.isValid("OpenMOSS-Team/MOSS-Transcribe-Diarize@a1b2c3d"))
        #expect(!ModelIdentifier.isValid("OpenMOSS-Team/MOSS-Transcribe-Diarize"))
        #expect(!ModelIdentifier.isValid("OpenMOSS-Team/MOSS-Transcribe-Diarize@main"))
        #expect(!ModelIdentifier.isValid("OpenMOSS-Team/MOSS-Transcribe-Diarize@latest"))
        #expect(!ModelIdentifier.isValid(" OpenMOSS-Team/MOSS-Transcribe-Diarize@a1b2c3d"))
        #expect(!ModelIdentifier.isValid("OpenMOSS-Team/MOSS Transcribe@a1b2c3d"))
        #expect(throws: MilkTranscribeDataError.self) {
            try ModelIdentifier.requireCurrent(ModelIdentifier.legacy)
        }
    }

    @Test("repositories reject moving aliases and mixed embedding spaces")
    func repositoryModelGuards() async throws {
        let db = try AppDatabase.inMemory()
        let recording = RecordingRecord(title: "模型邊界", sourceType: .file)
        try await RecordingRepository(db).insert(recording)

        let invalidTranscript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: "OpenMOSS-Team/MOSS-Transcribe-Diarize@main")
        await #expect(throws: MilkTranscribeDataError.self) {
            try await TranscriptRepository(db).insertTranscript(
                invalidTranscript,
                segments: [])
        }
        let legacyTranscript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: ModelIdentifier.legacy)
        await #expect(throws: MilkTranscribeDataError.self) {
            try await TranscriptRepository(db).insertTranscript(
                legacyTranscript,
                segments: [])
        }

        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: "OpenMOSS-Team/MOSS-Transcribe-Diarize@abc123")
        let segments = [
            SegmentRecord(
                id: "s1", transcriptId: transcript.id, idx: 0,
                startTime: 0, endTime: 1, textRaw: "一"),
            SegmentRecord(
                id: "s2", transcriptId: transcript.id, idx: 1,
                startTime: 1, endTime: 2, textRaw: "二"),
        ]
        try await TranscriptRepository(db).insertTranscript(transcript, segments: segments)
        await #expect(throws: MilkTranscribeDataError.self) {
            try await SpeakerRepository(db).replaceEmbeddings(
                transcriptId: transcript.id,
                with: [
                    SegmentEmbeddingRecord(
                        segmentId: "s1",
                        embedding: EmbeddingCodec.encode([1]),
                        dims: 1,
                        windowSeconds: 1,
                        modelId: "speaker/model@abc123"),
                    SegmentEmbeddingRecord(
                        segmentId: "s2",
                        embedding: EmbeddingCodec.encode([1]),
                        dims: 1,
                        windowSeconds: 1,
                        modelId: "speaker/model@def456"),
                ])
        }
    }

    @Test("recording / transcript / segment 寫讀 roundtrip")
    func recordRoundtrip() async throws {
        let db = try AppDatabase.inMemory()
        let recordings = RecordingRepository(db)
        let transcripts = TranscriptRepository(db)

        let recording = RecordingRecord(title: "會議", sourceType: .file, durationSeconds: 60)
        try await recordings.insert(recording)

        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: "OpenMOSS-Team/MOSS-Transcribe-Diarize@abc123")
        let segments = (0..<3).map { i in
            SegmentRecord(
                transcriptId: transcript.id, idx: i,
                startTime: Double(i), endTime: Double(i + 1),
                textRaw: "片段\(i)", charCount: 3,
                localSpeakerLabel: i % 2 == 0 ? "S01" : "S02")
        }
        try await transcripts.insertTranscript(transcript, segments: segments)

        let fetched = try await recordings.fetch(id: recording.id)
        #expect(fetched?.activeTranscriptId == transcript.id)

        let loaded = try await transcripts.segments(transcriptId: transcript.id)
        #expect(loaded.count == 3)
        #expect(loaded.map(\.idx) == [0, 1, 2])
        #expect(loaded[0].displayText == "片段0")

        // 分頁
        let page = try await transcripts.segments(transcriptId: transcript.id, offset: 1, limit: 1)
        #expect(page.count == 1)
        #expect(page[0].idx == 1)

        // cascade：刪 recording 連帶清空
        try await recordings.delete(id: recording.id)
        let after = try await transcripts.segments(transcriptId: transcript.id)
        #expect(after.isEmpty)
    }

    @Test("job 狀態流轉與 unfinished 查詢")
    func jobLifecycle() async throws {
        let db = try AppDatabase.inMemory()
        let jobs = JobRepository(db)

        let job = JobRecord(kind: .transcribeFile)
        try await jobs.insert(job)

        var unfinished = try await jobs.unfinished()
        #expect(unfinished.count == 1)

        try await jobs.updateState(id: job.id, state: .decoding, stage: "decoding", progress: 0)
        let decoding = try await jobs.fetch(id: job.id)
        #expect(decoding?.state == .decoding)
        #expect(decoding?.startedAt != nil)

        try await jobs.updateState(id: job.id, state: .done, progress: 1.0)
        let done = try await jobs.fetch(id: job.id)
        #expect(done?.state == .done)
        #expect(done?.finishedAt != nil)

        unfinished = try await jobs.unfinished()
        #expect(unfinished.isEmpty)
    }

    @Test("EmbeddingCodec roundtrip")
    func embeddingCodec() {
        let vector: [Float] = (0..<256).map { Float($0) / 256.0 }
        let data = EmbeddingCodec.encode(vector)
        #expect(data.count == 256 * 4)
        let decoded = EmbeddingCodec.decode(data, dims: 256)
        #expect(decoded == vector)
        // 維度不符 → nil
        #expect(EmbeddingCodec.decode(data, dims: 128) == nil)
    }

    @Test("外鍵約束：segment 指向不存在的 transcript 應失敗")
    func foreignKeys() async throws {
        let db = try AppDatabase.inMemory()
        await #expect(throws: Error.self) {
            try await db.writer.write { database in
                try SegmentRecord(
                    transcriptId: "no-such-transcript", idx: 0,
                    startTime: 0, endTime: 1, textRaw: "x"
                ).insert(database)
            }
        }
    }
}

@Suite("Hotword vocabulary + default scene")
struct HotwordVocabularyTests {

    @Test("ensureDefaultScene 冪等且標記 isDefault")
    func defaultScene() async throws {
        let db = try AppDatabase.inMemory()
        let collections = CollectionRepository(db)
        let first = try await collections.ensureDefaultScene()
        let second = try await collections.ensureDefaultScene()
        #expect(first.id == CollectionRecord.defaultId)
        #expect(first.isDefault)
        #expect(second.id == first.id)
        let all = try await collections.list()
        #expect(all.filter(\.isDefault).count == 1, "只能有一個預設場景")
    }

    @Test("person aliases / isSelf JSON roundtrip")
    func personAliasesRoundtrip() async throws {
        let db = try AppDatabase.inMemory()
        let persons = PersonRepository(db)
        let me = PersonRecord(
            name: "振可", aliases: ["小前", "阿前"], isSelf: true)
        try await persons.insert(me)
        let fetched = try #require(try await persons.fetch(id: me.id))
        #expect(fetched.aliases == ["小前", "阿前"])
        #expect(fetched.isSelf)
        // 預設值：一般人物 aliases 空、isSelf false
        let other = PersonRecord(name: "某人")
        try await persons.insert(other)
        let otherFetched = try #require(try await persons.fetch(id: other.id))
        #expect(otherFetched.aliases.isEmpty)
        #expect(!otherFetched.isSelf)
    }

    @Test("vocabulary 啟用集：pinned 恆在、其餘依新到舊補到上限")
    func activeSet() async throws {
        let base = Date(timeIntervalSince1970: 1_000_000)
        func term(_ name: String, pinned: Bool, ageSeconds: Double) -> CollectionVocabularyRecord {
            CollectionVocabularyRecord(
                collectionId: "s", term: name, pinned: pinned,
                addedAt: base.addingTimeInterval(ageSeconds))
        }
        // 2 pinned（舊）＋ 3 非 pinned（新到舊：n3 > n2 > n1）
        let terms = [
            term("p_old", pinned: true, ageSeconds: 0),
            term("p_old2", pinned: true, ageSeconds: 1),
            term("n1", pinned: false, ageSeconds: 10),
            term("n2", pinned: false, ageSeconds: 20),
            term("n3", pinned: false, ageSeconds: 30),
        ]
        // cap 3：2 pinned ＋ 1 最新非 pinned(n3)；n2/n1 溢出
        let split = VocabularyActiveSet.split(terms, cap: 3)
        #expect(Set(split.active.map(\.term)) == ["p_old", "p_old2", "n3"])
        #expect(Set(split.overflow.map(\.term)) == ["n2", "n1"])
        // pinned 一定在啟用集，即使 cap 比 pinned 數還小
        let tightSplit = VocabularyActiveSet.split(terms, cap: 1)
        #expect(Set(tightSplit.active.map(\.term)) == ["p_old", "p_old2"])
        #expect(tightSplit.overflow.count == 3)
    }

    @Test("VocabularyRepository add 去重、activeTerms 回傳字串")
    func repository() async throws {
        let db = try AppDatabase.inMemory()
        let collections = CollectionRepository(db)
        let vocab = VocabularyRepository(db)
        _ = try await collections.ensureDefaultScene()
        let cid = CollectionRecord.defaultId
        try await vocab.add(collectionId: cid, term: "易用性評估")
        try await vocab.add(collectionId: cid, term: "易用性評估")  // 重複
        try await vocab.add(collectionId: cid, term: "京都", pinned: true)
        let all = try await vocab.list(collectionId: cid)
        #expect(all.count == 2, "重複詞應被去重")
        let active = try await vocab.activeTerms(collectionId: cid, cap: 100)
        #expect(Set(active) == ["易用性評估", "京都"])
    }

    @Test("deleteFinished 只清除已結束的 job，保留進行中")
    func deleteFinishedJobs() async throws {
        let db = try AppDatabase.inMemory()
        let jobs = JobRepository(db)
        try await jobs.insert(JobRecord(kind: .identify, state: .done))
        try await jobs.insert(JobRecord(kind: .postprocess, state: .failed))
        try await jobs.insert(JobRecord(kind: .transcribeFile, state: .canceled))
        try await jobs.insert(JobRecord(kind: .transcribeFile, state: .transcribing))
        try await jobs.insert(JobRecord(kind: .summarize, state: .queued))

        let removed = try await jobs.deleteFinished()
        #expect(removed == 3)
        let remaining = try await jobs.list()
        #expect(Set(remaining.map(\.state)) == [.transcribing, .queued])
    }
}
