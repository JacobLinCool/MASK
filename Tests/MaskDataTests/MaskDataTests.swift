import Foundation
import Testing

@testable import MaskData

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
            "speaker_clusters", "transcripts", "voiceprints",
        ] {
            #expect(tables.contains(expected), "缺表 \(expected)")
        }
    }

    @Test("recording / transcript / segment 寫讀 roundtrip")
    func recordRoundtrip() async throws {
        let db = try AppDatabase.inMemory()
        let recordings = RecordingRepository(db)
        let transcripts = TranscriptRepository(db)

        let recording = RecordingRecord(title: "會議", sourceType: .file, durationSeconds: 60)
        try await recordings.insert(recording)

        let transcript = TranscriptRecord(recordingId: recording.id, engine: "moss")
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
