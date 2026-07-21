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
            "collections", "collection_members", "jobs", "persons", "recordings",
            "segment_embeddings", "segments", "settings", "speaker_clusters",
            "transcripts", "voiceprints",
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
