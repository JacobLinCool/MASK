import Foundation
import Testing

@testable import MilkTranscribeCore
@testable import MilkTranscribeData

@Suite("錄音刪除與孤兒檔清掃")
struct RecordingDeletionTests {

    private struct NoopBackend: TranscriptionBackend {
        let location: ComputeLocation = .local

        func state() async -> BackendState {
            BackendState(
                location: location,
                isAvailable: true,
                modelId: "milk-transcribe-tests/noop@fixture",
                needsDownload: false)
        }

        func prepare() async throws {}
        func release() async {}

        func transcribeChunk(
            audio: AudioRef,
            chunk: ChunkPlan.Chunk,
            options: TranscriptionOptions
        ) -> AsyncThrowingStream<EngineEvent, Error> {
            AsyncThrowingStream { $0.finish() }
        }
    }

    private func makeServices() throws -> (MilkTranscribeServices, URL) {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("milk-transcribe-del-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: temp.appendingPathComponent("audio"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: temp.appendingPathComponent("peaks"), withIntermediateDirectories: true)
        let services = MilkTranscribeServices(
            database: try AppDatabase.inMemory(),
            transcriptionBackend: NoopBackend(),
            dataDirectory: temp)
        return (services, temp)
    }

    @Test("deleteRecording：DB cascade＋磁碟檔案移除、人物與聲紋保留")
    func deleteRemovesFilesKeepsVoiceprints() async throws {
        let (services, temp) = try makeServices()
        defer { try? FileManager.default.removeItem(at: temp) }

        // 建錄音＋檔案
        let recording = RecordingRecord(title: "要刪的", sourceType: .file, durationSeconds: 10)
        let wav = services.managedAudio.audioURL(for: recording.id)
        let peaks = services.managedAudio.peaksURL(for: recording.id)
        try Data([0x52, 0x49, 0x46, 0x46]).write(to: wav)
        try Data([0, 0, 0, 0]).write(to: peaks)
        try await services.recordings.insert(recording)

        // transcript＋segment＋cluster＋摘要＋人物聲紋
        let transcript = TranscriptRecord(
            recordingId: recording.id,
            engine: "moss",
            modelRevision: "OpenMOSS-Team/MOSS-Transcribe-Diarize@abc123")
        let segment = SegmentRecord(
            transcriptId: transcript.id, idx: 0, startTime: 0, endTime: 1, textRaw: "x")
        try await services.transcripts.insertTranscript(transcript, segments: [segment])
        try await services.summaries.upsert(
            SummaryRecord(
                recordingId: recording.id, template: "tldr", content: "c",
                engine: "mock", transcriptFingerprint: "f"))

        let person = PersonRecord(name: "小美")
        try await services.persons.insert(person)
        try await services.persons.addVoiceprints([
            VoiceprintRecord(
                personId: person.id, embedding: Data([1, 2, 3, 4]), dims: 1,
                modelId: "pyannote/wespeaker@abc123",
                sourceSegmentId: segment.id, sourceRecordingId: recording.id, quality: 5)
        ])

        try await services.deleteRecording(id: recording.id)

        // DB 清乾淨
        #expect(try await services.recordings.fetch(id: recording.id) == nil)
        #expect(try await services.transcripts.segments(transcriptId: transcript.id).isEmpty)
        #expect(try await services.summaries.list(recordingId: recording.id).isEmpty)
        // 檔案刪掉
        #expect(!FileManager.default.fileExists(atPath: wav.path))
        #expect(!FileManager.default.fileExists(atPath: peaks.path))
        // 人物與聲紋還在（sourceRecordingId 變 NULL）
        let prints = try await services.persons.voiceprints(personId: person.id)
        #expect(prints.count == 1)
        #expect(prints[0].sourceRecordingId == nil)

        // 刪不存在的 → 丟錯
        await #expect(throws: MilkTranscribeError.self) {
            try await services.deleteRecording(id: recording.id)
        }
    }

    @Test("cleanupOrphanFiles：清孤兒、留有效")
    func orphanCleanup() async throws {
        let (services, temp) = try makeServices()
        defer { try? FileManager.default.removeItem(at: temp) }

        // 有效錄音與其檔案
        let valid = RecordingRecord(title: "有效", sourceType: .file)
        let validWav = services.managedAudio.audioURL(for: valid.id)
        try Data([1]).write(to: validWav)
        try await services.recordings.insert(valid)

        // 孤兒檔×3（audio×2、peaks×1）＋不該動的其他副檔名
        let orphan1 = temp.appendingPathComponent("audio/orphan-1.wav")
        let orphan2 = temp.appendingPathComponent("audio/orphan-2.wav")
        let orphan3 = temp.appendingPathComponent("peaks/orphan-1.peaks")
        let unrelated = temp.appendingPathComponent("audio/note.txt")
        for url in [orphan1, orphan2, orphan3, unrelated] {
            try Data([9]).write(to: url)
        }

        let removed = try await services.cleanupOrphanFiles()
        #expect(removed == 3)
        #expect(FileManager.default.fileExists(atPath: validWav.path))
        #expect(!FileManager.default.fileExists(atPath: orphan1.path))
        #expect(!FileManager.default.fileExists(atPath: orphan3.path))
        #expect(FileManager.default.fileExists(atPath: unrelated.path))
    }
}
