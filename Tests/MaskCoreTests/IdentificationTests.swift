import AVFoundation
import Foundation
import Testing

@testable import MaskCore
@testable import MaskData

// MARK: - 合成向量工具

/// 在單位向量 base 上加一點確定性擾動再 normalize。
private func synthVector(base: Int, jitter: Double, seed: Int, dims: Int = 8) -> [Float] {
    var vector = [Float](repeating: 0, count: dims)
    vector[base] = 1.0
    var state = UInt64(seed &+ 1)
    for i in 0..<dims {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let noise = (Double(state >> 40) / Double(UInt32.max)) - 0.001
        vector[i] += Float(noise * jitter)
    }
    return VectorMath.normalize(vector)
}

@Suite("VectorMath")
struct VectorMathTests {

    @Test("cosine 與 normalize")
    func basics() {
        #expect(abs(VectorMath.cosine([1, 0], [1, 0]) - 1.0) < 1e-9)
        #expect(abs(VectorMath.cosine([1, 0], [0, 1])) < 1e-9)
        #expect(abs(VectorMath.cosine([1, 0], [-1, 0]) + 1.0) < 1e-9)

        let normalized = VectorMath.normalize([3, 4])
        #expect(abs(normalized[0] - 0.6) < 1e-6)
        #expect(abs(normalized[1] - 0.8) < 1e-6)
    }

    @Test("weightedMean 偏向高權重")
    func weightedMean() {
        let mean = VectorMath.weightedMean([
            (vector: [1, 0], weight: 9),
            (vector: [0, 1], weight: 1),
        ])
        #expect(mean[0] > mean[1])
        let norm = (Double(mean[0]) * Double(mean[0]) + Double(mean[1]) * Double(mean[1]))
            .squareRoot()
        #expect(abs(norm - 1.0) < 1e-6)
    }
}

@Suite("SpeakerClusterer")
struct SpeakerClustererTests {

    @Test("單塊：一 label 一 cluster，標籤與 raw 秒數繼承自 MOSS")
    func singleChunk() {
        let groups = [
            SpeakerClusterer.GroupInput(
                chunkIndex: 0, label: "S01",
                embeddings: (0..<5).map { (synthVector(base: 0, jitter: 0.1, seed: $0), 5.0) },
                speechSeconds: 42.0),
            SpeakerClusterer.GroupInput(
                chunkIndex: 0, label: "S02",
                embeddings: (0..<5).map { (synthVector(base: 1, jitter: 0.1, seed: $0), 5.0) },
                speechSeconds: 17.0),
        ]
        let clusters = SpeakerClusterer.cluster(groups)
        #expect(clusters.count == 2)
        #expect(clusters.allSatisfy { $0.members.count == 1 })
        // 代表標籤沿用 MOSS，不重新編號
        #expect(Set(clusters.map(\.representativeLabel)) == ["S01", "S02"])
        // totalSeconds 為 raw 講話秒數（不是視窗秒數 5×5=25）
        let s01 = clusters.first { $0.representativeLabel == "S01" }
        #expect(s01?.totalSeconds == 42.0)
    }

    @Test("多塊標籤對調：KMeans 修復成 2 個跨塊 cluster")
    func crossChunkSwap() {
        // chunk0: S01=講者A, S02=講者B；chunk1: S01=講者B, S02=講者A（標籤對調）
        let groups = [
            SpeakerClusterer.GroupInput(
                chunkIndex: 0, label: "S01",
                embeddings: (0..<6).map { (synthVector(base: 0, jitter: 0.15, seed: $0), 4.0) }),
            SpeakerClusterer.GroupInput(
                chunkIndex: 0, label: "S02",
                embeddings: (0..<6).map { (synthVector(base: 1, jitter: 0.15, seed: 10 + $0), 4.0) }),
            SpeakerClusterer.GroupInput(
                chunkIndex: 1, label: "S01",
                embeddings: (0..<6).map { (synthVector(base: 1, jitter: 0.15, seed: 20 + $0), 4.0) }),
            SpeakerClusterer.GroupInput(
                chunkIndex: 1, label: "S02",
                embeddings: (0..<6).map { (synthVector(base: 0, jitter: 0.15, seed: 30 + $0), 4.0) }),
        ]
        let clusters = SpeakerClusterer.cluster(groups)
        #expect(clusters.count == 2)

        // 講者A cluster 應包含 (0,S01) 與 (1,S02)
        func clusterContaining(_ chunk: Int, _ label: String) -> Int? {
            clusters.firstIndex {
                $0.members.contains { $0.chunkIndex == chunk && $0.label == label }
            }
        }
        #expect(clusterContaining(0, "S01") == clusterContaining(1, "S02"))
        #expect(clusterContaining(0, "S02") == clusterContaining(1, "S01"))
        #expect(clusterContaining(0, "S01") != clusterContaining(0, "S02"))
    }

    @Test("三人多塊也能分開")
    func threeSpeakers() {
        var groups: [SpeakerClusterer.GroupInput] = []
        for chunk in 0..<2 {
            for (label, base) in [("S01", chunk == 0 ? 0 : 2), ("S02", 1), ("S03", chunk == 0 ? 2 : 0)] {
                groups.append(
                    SpeakerClusterer.GroupInput(
                        chunkIndex: chunk, label: label,
                        embeddings: (0..<5).map {
                            (synthVector(base: base, jitter: 0.12, seed: chunk * 100 + base * 10 + $0), 3.0)
                        }))
            }
        }
        let clusters = SpeakerClusterer.cluster(groups)
        #expect(clusters.count == 3)
    }

    @Test("同塊互斥：同一 chunk 的兩個標籤即使聲音相近也不合併")
    func sameChunkCannotLink() {
        // chunk0 的 S01、S02 聲紋幾乎一樣（KMeans 會想合併），但 MOSS 說是兩人 → 必須分開
        let groups = [
            SpeakerClusterer.GroupInput(
                chunkIndex: 0, label: "S01",
                embeddings: (0..<6).map { (synthVector(base: 0, jitter: 0.05, seed: $0), 5.0) },
                speechSeconds: 30),
            SpeakerClusterer.GroupInput(
                chunkIndex: 0, label: "S02",
                embeddings: (0..<6).map { (synthVector(base: 0, jitter: 0.05, seed: 10 + $0), 5.0) },
                speechSeconds: 20),
            SpeakerClusterer.GroupInput(
                chunkIndex: 1, label: "S01",
                embeddings: (0..<6).map { (synthVector(base: 1, jitter: 0.05, seed: 20 + $0), 5.0) },
                speechSeconds: 25),
        ]
        let clusters = SpeakerClusterer.cluster(groups)

        // 任何 cluster 都不得含同一 chunk 的兩個標籤
        for cluster in clusters {
            let chunks = cluster.members.map(\.chunkIndex)
            #expect(chunks.count == Set(chunks).count)
        }
        func clusterContaining(_ chunk: Int, _ label: String) -> Int? {
            clusters.firstIndex {
                $0.members.contains { $0.chunkIndex == chunk && $0.label == label }
            }
        }
        #expect(clusterContaining(0, "S01") != clusterContaining(0, "S02"))
    }
}

@Suite("PCAProjector")
struct PCAProjectorTests {

    @Test("兩群分離、變異遞減、確定性")
    func separatesClusters() {
        let groupA = (0..<20).map { synthVector(base: 0, jitter: 0.15, seed: $0) }
        let groupB = (0..<20).map { synthVector(base: 1, jitter: 0.15, seed: 100 + $0) }
        let projection = PCAProjector.project(groupA + groupB, components: 3)

        #expect(projection.coordinates.count == 40)
        #expect(projection.coordinates.allSatisfy { $0.count == 3 })

        // PC1 應把兩群分開（各群 PC1 均值符號相反）
        let meanA = projection.coordinates[0..<20].map { $0[0] }.reduce(0, +) / 20
        let meanB = projection.coordinates[20..<40].map { $0[0] }.reduce(0, +) / 20
        #expect(meanA * meanB < 0)
        #expect(abs(meanA - meanB) > 0.5)

        // 變異解釋比例遞減、皆在 [0,1]
        let ve = projection.varianceExplained
        #expect(ve.count == 3)
        #expect(ve[0] >= ve[1] && ve[1] >= ve[2])
        #expect(ve.allSatisfy { $0 >= 0 && $0 <= 1 })
        #expect(ve[0] > 0.3)

        // 同輸入必得同輸出
        let again = PCAProjector.project(groupA + groupB, components: 3)
        #expect(again.coordinates == projection.coordinates)
    }

    @Test("退化輸入不炸：空集合與單點")
    func degenerateInputs() {
        let empty = PCAProjector.project([], components: 3)
        #expect(empty.coordinates.isEmpty)

        let single = PCAProjector.project([synthVector(base: 0, jitter: 0, seed: 1)])
        #expect(single.coordinates.count == 1)
        // 單點置中後為零向量 → 座標全 0
        #expect(single.coordinates[0].allSatisfy { abs($0) < 1e-9 })
    }
}

@Suite("PersonColorPalette")
struct PersonColorPaletteTests {

    @Test("前 10 位不撞色，第 11 位回到用量最少的首色")
    func distinctColors() {
        var existing: [String?] = [nil]  // 沒配色的不影響計數
        for _ in 0..<10 {
            let next = PersonColorPalette.next(existing: existing)
            #expect(!existing.contains(next))
            existing.append(next)
        }
        #expect(Set(existing.compactMap { $0 }).count == 10)
        #expect(PersonColorPalette.next(existing: existing) == PersonColorPalette.hexes[0])
    }
}

@Suite("PersonMatcher")
struct PersonMatcherTests {

    private let alice = PersonMatcher.Candidate(
        personId: "alice", centroid: synthVector(base: 0, jitter: 0, seed: 0))
    private let bob = PersonMatcher.Candidate(
        personId: "bob", centroid: synthVector(base: 1, jitter: 0, seed: 0))

    @Test("高分＋margin → auto")
    func autoMatch() {
        let probe = synthVector(base: 0, jitter: 0.1, seed: 7)
        let result = PersonMatcher.match(centroid: probe, candidates: [alice, bob])
        guard case .auto(let personId, let score) = result else {
            Issue.record("預期 auto，得到 \(result)")
            return
        }
        #expect(personId == "alice")
        #expect(score > 0.9)
    }

    @Test("中等分數 → suggested；低分 → none")
    func suggestedAndNone() {
        // 介於 suggest(0.50) 與 auto(0.62) 之間：cos(alice)≈0.596、cos(bob)≈0.298
        let between = VectorMath.normalize([0.6, 0.3, 0.75, 0, 0, 0, 0, 0])
        let result = PersonMatcher.match(centroid: between, candidates: [alice, bob])
        guard case .suggested(let personId, _) = result else {
            Issue.record("預期 suggested，得到 \(result)")
            return
        }
        #expect(personId == "alice")

        let far = synthVector(base: 4, jitter: 0, seed: 0)
        #expect(PersonMatcher.match(centroid: far, candidates: [alice, bob]) == .none)
    }

    @Test("margin 不足 → 降為 suggested")
    func marginGate() {
        let aliceTwin = PersonMatcher.Candidate(
            personId: "alice2", centroid: synthVector(base: 0, jitter: 0.05, seed: 3))
        let probe = synthVector(base: 0, jitter: 0.05, seed: 9)
        let result = PersonMatcher.match(
            centroid: probe, candidates: [alice, aliceTwin])
        if case .auto = result {
            Issue.record("兩個幾乎相同的候選不該 auto")
        }
    }
}

@Suite("EmbeddingWindowBuilder")
struct EmbeddingWindowBuilderTests {

    private func segment(
        _ idx: Int, _ start: Double, _ end: Double, _ label: String?, chunk: Int = 0
    ) -> SegmentRecord {
        SegmentRecord(
            id: "seg\(idx)", transcriptId: "t", idx: idx,
            startTime: start, endTime: end, textRaw: "x",
            chunkIndex: chunk, localSpeakerLabel: label)
    }

    @Test("連續同語者合併到 ≥3 秒")
    func mergesConsecutive() {
        let segments = [
            segment(0, 0.0, 1.5, "S01"),
            segment(1, 1.5, 3.5, "S01"),  // 累積 3.5s → 關窗
            segment(2, 3.5, 5.0, "S01"),  // 新窗（run 尾端 1.5s，≥1s 保留）
            segment(3, 5.0, 9.0, "S02"),
        ]
        let windows = EmbeddingWindowBuilder.build(segments: segments)
        #expect(windows.count == 3)
        #expect(windows[0].segmentIds == ["seg0", "seg1"])
        #expect(abs(windows[0].seconds - 3.5) < 1e-9)
        #expect(windows[1].segmentIds == ["seg2"])
        #expect(windows[2].label == "S02")
        #expect(windows[2].anchorSegmentId == "seg3")
    }

    @Test("超長單段截到 10 秒、過短片段丟棄")
    func capsAndDrops() {
        let segments = [
            segment(0, 0, 25, "S01"),  // 單段 25s → 截 10s
            segment(1, 25, 25.4, "S02"),  // 0.4s → 丟
        ]
        let windows = EmbeddingWindowBuilder.build(segments: segments)
        #expect(windows.count == 1)
        #expect(abs(windows[0].seconds - 10.0) < 1e-9)
    }
}

// MARK: - 端到端（mock 引擎）

/// 兩位語者的 mock：S01 講 0–4s與8–12s、S02 講 4–8s與12–16s。
private struct TwoSpeakerMockEngine: TranscriptionEngine {
    func transcribe(
        audioURL: URL, durationSeconds: Double, options: TranscriptionOptions
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let segments = [
                MossSegment(start: 0, end: 4, speakerLabel: "S01", text: "甲的第一段"),
                MossSegment(start: 4, end: 8, speakerLabel: "S02", text: "乙的第一段"),
                MossSegment(start: 8, end: 12, speakerLabel: "S01", text: "甲的第二段"),
                MossSegment(start: 12, end: 16, speakerLabel: "S02", text: "乙的第二段"),
            ]
            continuation.yield(
                .finished(TranscriptionResult(segments: segments, fullText: "")))
            continuation.finish()
        }
    }
}

/// 用樣本平均振幅決定身分：大聲＝講者甲、小聲＝講者乙（確定性、與音檔內容綁定）。
private struct AmplitudeMockEmbedder: SpeakerEmbeddingEngine {
    let dimensions = 8

    func embedding(for samples: [Float]) async throws -> [Float] {
        let meanAmplitude = samples.map { abs($0) }.reduce(0, +) / Float(max(samples.count, 1))
        let loud = meanAmplitude > 0.3
        return synthVector(base: loud ? 0 : 1, jitter: 0.05, seed: samples.count)
    }
}

/// 產生 16 秒 wav：S01 區間大振幅、S02 區間小振幅。
private func makeTwoSpeakerWav(at url: URL) throws {
    let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    let file = try AVAudioFile(
        forWriting: url, settings: format.settings,
        commonFormat: .pcmFormatFloat32, interleaved: false)
    let totalFrames = 16 * 16000
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(totalFrames))!
    buffer.frameLength = AVAudioFrameCount(totalFrames)
    for i in 0..<totalFrames {
        let second = Double(i) / 16000.0
        let inS01 = (second < 4) || (second >= 8 && second < 12)
        let amplitude: Float = inS01 ? 0.8 : 0.1
        buffer.floatChannelData![0][i] =
            sin(2 * .pi * 220 * Double(i) / 16000.0) > 0 ? amplitude : -amplitude
    }
    try file.write(from: buffer)
}

@Suite("人物識別 pipeline 整合", .serialized)
struct IdentifyPipelineTests {

    private func makeEnvironment() throws -> (services: MaskServices, temp: URL) {
        let temp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mask-id-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        let services = MaskServices(
            database: try AppDatabase.inMemory(),
            engine: TwoSpeakerMockEngine(),
            embedder: AmplitudeMockEmbedder(),
            dataDirectory: temp)
        return (services, temp)
    }

    private func transcribeAndWait(
        _ services: MaskServices, _ source: URL
    ) async throws -> (recordingId: String, transcriptId: String) {
        let stream = await services.events.subscribe()
        let (jobId, recordingId) = try await services.orchestrator.enqueueTranscription(
            fileURL: source, chain: [])
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed(_, _, let tid) = event { return (recordingId, tid) }
            if case .failed(_, let message) = event {
                throw MaskError.audioDecodeFailed(message)
            }
        }
        throw MaskError.engineReturnedNoResult
    }

    @Test("錄音A確認人物 → 錄音B自動辨識為同一人")
    func crossRecordingIdentification() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)

        // 錄音 A：轉錄＋identify，應有 2 個 cluster、皆未指派
        let (recordingA, _) = try await transcribeAndWait(services, wav)
        var clustersA = try await services.speakers.clusters(recordingId: recordingA)
        #expect(clustersA.count == 2)
        #expect(clustersA.allSatisfy { $0.personId == nil })

        // segments 已掛 cluster
        let recording = try await services.recordings.fetch(id: recordingA)
        let segmentsA = try await services.transcripts.segments(
            transcriptId: recording!.activeTranscriptId!)
        #expect(segmentsA.allSatisfy { $0.clusterId != nil })

        // 人工確認：最長的 cluster 指派為新人物「王小明」
        let target = clustersA[0]
        let personId = try await services.identity.assign(
            clusterId: target.id, personId: nil, newPersonName: "王小明")

        // voiceprints 已回寫、centroid 已算
        let person = try await services.persons.fetch(id: personId)
        #expect(person?.name == "王小明")
        #expect((person?.voiceprintCount ?? 0) > 0)
        #expect(person?.centroid != nil)
        clustersA = try await services.speakers.clusters(recordingId: recordingA)
        #expect(clustersA.first { $0.id == target.id }?.assignmentMethod == .manual)

        // 錄音 B：同一音檔重新轉錄 → 對應語者應自動辨識為王小明
        let (recordingB, _) = try await transcribeAndWait(services, wav)
        let clustersB = try await services.speakers.clusters(recordingId: recordingB)
        #expect(clustersB.count == 2)
        let matched = clustersB.filter { $0.personId == personId }
        #expect(matched.count == 1)
        #expect(matched.first?.assignmentMethod == .auto)
        #expect((matched.first?.assignmentConfidence ?? 0) > 0.9)

        // 另一個 cluster 沒有被誤指派
        #expect(clustersB.filter { $0.personId == nil }.count == 1)
    }

    @Test("場景候選：空場景 fallback 全部人物；有成員後限縮；衍生成員自動入列")
    func sceneCandidates() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)

        // 建立已知人物（無場景錄音 A 確認）
        let (recordingA, _) = try await transcribeAndWait(services, wav)
        let clustersA = try await services.speakers.clusters(recordingId: recordingA)
        let personId = try await services.identity.assign(
            clusterId: clustersA[0].id, personId: nil, newPersonName: "小華")

        // 案例 1：空場景（無衍生、無預加）→ fallback 全部人物 → 小華被認出
        let scene = CollectionRecord(name: "每週會議")
        try await services.collections.insert(scene)
        let stream = await services.events.subscribe()
        let (jobId, recordingB) = try await services.orchestrator.enqueueTranscription(
            fileURL: wav, collectionId: scene.id, chain: [])
        loop: for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break loop }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop
            }
        }
        let clustersB = try await services.speakers.clusters(recordingId: recordingB)
        #expect(clustersB.count == 2)
        #expect(
            clustersB.contains { $0.personId == personId },
            "空場景第一段錄音應以全部人物辨識（bootstrap）")

        // 案例 2：小華已因案例 1 成為衍生成員——不需 collection_members 就是候選
        let derived = try await services.persons.appearing(inCollection: scene.id)
        #expect(derived.contains { $0.id == personId }, "被確認過的人自動成為場景衍生成員")

        // 案例 3：場景有成員後限縮——只預加「別人」的新場景不會認出小華
        let stranger = PersonRecord(name: "路人甲")
        try await services.persons.insert(stranger)
        let otherScene = CollectionRecord(name: "別的團隊")
        try await services.collections.insert(otherScene)
        try await services.collections.setMembers(
            collectionId: otherScene.id, personIds: [stranger.id])
        let stream2 = await services.events.subscribe()
        let (jobId2, recordingC) = try await services.orchestrator.enqueueTranscription(
            fileURL: wav, collectionId: otherScene.id, chain: [])
        loop2: for await event in stream2 {
            guard event.jobId == jobId2 else { continue }
            if case .completed = event { break loop2 }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break loop2
            }
        }
        let clustersC = try await services.speakers.clusters(recordingId: recordingC)
        #expect(
            clustersC.allSatisfy { $0.personId == nil },
            "場景已有成員（預加路人甲）→ 不再 fallback，小華不在候選內不應被指派")
    }

    @Test("enqueueIdentify 重跑：重用 embeddings、人工指派保留")
    func rerunPreservesManual() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)

        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        let personId = try await services.identity.assign(
            clusterId: clusters[0].id, personId: nil, newPersonName: "阿花")

        // 重跑 identify
        let stream = await services.events.subscribe()
        let jobId = try await services.orchestrator.enqueueIdentify(recordingId: recordingId)
        for await event in stream {
            guard event.jobId == jobId else { continue }
            if case .completed = event { break }
            if case .failed(_, let message) = event {
                Issue.record(Comment(rawValue: message))
                break
            }
        }

        let after = try await services.speakers.clusters(recordingId: recordingId)
        // 人工指派的 cluster 還在
        #expect(after.contains { $0.id == clusters[0].id && $0.assignmentMethod == .manual })
        // 不分裂：重跑不得為同一聲音另開新 cluster（總數不變）
        #expect(after.count == clusters.count)
        // 併回：人工 cluster 仍擁有自己的 segments（不是空殼），且所有 segment 都有歸屬
        let recording = try await services.recordings.fetch(id: recordingId)
        let segs = try await services.transcripts.segments(
            transcriptId: recording!.activeTranscriptId!)
        #expect(segs.contains { $0.clusterId == clusters[0].id })
        #expect(segs.allSatisfy { $0.clusterId != nil })
        _ = personId
    }

    @Test("聲紋空間：視窗／入選聲紋／centroid 分類正確")
    func embeddingSpace() async throws {
        let (services, temp) = try makeEnvironment()
        defer { try? FileManager.default.removeItem(at: temp) }

        let wav = temp.appendingPathComponent("meeting.wav")
        try makeTwoSpeakerWav(at: wav)
        let (recordingId, _) = try await transcribeAndWait(services, wav)

        let clusters = try await services.speakers.clusters(recordingId: recordingId)
        let personId = try await services.identity.assign(
            clusterId: clusters[0].id, personId: nil, newPersonName: "阿明")
        let person = try await services.persons.fetch(id: personId)

        // 新人物自動分配持久配色
        #expect(person?.colorHex != nil)

        let result = try await services.identity.embeddingSpace(personIds: [personId])
        #expect(result.series.count == 1)
        let series = try #require(result.series.first)
        #expect(series.name == "阿明")
        #expect(series.colorHex == person?.colorHex)

        // 入選聲紋數 == person.voiceprintCount；centroid 恰一個；其餘為視窗
        let byKind = Dictionary(grouping: series.points, by: \.kind)
        #expect(byKind[.voiceprint]?.count == person?.voiceprintCount)
        #expect(byKind[.centroid]?.count == 1)
        // 該 cluster 的視窗全數入圍（voiceprint 是視窗的子集標記，兩者相加＝全部視窗＋centroid）
        let windowTotal =
            (byKind[.window]?.count ?? 0) + (byKind[.voiceprint]?.count ?? 0)
        let rows = try await services.speakers.embeddingRows(personIds: [personId])
        #expect(windowTotal == rows.count)
        // 座標皆有限值
        #expect(
            series.points.allSatisfy {
                $0.x.isFinite && $0.y.isFinite && $0.z.isFinite
            })

        // personIds 空 → 全部人物（此處只有一位，結果等價）
        let all = try await services.identity.embeddingSpace(personIds: [])
        #expect(all.series.count == 1)
    }
}
