import Foundation

/// 一個 MOSS segment 的獨立聲學／時間軸證據。`embedding` 來自該文字區間的
/// WeSpeaker；`fluidSpeakerId` 是同區間最佳的 Fluid 時間軸證據，兩者都不是最終身份。
public struct SpeakerSegmentObservation: Sendable, Equatable {
    public var segment: SpeakerEvidenceSegment
    public var embedding: [Float]?
    public var fluidSpeakerId: String?

    public init(
        segment: SpeakerEvidenceSegment,
        embedding: [Float]?,
        fluidSpeakerId: String?
    ) {
        self.segment = segment
        self.embedding = embedding
        self.fluidSpeakerId = fluidSpeakerId
    }
}

/// Threshold-free recording-level identity solver.
///
/// MOSS chunk-local tracklet、segment WeSpeaker 與 Fluid timeline 是不同解析度的 evidence。
/// Tracklets 先在全錄音 WeSpeaker space 對齊；segment identity 由三個 paths 的離散一致性
/// 決定，Fluid cluster 可 many-to-one 合併且可被 local/acoustic 拆開。
public enum RecordingSpeakerAttribution {
    private struct TrackletKey: Hashable, Comparable, Sendable {
        var chunkIndex: Int
        var label: String

        static func < (lhs: Self, rhs: Self) -> Bool {
            (lhs.chunkIndex, lhs.label) < (rhs.chunkIndex, rhs.label)
        }
    }

    private struct Tracklet: Sendable {
        var key: TrackletKey
        var centroid: [Float]
        var weight: Double
    }

    private struct Candidate: Sendable {
        var stableKey: String
        var vector: [Float]
    }

    public static func solve(
        observations: [SpeakerSegmentObservation],
        fluidSpeakerCentroids: [String: [Float]],
        dimensions: Int
    ) throws -> SpeakerAttributionResult {
        guard dimensions > 0, !observations.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "缺少語者 attribution 證據"))
        }
        let ordered = observations.sorted {
            ($0.segment.start, $0.segment.end, $0.segment.id)
                < ($1.segment.start, $1.segment.end, $1.segment.id)
        }
        guard Set(ordered.map(\.segment.id)).count == ordered.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "segment ID 重複"))
        }
        for observation in ordered {
            let segment = observation.segment
            guard segment.start.isFinite, segment.end.isFinite, segment.end > segment.start else {
                throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "segment 時間範圍無效"))
            }
            if let embedding = observation.embedding {
                try validate(vector: embedding, dimensions: dimensions)
            }
        }
        for centroid in fluidSpeakerCentroids.values {
            try validate(vector: centroid, dimensions: dimensions)
        }

        let mossCounts = MossSpeakerRankEstimator.counts(segments: ordered.map(\.segment))
        let mossCount = mossCounts.values.max() ?? 0
        // Fluid 與每個 MOSS chunk 是彼此獨立的 speaker-count view。取 view counts
        // 的中位數，可容忍少於一半的 views 發生 under/over-clustering，且完全不需
        // cosine threshold。只有 MOSS 完全沒有 label 時才單獨採 Fluid count。
        let countViews = (mossCount > 0 ? Array(mossCounts.values) : [])
            + (fluidSpeakerCentroids.isEmpty ? [] : [fluidSpeakerCentroids.count])
        let requestedCount = median(countViews)
        guard requestedCount > 0 else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "MOSS 與 Fluid 都未觀察到 speaker"))
        }

        let tracklets = buildTracklets(observations: ordered)
        var candidates = tracklets.map {
            Candidate(
                stableKey: "moss|\($0.key.chunkIndex)|\($0.key.label)",
                vector: $0.centroid)
        }
        candidates.append(contentsOf: fluidSpeakerCentroids.sorted(by: { $0.key < $1.key }).map {
            Candidate(stableKey: "fluid|\($0.key)", vector: VectorMath.normalize($0.value))
        })
        candidates.append(contentsOf: ordered.compactMap { observation in
            observation.embedding.map {
                Candidate(stableKey: "segment|\(observation.segment.id)", vector: $0)
            }
        })
        guard candidates.count >= requestedCount else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                String(localized: "獨立聲學證據不足以建立所有 speaker identities"))
        }

        var centroids = initialCentroids(
            tracklets: tracklets,
            candidates: candidates,
            count: requestedCount)
        var trackletCluster: [TrackletKey: Int] = [:]

        // 每個 MOSS chunk 內的 local labels 以一對一 assignment 對齊全錄音身份。
        // 跨 chunk 可任意置換；當 assignment 不再變化即為固定點。
        for _ in 0..<32 {
            let nextAssignments = alignTracklets(tracklets, to: centroids)
            let nextCentroids = recomputeCentroids(
                tracklets: tracklets,
                assignments: nextAssignments,
                previous: centroids)
            let stable = nextAssignments == trackletCluster
            trackletCluster = nextAssignments
            centroids = nextCentroids
            if stable { break }
        }

        let fluidCluster = fluidSpeakerCentroids.mapValues { nearest(vector: $0, centroids: centroids) }
        typealias RawAssignment = (
            observation: SpeakerSegmentObservation,
            cluster: Int,
            confidence: Double,
            acoustic: Int?,
            local: Int?,
            fluid: Int?
        )
        var rawAssignments: [RawAssignment] = []
        rawAssignments.reserveCapacity(ordered.count)
        for observation in ordered {
            let acoustic = observation.embedding.map { nearest(vector: $0, centroids: centroids) }
            let local = observation.segment.localSpeakerLabel.flatMap {
                trackletCluster[TrackletKey(chunkIndex: observation.segment.chunkIndex, label: $0)]
            }
            let fluid = observation.fluidSpeakerId.flatMap { fluidCluster[$0] }
            let views = [acoustic, local, fluid].compactMap { $0 }
            guard !views.isEmpty else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    String(localized: "segment \(observation.segment.id) 沒有可用的 speaker evidence"))
            }
            var votes: [Int: Int] = [:]
            for view in views { votes[view, default: 0] += 1 }
            let maxVotes = votes.values.max() ?? 0
            let tied = Set(votes.filter { $0.value == maxVotes }.map(\.key))
            let chosen = [acoustic, local, fluid].compactMap { $0 }.first(where: tied.contains)
                ?? tied.min()!
            rawAssignments.append(
                (
                    observation, chosen, Double(maxVotes) / Double(views.count),
                    acoustic, local, fluid
                ))
        }

        let usedClusters = Set(rawAssignments.map(\.cluster))
        guard !usedClusters.isEmpty else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "attribution 沒有產生 identity"))
        }
        var orderedClusters: [Int] = []
        for item in rawAssignments where !orderedClusters.contains(item.cluster) {
            orderedClusters.append(item.cluster)
        }
        let speakerIdByCluster = Dictionary(uniqueKeysWithValues: orderedClusters.enumerated().map {
            ($0.element, String(format: "S%02d", $0.offset + 1))
        })

        let finalAssignments = rawAssignments.map { item in
            SpeakerAttribution(
                segmentId: item.observation.segment.id,
                speakerId: speakerIdByCluster[item.cluster]!,
                confidence: item.confidence)
        }
        var finalCentroids: [String: [Float]] = [:]
        for cluster in orderedClusters {
            let vectors = rawAssignments.compactMap { item -> (vector: [Float], weight: Double)? in
                guard item.cluster == cluster, let embedding = item.observation.embedding else {
                    return nil
                }
                return (
                    embedding,
                    max(item.observation.segment.end - item.observation.segment.start, 0.001))
            }
            let centroid = vectors.isEmpty ? centroids[cluster] : VectorMath.weightedMean(vectors)
            try validate(vector: centroid, dimensions: dimensions)
            finalCentroids[speakerIdByCluster[cluster]!] = centroid
        }
        let evidence = rawAssignments.map { item in
            let similarities = Dictionary(uniqueKeysWithValues: orderedClusters.map { cluster in
                let speakerId = speakerIdByCluster[cluster]!
                let score = item.observation.embedding.map {
                    VectorMath.cosine($0, centroids[cluster])
                } ?? 0
                return (speakerId, score)
            })
            return SpeakerAttributionEvidence(
                segmentId: item.observation.segment.id,
                embedding: item.observation.embedding,
                acousticSpeakerId: item.acoustic.flatMap { speakerIdByCluster[$0] },
                localSpeakerId: item.local.flatMap { speakerIdByCluster[$0] },
                fluidSpeakerId: item.fluid.flatMap { speakerIdByCluster[$0] },
                acousticSimilarityBySpeaker: similarities)
        }

        guard Set(finalAssignments.map(\.segmentId)) == Set(ordered.map(\.segment.id)),
            Set(finalAssignments.map(\.speakerId)) == Set(finalCentroids.keys)
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "attribution 輸出不完整"))
        }

        return SpeakerAttributionResult(
            assignments: finalAssignments,
            speakerCentroids: finalCentroids,
            diagnostics: SpeakerAttributionDiagnostics(
                localTrackletCount: Set(ordered.compactMap(trackletKey)).count,
                mossSpeakerCountByChunk: mossCounts,
                fluidEvidenceSpeakerCount: fluidSpeakerCentroids.count,
                selectedSpeakerCount: usedClusters.count,
                acousticObservationCount: ordered.compactMap(\.embedding).count),
            evidence: evidence,
            sourceSpeakerIdMapping: Dictionary(uniqueKeysWithValues: fluidCluster.compactMap {
                source, cluster in
                speakerIdByCluster[cluster].map { (source, $0) }
            }))
    }

    private static func validate(vector: [Float], dimensions: Int) throws {
        guard vector.count == dimensions, vector.allSatisfy(\.isFinite),
            vector.contains(where: { $0 != 0 })
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(String(localized: "WeSpeaker embedding 無效"))
        }
    }

    private static func trackletKey(_ observation: SpeakerSegmentObservation) -> TrackletKey? {
        observation.segment.localSpeakerLabel.map {
            TrackletKey(chunkIndex: observation.segment.chunkIndex, label: $0)
        }
    }

    private static func median(_ values: [Int]) -> Int {
        let ordered = values.filter { $0 > 0 }.sorted()
        guard !ordered.isEmpty else { return 0 }
        // 偶數時取下中位數：多一個 over-cluster view 不得憑空創造 identity。
        return ordered[(ordered.count - 1) / 2]
    }

    private static func buildTracklets(
        observations: [SpeakerSegmentObservation]
    ) -> [Tracklet] {
        var vectors: [TrackletKey: [(vector: [Float], weight: Double)]] = [:]
        for observation in observations {
            guard let key = trackletKey(observation), let embedding = observation.embedding else {
                continue
            }
            vectors[key, default: []].append(
                (embedding, max(observation.segment.end - observation.segment.start, 0.001)))
        }
        return vectors.map { key, items in
            Tracklet(
                key: key,
                centroid: VectorMath.weightedMean(items),
                weight: items.reduce(0) { $0 + $1.weight })
        }.sorted { $0.key < $1.key }
    }

    private static func initialCentroids(
        tracklets: [Tracklet],
        candidates: [Candidate],
        count: Int
    ) -> [[Float]] {
        let groups = Dictionary(grouping: tracklets, by: { $0.key.chunkIndex })
        let anchor = groups.sorted {
            let lhsRankDistance = abs($0.value.count - count)
            let rhsRankDistance = abs($1.value.count - count)
            if lhsRankDistance != rhsRankDistance { return lhsRankDistance < rhsRankDistance }
            let lhsWeight = $0.value.reduce(0) { $0 + $1.weight }
            let rhsWeight = $1.value.reduce(0) { $0 + $1.weight }
            if lhsWeight != rhsWeight { return lhsWeight > rhsWeight }
            return $0.key < $1.key
        }.first?.value.sorted { $0.key < $1.key } ?? []

        var selected = Array(anchor.prefix(count).map(\.centroid))
        let sortedCandidates = candidates.sorted { $0.stableKey < $1.stableKey }
        var selectedKeys = Set(anchor.prefix(count).map {
            "moss|\($0.key.chunkIndex)|\($0.key.label)"
        })
        while selected.count < count {
            let remaining = sortedCandidates.filter { !selectedKeys.contains($0.stableKey) }
            guard let next = remaining.max(by: { lhs, rhs in
                let lhsDistance = minimumCosineDistance(lhs.vector, from: selected)
                let rhsDistance = minimumCosineDistance(rhs.vector, from: selected)
                if lhsDistance != rhsDistance { return lhsDistance < rhsDistance }
                return lhs.stableKey > rhs.stableKey
            }) else { break }
            selected.append(next.vector)
            selectedKeys.insert(next.stableKey)
        }
        precondition(selected.count == count)
        return selected.map(VectorMath.normalize)
    }

    private static func minimumCosineDistance(_ vector: [Float], from selected: [[Float]]) -> Double {
        guard !selected.isEmpty else { return 2 }
        return selected.map { 1 - VectorMath.cosine(vector, $0) }.min() ?? 2
    }

    private static func alignTracklets(
        _ tracklets: [Tracklet],
        to centroids: [[Float]]
    ) -> [TrackletKey: Int] {
        var result: [TrackletKey: Int] = [:]
        for (_, chunkTracklets) in Dictionary(grouping: tracklets, by: { $0.key.chunkIndex }) {
            let rows = chunkTracklets.sorted { $0.key < $1.key }
            let scores = rows.map { tracklet in
                centroids.map { VectorMath.cosine(tracklet.centroid, $0) }
            }
            // 當 MOSS 在一個 chunk 產生多於 global rank 的 labels，允許多個 local
            // tracklets 併到同一 identity；否則保留 chunk 內 labels 的一對一資訊。
            let assignment = rows.count <= centroids.count
                ? maximumWeightInjectiveAssignment(scores)
                : rows.map { nearest(vector: $0.centroid, centroids: centroids) }
            for (row, cluster) in assignment.enumerated() {
                result[rows[row].key] = cluster
            }
        }
        return result
    }

    private static func recomputeCentroids(
        tracklets: [Tracklet],
        assignments: [TrackletKey: Int],
        previous: [[Float]]
    ) -> [[Float]] {
        previous.indices.map { cluster in
            let items = tracklets.compactMap { tracklet -> (vector: [Float], weight: Double)? in
                assignments[tracklet.key] == cluster
                    ? (tracklet.centroid, tracklet.weight)
                    : nil
            }
            return items.isEmpty ? previous[cluster] : VectorMath.weightedMean(items)
        }
    }

    private static func nearest(vector: [Float], centroids: [[Float]]) -> Int {
        centroids.indices.max {
            let lhs = VectorMath.cosine(vector, centroids[$0])
            let rhs = VectorMath.cosine(vector, centroids[$1])
            if lhs != rhs { return lhs < rhs }
            return $0 > $1
        } ?? 0
    }

    /// Rectangular Hungarian algorithm. Rows are injected into distinct columns.
    private static func maximumWeightInjectiveAssignment(_ weights: [[Double]]) -> [Int] {
        let rowCount = weights.count
        guard rowCount > 0 else { return [] }
        let columnCount = weights[0].count
        precondition(rowCount <= columnCount && weights.allSatisfy { $0.count == columnCount })

        var u = [Double](repeating: 0, count: rowCount + 1)
        var v = [Double](repeating: 0, count: columnCount + 1)
        var p = [Int](repeating: 0, count: columnCount + 1)
        var way = [Int](repeating: 0, count: columnCount + 1)
        for i in 1...rowCount {
            p[0] = i
            var j0 = 0
            var minValue = [Double](repeating: .infinity, count: columnCount + 1)
            var used = [Bool](repeating: false, count: columnCount + 1)
            repeat {
                used[j0] = true
                let i0 = p[j0]
                var delta = Double.infinity
                var j1 = 0
                for j in 1...columnCount where !used[j] {
                    let cost = -weights[i0 - 1][j - 1]
                    let current = cost - u[i0] - v[j]
                    if current < minValue[j] {
                        minValue[j] = current
                        way[j] = j0
                    }
                    if minValue[j] < delta || (minValue[j] == delta && j < j1) {
                        delta = minValue[j]
                        j1 = j
                    }
                }
                for j in 0...columnCount {
                    if used[j] {
                        u[p[j]] += delta
                        v[j] -= delta
                    } else {
                        minValue[j] -= delta
                    }
                }
                j0 = j1
            } while p[j0] != 0
            repeat {
                let j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
            } while j0 != 0
        }
        var assignment = [Int](repeating: 0, count: rowCount)
        for j in 1...columnCount where p[j] != 0 {
            assignment[p[j] - 1] = j - 1
        }
        return assignment
    }
}
