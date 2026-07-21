import Foundation

/// 錄音內語者 clustering。
///
/// 設計原則：**MOSS ASR 標籤為主**。MOSS 在塊內有完整上下文，其分段與分群一律尊重——
/// 聲紋只做 MOSS 結構上做不到的事：**跨塊縫合**（塊間 MOSS 編號不通用）與跨錄音認人。
///
/// - 單位是（chunkIndex, localLabel）組，整組 snap 不拆散。
/// - 單塊：一 label 一 cluster，聲紋完全不參與分群。
/// - 多塊：KMeans（K 掃描＋silhouette 選 K）跨塊縫合；**同一塊內的兩個標籤永不合併**
///   （cannot-link，塊內以 MOSS 為準），聲紋只允許跨塊牽線。
/// - cluster 的 `representativeLabel` 繼承時長最長成員的 MOSS 標籤；`totalSeconds` 為
///   raw 講話秒數（不含停頓），與逐字稿／統計一致。
public enum SpeakerClusterer {

    public struct GroupInput: Sendable, Equatable {
        public var chunkIndex: Int
        public var label: String
        /// 該組的視窗 embeddings 與對應秒數（聲紋用）
        public var embeddings: [(vector: [Float], seconds: Double)]
        /// 該組的 raw 講話秒數（MOSS segment 長度加總；決定代表標籤與 totalSeconds）
        public var speechSeconds: Double

        public init(
            chunkIndex: Int, label: String,
            embeddings: [(vector: [Float], seconds: Double)],
            speechSeconds: Double = 0
        ) {
            self.chunkIndex = chunkIndex
            self.label = label
            self.embeddings = embeddings
            self.speechSeconds = speechSeconds
        }

        public static func == (lhs: GroupInput, rhs: GroupInput) -> Bool {
            lhs.chunkIndex == rhs.chunkIndex && lhs.label == rhs.label
        }

        /// 排序／keep 決策用的權重：優先 raw 講話秒數，退回視窗秒數。
        var weight: Double {
            speechSeconds > 0 ? speechSeconds : embeddings.reduce(0) { $0 + $1.seconds }
        }

        var centroid: [Float] {
            VectorMath.weightedMean(embeddings.map { ($0.vector, $0.seconds) })
        }
    }

    public struct Cluster: Sendable {
        /// 屬於此 cluster 的（chunkIndex, label）組
        public var members: [(chunkIndex: Int, label: String)]
        /// 繼承自 MOSS 的代表標籤（時長最長成員）
        public var representativeLabel: String
        /// 時長加權 normalized centroid
        public var centroid: [Float]
        /// raw 講話秒數（不含停頓）
        public var totalSeconds: Double
    }

    /// 跨塊 evictee 要併進既有 cluster 的最低 cosine 相似度；不到就自成一組。
    static let crossChunkRejoinThreshold = 0.6

    public static func cluster(_ groups: [GroupInput]) -> [Cluster] {
        let nonEmpty = groups.filter { !$0.embeddings.isEmpty }
        guard !nonEmpty.isEmpty else { return [] }

        let chunkIndices = Set(nonEmpty.map(\.chunkIndex))
        if chunkIndices.count <= 1 {
            // 單塊：一 label 一 cluster，聲紋不參與分群
            return nonEmpty.map { makeCluster([$0]) }
        }

        // 多塊：KMeans over 全部視窗 embeddings
        let points = nonEmpty.flatMap { group in
            group.embeddings.map {
                (vector: $0.vector, seconds: $0.seconds, chunkIndex: group.chunkIndex,
                 label: group.label)
            }
        }
        let vectors = points.map(\.vector)

        let labelsPerChunk = Dictionary(grouping: nonEmpty, by: \.chunkIndex)
            .mapValues(\.count)
        let minK = labelsPerChunk.values.max() ?? 1
        let maxK = min(nonEmpty.count, labelsPerChunk.values.reduce(0, +))

        var bestAssignment: [Int] = []
        var bestScore = -Double.infinity
        var bestK = minK
        for k in minK...max(minK, maxK) {
            let assignment = kMeans(vectors: vectors, k: k)
            let score =
                k == 1 ? -0.5 : silhouetteScore(vectors: vectors, assignment: assignment, k: k)
            if score > bestScore {
                bestScore = score
                bestAssignment = assignment
                bestK = k
            }
        }

        // 每（chunk, label）組以「時長加權多數決」整組 snap 到某 cluster
        var groupVotes: [String: [Double]] = [:]  // "chunk|label" -> 每 cluster 累計秒數
        for (index, point) in points.enumerated() {
            let key = "\(point.chunkIndex)|\(point.label)"
            var votes = groupVotes[key] ?? [Double](repeating: 0, count: bestK)
            votes[bestAssignment[index]] += point.seconds
            groupVotes[key] = votes
        }

        var buckets = [[GroupInput]](repeating: [], count: bestK)
        for group in nonEmpty {
            let key = "\(group.chunkIndex)|\(group.label)"
            guard let votes = groupVotes[key],
                let winner = votes.indices.max(by: { votes[$0] < votes[$1] })
            else { continue }
            buckets[winner].append(group)
        }

        let memberLists = enforceCannotLink(buckets.filter { !$0.isEmpty })
        return memberLists.map { makeCluster($0) }.sorted { $0.totalSeconds > $1.totalSeconds }
    }

    /// 由一組成員 GroupInput 組出 Cluster：代表標籤取時長最長者、totalSeconds 為 raw 秒數加總。
    private static func makeCluster(_ members: [GroupInput]) -> Cluster {
        let weighted = members.flatMap { group in
            group.embeddings.map { ($0.vector, $0.seconds) }
        }
        let totalSpeech = members.reduce(0) { $0 + $1.speechSeconds }
        let representative =
            members.max(by: { $0.weight < $1.weight })?.label ?? members.first?.label ?? "S??"
        return Cluster(
            members: members.map { ($0.chunkIndex, $0.label) },
            representativeLabel: representative,
            centroid: VectorMath.weightedMean(weighted),
            totalSeconds: totalSpeech
        )
    }

    /// 同塊互斥：任何 cluster 不得含同一 chunk 的兩個標籤（塊內以 MOSS 為準）。
    /// 違規時保留時長最長者，其餘 evict——優先併入「不含該 chunk 且夠相似」的既有 cluster，
    /// 否則自成一組。聲紋因此只能跨塊牽線，永不推翻 MOSS 的塊內分群。
    static func enforceCannotLink(_ lists: [[GroupInput]]) -> [[GroupInput]] {
        var clusters = lists

        func centroid(of members: [GroupInput]) -> [Float] {
            VectorMath.weightedMean(members.flatMap { g in g.embeddings.map { ($0.vector, $0.seconds) } })
        }
        // 找第一個「同 chunk 出現 ≥2 個成員」的 (clusterIndex, chunkIndex)
        func firstViolation() -> (cluster: Int, chunk: Int)? {
            for (ci, members) in clusters.enumerated() {
                let counts = Dictionary(grouping: members, by: \.chunkIndex).mapValues(\.count)
                if let dup = counts.first(where: { $0.value > 1 }) {
                    return (ci, dup.key)
                }
            }
            return nil
        }

        while let violation = firstViolation() {
            let sameChunk = clusters[violation.cluster].filter { $0.chunkIndex == violation.chunk }
            // 保留時長最長者，其餘 evict
            let keeper = sameChunk.max(by: { $0.weight < $1.weight })
            let evictees = sameChunk.filter { $0 != keeper }
            clusters[violation.cluster].removeAll { member in
                evictees.contains(member)
            }
            for evictee in evictees {
                let evc = evictee.centroid
                var bestIndex: Int?
                var bestSim = -Double.infinity
                for (index, members) in clusters.enumerated()
                where !members.contains(where: { $0.chunkIndex == evictee.chunkIndex }) {
                    let sim = VectorMath.cosine(evc, centroid(of: members))
                    if sim > bestSim {
                        bestSim = sim
                        bestIndex = index
                    }
                }
                if let bestIndex, bestSim >= crossChunkRejoinThreshold {
                    clusters[bestIndex].append(evictee)
                } else {
                    clusters.append([evictee])
                }
            }
        }
        return clusters.filter { !$0.isEmpty }
    }

    // MARK: - KMeans（k-means++ 播種、固定種子求確定性）

    static func kMeans(vectors: [[Float]], k: Int, iterations: Int = 50) -> [Int] {
        guard k > 0, !vectors.isEmpty else { return [] }
        guard k > 1 else { return [Int](repeating: 0, count: vectors.count) }

        var rng = SeededGenerator(seed: 0x5EED)
        var centroids: [[Float]] = []
        centroids.append(vectors[Int(rng.next() % UInt64(vectors.count))])
        while centroids.count < k {
            let distances = vectors.map { vector in
                centroids.map { VectorMath.squaredDistance(vector, $0) }.min() ?? 0
            }
            let total = distances.reduce(0, +)
            if total <= 0 {
                centroids.append(vectors[Int(rng.next() % UInt64(vectors.count))])
                continue
            }
            var target = Double(rng.next() % 1_000_000) / 1_000_000 * total
            var chosen = vectors.count - 1
            for (index, distance) in distances.enumerated() {
                target -= distance
                if target <= 0 {
                    chosen = index
                    break
                }
            }
            centroids.append(vectors[chosen])
        }

        var assignment = [Int](repeating: 0, count: vectors.count)
        for _ in 0..<iterations {
            var changed = false
            for (index, vector) in vectors.enumerated() {
                var best = 0
                var bestDistance = Double.infinity
                for (clusterIndex, centroid) in centroids.enumerated() {
                    let distance = VectorMath.squaredDistance(vector, centroid)
                    if distance < bestDistance {
                        bestDistance = distance
                        best = clusterIndex
                    }
                }
                if assignment[index] != best {
                    assignment[index] = best
                    changed = true
                }
            }
            for clusterIndex in 0..<k {
                let members = vectors.indices.filter { assignment[$0] == clusterIndex }
                guard !members.isEmpty else { continue }
                centroids[clusterIndex] = VectorMath.weightedMean(
                    members.map { (vectors[$0], 1.0) })
            }
            if !changed { break }
        }
        return assignment
    }

    static func silhouetteScore(vectors: [[Float]], assignment: [Int], k: Int) -> Double {
        guard vectors.count > 1, k > 1 else { return -1 }
        var total: Double = 0
        var counted = 0
        for i in vectors.indices {
            var intra: Double = 0
            var intraCount = 0
            var interByCluster = [Double](repeating: 0, count: k)
            var interCounts = [Int](repeating: 0, count: k)
            for j in vectors.indices where j != i {
                let distance = VectorMath.squaredDistance(vectors[i], vectors[j]).squareRoot()
                if assignment[j] == assignment[i] {
                    intra += distance
                    intraCount += 1
                } else {
                    interByCluster[assignment[j]] += distance
                    interCounts[assignment[j]] += 1
                }
            }
            guard intraCount > 0 else { continue }
            let a = intra / Double(intraCount)
            var b = Double.infinity
            for cluster in 0..<k where cluster != assignment[i] && interCounts[cluster] > 0 {
                b = min(b, interByCluster[cluster] / Double(interCounts[cluster]))
            }
            guard b.isFinite else { continue }
            total += (b - a) / max(a, b)
            counted += 1
        }
        return counted > 0 ? total / Double(counted) : -1
    }

    /// 確定性偽隨機（KMeans 播種用；不能用系統隨機，測試要可重現）。
    struct SeededGenerator {
        private var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 16
        }
    }
}
