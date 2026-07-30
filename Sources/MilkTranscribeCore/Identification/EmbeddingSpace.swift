import Foundation
import MilkTranscribeData

/// 聲紋空間：把人物名下的 embedding（全部視窗＋入選聲紋＋centroid）PCA 到 3D，
/// 供 UI／API 畫可旋轉的散點圖比較人物間的分布差異。
public struct EmbeddingSpacePoint: Sendable, Codable, Identifiable {
    public enum Kind: String, Sendable, Codable {
        /// 該人物名下 cluster 的一般視窗 embedding（未入選聲紋）
        case window
        /// 入選為人物聲紋的樣本
        case voiceprint
        /// 人物 centroid（全部聲紋的加權平均，比對時的代表點）
        case centroid
    }

    public var id: String
    public var kind: Kind
    public var x: Double
    public var y: Double
    public var z: Double
    /// 視窗秒數（quality；centroid 為 0）
    public var seconds: Double
    public var recordingId: String?

    public init(
        id: String, kind: Kind, x: Double, y: Double, z: Double,
        seconds: Double, recordingId: String?
    ) {
        self.id = id
        self.kind = kind
        self.x = x
        self.y = y
        self.z = z
        self.seconds = seconds
        self.recordingId = recordingId
    }
}

public struct EmbeddingSpaceSeries: Sendable, Codable, Identifiable {
    /// personId
    public var id: String
    public var name: String
    public var colorHex: String?
    public var points: [EmbeddingSpacePoint]

    public init(id: String, name: String, colorHex: String?, points: [EmbeddingSpacePoint]) {
        self.id = id
        self.name = name
        self.colorHex = colorHex
        self.points = points
    }
}

public struct EmbeddingSpaceResult: Sendable, Codable {
    /// Every point in this projection belongs to this one embedding space.
    public var modelId: String?
    public var series: [EmbeddingSpaceSeries]
    /// PC1–PC3 各自解釋的變異比例
    public var varianceExplained: [Double]

    public init(
        modelId: String? = nil,
        series: [EmbeddingSpaceSeries],
        varianceExplained: [Double]
    ) {
        self.modelId = modelId
        self.series = series
        self.varianceExplained = varianceExplained
    }
}

extension IdentityService {

    /// 選定人物的聲紋空間。personIds 為空＝全部未封存人物。
    /// PCA 對「全部入圍向量」一起 fit，人物間的相對距離才有意義。
    public func embeddingSpace(personIds: [String]) async throws -> EmbeddingSpaceResult {
        let pool: [PersonRecord]
        if personIds.isEmpty {
            pool = try await persons.list()
        } else {
            var fetched: [PersonRecord] = []
            for id in personIds {
                if let person = try await persons.fetch(id: id) { fetched.append(person) }
            }
            pool = fetched
        }
        guard !pool.isEmpty else {
            return EmbeddingSpaceResult(series: [], varianceExplained: [])
        }

        let windowRows = try await speakers.embeddingRows(personIds: pool.map(\.id))
        let windowsByPerson = Dictionary(grouping: windowRows, by: \.personId)
        var printsByPerson: [String: [VoiceprintRecord]] = [:]
        for person in pool {
            printsByPerson[person.id] = try await persons.voiceprints(
                personId: person.id)
        }

        let centroidModelIds = Set(
            pool.compactMap(\.centroidModelId)
                .filter { $0 != ModelIdentifier.legacy })
        let voiceprintModelIds = Set(
            printsByPerson.values.flatMap { $0 }.map(\.modelId)
                .filter { $0 != ModelIdentifier.legacy })
        let windowModelIds = Set(
            windowRows.map(\.modelId)
                .filter { $0 != ModelIdentifier.legacy })
        let selectedModelIds =
            !centroidModelIds.isEmpty ? centroidModelIds
            : (!voiceprintModelIds.isEmpty ? voiceprintModelIds : windowModelIds)
        guard selectedModelIds.count <= 1 else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        guard let modelId = selectedModelIds.first else {
            return EmbeddingSpaceResult(
                series: [], varianceExplained: [])
        }
        try ModelIdentifier.requireCurrent(modelId)

        // 收集向量與點描述（座標 PCA 後回填）
        var vectors: [[Float]] = []
        struct Pending {
            var personId: String
            var point: EmbeddingSpacePoint  // x/y/z 先放 0
        }
        var pendings: [Pending] = []

        for person in pool {
            let prints = (printsByPerson[person.id] ?? [])
                .filter { $0.modelId == modelId }
            let voiceprintSegmentIds = Set(prints.compactMap(\.sourceSegmentId))
            var coveredVoiceprintSegments = Set<String>()

            for row in windowsByPerson[person.id] ?? []
            where row.modelId == modelId {
                guard let vector = EmbeddingCodec.decode(row.embedding, dims: row.dims) else {
                    continue
                }
                let isVoiceprint = voiceprintSegmentIds.contains(row.segmentId)
                if isVoiceprint { coveredVoiceprintSegments.insert(row.segmentId) }
                vectors.append(vector)
                pendings.append(
                    Pending(
                        personId: person.id,
                        point: EmbeddingSpacePoint(
                            id: "w-\(row.segmentId)",
                            kind: isVoiceprint ? .voiceprint : .window,
                            x: 0, y: 0, z: 0,
                            seconds: row.windowSeconds,
                            recordingId: row.recordingId)))
            }

            // 來源已刪或 cluster 已改指的聲紋：仍是身分的一部分，單獨畫出
            for print in prints {
                if let sourceId = print.sourceSegmentId,
                    coveredVoiceprintSegments.contains(sourceId)
                {
                    continue
                }
                guard let vector = EmbeddingCodec.decode(print.embedding, dims: print.dims)
                else { continue }
                vectors.append(vector)
                pendings.append(
                    Pending(
                        personId: person.id,
                        point: EmbeddingSpacePoint(
                            id: "v-\(print.id)",
                            kind: .voiceprint,
                            x: 0, y: 0, z: 0,
                            seconds: print.quality,
                            recordingId: print.sourceRecordingId)))
            }

            if person.centroidModelId == modelId,
                let data = person.centroid,
                let vector = EmbeddingCodec.decode(data, dims: person.dims ?? 256)
            {
                vectors.append(vector)
                pendings.append(
                    Pending(
                        personId: person.id,
                        point: EmbeddingSpacePoint(
                            id: "c-\(person.id)",
                            kind: .centroid,
                            x: 0, y: 0, z: 0,
                            seconds: 0,
                            recordingId: nil)))
            }
        }

        guard Set(vectors.map(\.count)).count <= 1 else {
            throw MilkTranscribeDataError.inconsistentModelIdentifiers
        }
        let projection = PCAProjector.project(vectors, components: 3)
        for (index, coords) in projection.coordinates.enumerated() {
            pendings[index].point.x = coords.count > 0 ? coords[0] : 0
            pendings[index].point.y = coords.count > 1 ? coords[1] : 0
            pendings[index].point.z = coords.count > 2 ? coords[2] : 0
        }

        let pointsByPerson = Dictionary(grouping: pendings, by: \.personId)
        let series = pool.compactMap { person -> EmbeddingSpaceSeries? in
            guard let pendings = pointsByPerson[person.id], !pendings.isEmpty else {
                return nil
            }
            return EmbeddingSpaceSeries(
                id: person.id,
                name: person.name,
                colorHex: person.colorHex,
                points: pendings.map(\.point))
        }
        return EmbeddingSpaceResult(
            modelId: modelId,
            series: series, varianceExplained: projection.varianceExplained)
    }
}
