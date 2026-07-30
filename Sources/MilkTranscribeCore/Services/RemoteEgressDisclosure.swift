import Foundation
import MilkTranscribeData

/// 開啟遠端運算之後，會離開這台機器的資料種類。
///
/// MilkTranscribeCore 只提供結構與**實際會送出的內容**；面向使用者的文案由 App lane 依
/// `rawValue` 查自己的字串表，這一層不持有任何 UI 文字。
public enum RemoteEgressCategory: String, Sendable, Codable, CaseIterable, Equatable {
    /// 原始音訊，無損上傳，逐 chunk 送出。
    case audioChunks
    /// hotword prompt 內的人物姓名與別稱。
    case personNamesAndAliases
    /// hotword prompt 內的詞彙表啟用集。
    case vocabularyTerms
    /// 錄音識別碼與 chunk 時間範圍。
    case recordingIdentifier
    /// bearer token（僅送往該 host）。
    case bearerToken
}

/// 遠端端點的安全屬性。
///
/// MilkTranscribeCore 不能依賴 MilkTranscribeRemote（依賴方向是 MilkTranscribeRemote → MilkTranscribeCore），所以端點資訊
/// 用這個純型別跨層；`RemoteBackendConfiguration` → 這個型別的轉換寫在 MilkTranscribeRemote 側。
public struct RemoteEgressEndpoint: Sendable, Equatable {
    public var host: String
    /// scheme == https。
    public var isEncrypted: Bool
    /// 本機位址（127.0.0.0/8、::1、localhost、*.localhost）。
    public var isLoopback: Bool
    public var sendsBearerToken: Bool
    /// 對應 hotword policy：`false` 代表送出前會清空 `options.prompt`。
    public var sendsHotwords: Bool

    public init(
        host: String,
        isEncrypted: Bool,
        isLoopback: Bool,
        sendsBearerToken: Bool,
        sendsHotwords: Bool
    ) {
        self.host = host
        self.isEncrypted = isEncrypted
        self.isLoopback = isLoopback
        self.sendsBearerToken = sendsBearerToken
        self.sendsHotwords = sendsHotwords
    }
}

/// 「開啟遠端運算之後，哪些資料會離開本機」的完整告知內容。
///
/// `hotwords` 與 `prompt` 是**實際會送出的內容**而不是估計值：使用者要能逐字看到
/// 自己的人物名冊會被送到哪裡。資料送出去就收不回來，屬於破壞性且不可逆，
/// 因此開啟遠端運算必須是明示且已確認的使用者動作。
public struct RemoteEgressDisclosure: Sendable, Equatable {
    public struct Scene: Sendable, Equatable, Identifiable {
        public var id: String
        public var name: String
        /// 實際會送出的詞（人物姓名＋別稱 ∪ 詞彙表啟用集，已套 cap）。
        public var hotwords: [String]
        /// 其中源自人物姓名／別稱的數量。
        public var personNameCount: Int
        /// 實際會成為 `options.prompt` 的全文。nil＝該場景不貢獻 hotword。
        public var prompt: String?

        public init(
            id: String,
            name: String,
            hotwords: [String],
            personNameCount: Int,
            prompt: String?
        ) {
            self.id = id
            self.name = name
            self.hotwords = hotwords
            self.personNameCount = personNameCount
            self.prompt = prompt
        }
    }

    public var endpoint: RemoteEgressEndpoint
    /// 依 endpoint 實際會送出的項目（`sendsHotwords == false` 就不含人名／詞彙）。
    public var categories: [RemoteEgressCategory]
    public var scenes: [Scene]
    public var totalHotwordCount: Int

    public init(
        endpoint: RemoteEgressEndpoint,
        categories: [RemoteEgressCategory],
        scenes: [Scene],
        totalHotwordCount: Int
    ) {
        self.endpoint = endpoint
        self.categories = categories
        self.scenes = scenes
        self.totalHotwordCount = totalHotwordCount
    }
}

/// 組出告知內容。hotword 清單一律向 `HotwordPromptBuilder` 取得，**不得在此重算**。
public struct RemoteEgressDisclosureBuilder: Sendable {
    private let collections: CollectionRepository
    private let hotwordBuilder: HotwordPromptBuilder

    public init(database: AppDatabase) {
        self.collections = CollectionRepository(database)
        self.hotwordBuilder = HotwordPromptBuilder(database: database)
    }

    /// 全部場景（含預設場景）。設定頁用。
    public func disclosure(
        for endpoint: RemoteEgressEndpoint
    ) async throws -> RemoteEgressDisclosure {
        var sceneIds: [String?] = [nil]
        for collection in try await collections.list()
        where collection.id != CollectionRecord.defaultId {
            sceneIds.append(collection.id)
        }
        return try await disclosure(for: endpoint, collectionIds: sceneIds)
    }

    /// 單一場景。`nil` 解讀為預設場景（與 `HotwordPromptBuilder` 同一約定）。
    /// 錄音層級的告知用。
    public func disclosure(
        for endpoint: RemoteEgressEndpoint,
        collectionId: String?
    ) async throws -> RemoteEgressDisclosure {
        try await disclosure(for: endpoint, collectionIds: [collectionId])
    }

    private func disclosure(
        for endpoint: RemoteEgressEndpoint,
        collectionIds: [String?]
    ) async throws -> RemoteEgressDisclosure {
        var scenes: [RemoteEgressDisclosure.Scene] = []
        for collectionId in collectionIds {
            let sceneId = collectionId ?? CollectionRecord.defaultId
            let record = try await collections.fetch(id: sceneId)
            let hotwords = try await hotwordBuilder.hotwords(
                forCollection: collectionId)
            let personNames = try await hotwordBuilder.personNameCount(
                forCollection: collectionId)
            scenes.append(
                RemoteEgressDisclosure.Scene(
                    id: sceneId,
                    name: record?.name ?? sceneId,
                    hotwords: endpoint.sendsHotwords ? hotwords : [],
                    personNameCount: endpoint.sendsHotwords ? personNames : 0,
                    prompt: endpoint.sendsHotwords
                        ? try await hotwordBuilder.prompt(forCollection: collectionId)
                        : nil))
        }

        var categories: [RemoteEgressCategory] = [
            .audioChunks, .recordingIdentifier,
        ]
        if endpoint.sendsHotwords {
            if scenes.contains(where: { $0.personNameCount > 0 }) {
                categories.append(.personNamesAndAliases)
            }
            if scenes.contains(where: { $0.hotwords.count > $0.personNameCount }) {
                categories.append(.vocabularyTerms)
            }
        }
        if endpoint.sendsBearerToken {
            categories.append(.bearerToken)
        }

        return RemoteEgressDisclosure(
            endpoint: endpoint,
            categories: categories,
            scenes: scenes,
            totalHotwordCount: scenes.reduce(0) { $0 + $1.hotwords.count })
    }
}
