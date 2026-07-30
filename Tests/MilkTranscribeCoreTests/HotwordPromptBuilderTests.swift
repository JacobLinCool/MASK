import Foundation
import Testing

@testable import MilkTranscribeCore
import MilkTranscribeData

@Suite("HotwordPromptBuilder")
struct HotwordPromptBuilderTests {

    private func makeDB() async throws -> AppDatabase {
        let db = try AppDatabase.inMemory()
        _ = try await CollectionRepository(db).ensureDefaultScene()
        return db
    }

    @Test("空場景 → nil（維持模型預設 prompt）")
    func emptySceneReturnsNil() async throws {
        let db = try await makeDB()
        let builder = HotwordPromptBuilder(database: db)
        #expect(try await builder.prompt(forCollection: nil) == nil)
    }

    @Test("預設場景用 self 人物的名字＋別稱當 hotword")
    func defaultSceneUsesSelfPerson() async throws {
        let db = try await makeDB()
        try await PersonRepository(db).insert(
            PersonRecord(name: "振可", aliases: ["小前", "阿前"], isSelf: true))
        let builder = HotwordPromptBuilder(database: db)
        let prompt = try #require(try await builder.prompt(forCollection: nil))
        #expect(prompt.hasPrefix(HotwordPromptBuilder.instruction))
        #expect(prompt.contains("Hotwords: "))
        for term in ["振可", "小前", "阿前"] {
            #expect(prompt.contains(term))
        }
    }

    @Test("預設場景納入詞彙表，但不納入非 self 的其他人物")
    func defaultSceneVocabularyButNotOthers() async throws {
        let db = try await makeDB()
        try await PersonRepository(db).insert(PersonRecord(name: "路人甲"))  // 非 self
        try await VocabularyRepository(db).add(
            collectionId: CollectionRecord.defaultId, term: "易用性評估")
        let builder = HotwordPromptBuilder(database: db)
        let prompt = try #require(try await builder.prompt(forCollection: nil))
        #expect(prompt.contains("易用性評估"))
        #expect(!prompt.contains("路人甲"), "預設場景不應餵入非 self 的其他人物")
    }

    @Test("具體場景用預加成員名字，且不落到 self")
    func specificSceneUsesMembers() async throws {
        let db = try await makeDB()
        let persons = PersonRepository(db)
        try await persons.insert(PersonRecord(id: "me", name: "我", isSelf: true))
        try await persons.insert(PersonRecord(id: "p1", name: "王小明", aliases: ["小明"]))
        let collections = CollectionRepository(db)
        try await collections.insert(CollectionRecord(id: "team", name: "工作"))
        try await collections.setMembers(collectionId: "team", personIds: ["p1"])
        let builder = HotwordPromptBuilder(database: db)
        let prompt = try #require(try await builder.prompt(forCollection: "team"))
        #expect(prompt.contains("王小明"))
        #expect(prompt.contains("小明"))
        #expect(!prompt.contains("我"), "具體場景成員不含 self")
    }

    @Test("normalize：去空白、去重（不分大小寫）、截到上限")
    func normalizeDedupAndCap() {
        let out = HotwordPromptBuilder.normalize(
            ["  京都 ", "京都", "Kyoto", "kyoto", "", "神户"], cap: 3)
        #expect(out == ["京都", "Kyoto", "神户"])
    }
}
