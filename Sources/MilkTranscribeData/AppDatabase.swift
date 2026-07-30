import Foundation
import GRDB

/// MILK Transcribe 的 SQLite 資料庫入口。App、CLI、測試共用同一套 migrations。
public struct AppDatabase: Sendable {
    public let writer: any DatabaseWriter

    public var reader: any DatabaseReader { writer }

    /// 開啟（或建立）磁碟上的資料庫。
    public init(path: URL) throws {
        try FileManager.default.createDirectory(
            at: path.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        var config = Configuration()
        config.foreignKeysEnabled = true
        // App 與 CLI 會同時開同一個檔案。預設的 .immediateError 會讓另一端只要正在寫，
        // 這一端就立刻收到 SQLITE_BUSY；改成短暫重試等對方 commit。
        // （唯讀連線由 GRDB 的 DatabasePool 自己補上 .timeout(10)。）
        config.busyMode = .timeout(5)
        let pool = try DatabasePool(path: path.path, configuration: config)
        self.writer = pool
        try Migrations.migrator.migrate(pool)
    }

    /// 測試用 in-memory 資料庫。
    public static func inMemory() throws -> AppDatabase {
        try AppDatabase(queue: DatabaseQueue())
    }

    private init(queue: DatabaseQueue) throws {
        self.writer = queue
        try Migrations.migrator.migrate(queue)
    }

    /// 預設位置：~/Library/Application Support/MILK Transcribe/milk-transcribe.sqlite
    public static func defaultPath() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("MILK Transcribe/milk-transcribe.sqlite")
    }

    /// App 管理的檔案（音訊副本、peaks）存放目錄。
    public static func defaultDataDirectory() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("MILK Transcribe")
    }
}
