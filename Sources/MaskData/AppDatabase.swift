import Foundation
import GRDB

/// MASK 的 SQLite 資料庫入口。App、CLI、測試共用同一套 migrations。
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

    /// 預設位置：~/Library/Application Support/MASK/mask.sqlite
    public static func defaultPath() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("MASK/mask.sqlite")
    }

    /// App 管理的檔案（音訊副本、peaks）存放目錄。
    public static func defaultDataDirectory() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("MASK")
    }
}
