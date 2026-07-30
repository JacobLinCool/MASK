import Foundation
import GRDB

public struct JobRepository: Sendable {
    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func insert(_ job: JobRecord) async throws {
        try await db.writer.write { try job.insert($0) }
    }

    public func fetch(id: String) async throws -> JobRecord? {
        try await db.reader.read { try JobRecord.fetchOne($0, key: id) }
    }

    public func list(limit: Int = 100) async throws -> [JobRecord] {
        try await db.reader.read {
            try JobRecord
                .order(Column("createdAt").desc)
                .limit(limit)
                .fetchAll($0)
        }
    }

    /// 崩潰恢復用：抓出指定 session cutoff 以前建立的未完成 jobs。
    ///
    /// `createdBefore` 為 nil 時回傳全部，供任務列表與明確的維運操作使用。
    public func unfinished(createdBefore: Date? = nil) async throws -> [JobRecord] {
        try await db.reader.read {
            var request = JobRecord
                .filter(!["done", "failed", "canceled"].contains(Column("state")))
            if let createdBefore {
                request = request.filter(Column("createdAt") < createdBefore)
            }
            return try request.fetchAll($0)
        }
    }

    /// 清除所有已結束（完成／失敗／取消）的 job，回傳刪除筆數。
    @discardableResult
    public func deleteFinished() async throws -> Int {
        try await db.writer.write { database in
            try JobRecord
                .filter(["done", "failed", "canceled"].contains(Column("state")))
                .deleteAll(database)
        }
    }

    public func updateState(
        id: String,
        state: JobRecord.State,
        stage: String? = nil,
        progress: Double? = nil,
        error: String? = nil
    ) async throws {
        try await db.writer.write { database in
            var assignments: [String] = ["state = :state"]
            var arguments: [String: (any DatabaseValueConvertible)?] = [
                "id": id, "state": state.rawValue,
            ]
            if let stage {
                assignments.append("stage = :stage")
                arguments["stage"] = stage
            }
            if let progress {
                assignments.append("progress = :progress")
                arguments["progress"] = progress
            }
            if let error {
                assignments.append("error = :error")
                arguments["error"] = error
            }
            if state != .queued, !state.isTerminal {
                // 任何開始執行的狀態都補 startedAt（只在第一次設定）
                assignments.append("startedAt = COALESCE(startedAt, :startedAt)")
                arguments["startedAt"] = Date()
            }
            if state.isTerminal {
                assignments.append("finishedAt = :finishedAt")
                arguments["finishedAt"] = Date()
            }
            try database.execute(
                sql: "UPDATE jobs SET \(assignments.joined(separator: ", ")) WHERE id = :id",
                arguments: StatementArguments(arguments)
            )
        }
    }

    public func updateProgress(id: String, progress: Double) async throws {
        try await db.writer.write {
            try $0.execute(
                sql: "UPDATE jobs SET progress = ? WHERE id = ?",
                arguments: [progress, id]
            )
        }
    }
}
