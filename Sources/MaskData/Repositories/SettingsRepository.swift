import Foundation
import GRDB

public struct SettingsRepository: Sendable {
    public enum Key {
        public static let serverPort = "server.port"
        public static let serverToken = "server.token"
        public static let identifyAutoThreshold = "identify.autoThreshold"
        public static let identifySuggestThreshold = "identify.suggestThreshold"
        public static let postprocessDefaultChain = "postprocess.defaultChain"
        public static let summaryProvider = "summary.provider"
        public static let onboardingCompleted = "onboarding.completed"
        public static let remoteTranscriptionEnabled = "compute.transcription.remote.enabled"
        public static let remoteTranscriptionURL = "compute.transcription.remote.url"
        public static let remoteTranscriptionToken = "compute.transcription.remote.token"
        public static let remoteTranscriptionModelId = "compute.transcription.remote.modelId"
    }

    private let db: AppDatabase

    public init(_ db: AppDatabase) {
        self.db = db
    }

    public func get(_ key: String) async throws -> String? {
        try await db.reader.read {
            try SettingRecord.fetchOne($0, key: key)?.value
        }
    }

    public func set(_ key: String, _ value: String?) async throws {
        try await db.writer.write { database in
            if let value {
                try SettingRecord(key: key, value: value).save(database)
            } else {
                _ = try SettingRecord.deleteOne(database, key: key)
            }
        }
    }

    /// Atomically applies a related settings group so readers never observe a
    /// half-written backend configuration.
    public func set(_ values: [String: String?]) async throws {
        try await db.writer.write { database in
            for (key, value) in values {
                if let value {
                    try SettingRecord(key: key, value: value).save(database)
                } else {
                    _ = try SettingRecord.deleteOne(database, key: key)
                }
            }
        }
    }

    public func double(_ key: String, default defaultValue: Double) async throws -> Double {
        guard let raw = try await get(key), let value = Double(raw) else { return defaultValue }
        return value
    }

    public func int(_ key: String, default defaultValue: Int) async throws -> Int {
        guard let raw = try await get(key), let value = Int(raw) else { return defaultValue }
        return value
    }
}
