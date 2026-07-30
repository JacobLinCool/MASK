import CryptoKit
import Foundation

public enum EvidenceIO {
    public static func loadJSON<T: Decodable>(_ type: T.Type, from url: URL) throws -> T {
        try JSONDecoder().decode(type, from: Data(contentsOf: url))
    }

    public static func writeJSON<T: Encodable>(
        _ value: T,
        to url: URL,
        appendOnly: Bool = false
    ) throws {
        if appendOnly && FileManager.default.fileExists(atPath: url.path) {
            throw BenchmarkError.outputAlreadyExists(url.path)
        }
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(value).write(to: url, options: .atomic)
    }

    public static func sha256(file url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1_048_576), !chunk.isEmpty {
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func sha256(data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public static func now() -> String {
        ISO8601DateFormatter().string(from: Date())
    }

    public static func commandOutput(
        executable: String,
        arguments: [String],
        workingDirectory: URL? = nil
    ) -> (status: Int32, output: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.currentDirectoryURL = workingDirectory
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do {
            try process.run()
            process.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            return (
                process.terminationStatus,
                String(data: data, encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? "")
        } catch {
            return (-1, String(describing: error))
        }
    }
}

public enum BenchmarkError: LocalizedError {
    case invalidArgument(String)
    case invalidRTTM(String)
    case noEligibleRecording
    case insufficientDuration(actual: Double, required: Double)
    case insufficientSpeakers(actual: Int, required: Int)
    case tooManySpeakers(actual: Int, maximum: Int)
    case failedRawRecord(String)
    case outputAlreadyExists(String)

    public var errorDescription: String? {
        switch self {
        case .invalidArgument(let message): return "Invalid argument: \(message)"
        case .invalidRTTM(let message): return "Invalid RTTM: \(message)"
        case .noEligibleRecording: return "No RTTM satisfies the frozen selection rule"
        case .insufficientDuration(let actual, let required):
            return "Audio/reference duration \(actual)s is shorter than required \(required)s"
        case .insufficientSpeakers(let actual, let required):
            return "Reference has \(actual) speakers; at least \(required) are required"
        case .tooManySpeakers(let actual, let maximum):
            return "Evaluator supports at most \(maximum) speakers, received \(actual)"
        case .failedRawRecord(let message): return "Raw run failed: \(message)"
        case .outputAlreadyExists(let path):
            return "Append-only output already exists: \(path)"
        }
    }
}
