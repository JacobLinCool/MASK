import Darwin
import Foundation
import MilkTranscribeDiarizationBenchmarkKit

@main
struct MilkTranscribeDiarizationBenchmarkCommand {
    static func main() async {
        do {
            try await execute()
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            FileHandle.standardError.write(Data("error: \(message)\n".utf8))
            exit(1)
        }
    }

    private static func execute() async throws {
        let rawArguments = Array(CommandLine.arguments.dropFirst())
        guard let command = rawArguments.first else {
            printUsage()
            throw BenchmarkError.invalidArgument("missing command")
        }
        let arguments = try NamedArguments(Array(rawArguments.dropFirst()))
        let commandText = CommandLine.arguments.joined(separator: " ")

        switch command {
        case "select":
            let configURL = try arguments.url("config")
            let config = try EvidenceIO.loadJSON(
                DiarizationBenchmarkConfig.self, from: configURL)
            let selection = try RTTM.select(
                config: config,
                directory: try arguments.url("rttm-directory"),
                configURL: configURL)
            let outputURL = try arguments.url("output")
            try EvidenceIO.writeJSON(selection, to: outputURL, appendOnly: true)
            print(selection.sources.map(\.recordingId).joined(separator: ","))

        case "select-holdout":
            let configURL = try arguments.url("config")
            let config = try EvidenceIO.loadJSON(
                DiarizationBenchmarkConfig.self, from: configURL)
            let selection = try RTTM.selectDistinctHoldout(
                config: config,
                directory: try arguments.url("rttm-directory"),
                configURL: configURL,
                developmentSelectionURL: try arguments.url("development-selection"))
            let outputURL = try arguments.url("output")
            try EvidenceIO.writeJSON(selection, to: outputURL, appendOnly: true)
            print(selection.sources.map(\.recordingId).joined(separator: ","))

        case "compose-rttm":
            try RTTM.compose(
                selectionURL: try arguments.url("selection"),
                outputURL: try arguments.url("output"),
                durationSeconds: try arguments.optionalDouble("duration-seconds") ?? 3600)

        case "manifest":
            try PreparationManifest.build(
                configURL: try arguments.url("config"),
                selectionURL: try arguments.url("selection"),
                sourceAudioDirectory: try arguments.url("source-audio-directory"),
                compositeAudioURL: try arguments.url("composite-audio"),
                compositeRTTMURL: try arguments.url("composite-rttm"),
                outputURL: try arguments.url("output"),
                preparationCommand: try arguments.string("preparation-command"),
                sourceURLTemplate: try arguments.string("source-url-template"))

        case "run":
            let configURL = try arguments.url("config")
            let config = try EvidenceIO.loadJSON(
                DiarizationBenchmarkConfig.self, from: configURL)
            try await BenchmarkRunner.run(
                configURL: configURL,
                engineConfigURL: try arguments.url("engine-config"),
                audioURL: try arguments.url("audio"),
                rttmURL: try arguments.url("rttm"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId: arguments.optionalString("attempt-id") ?? "1",
                limitSeconds: try arguments.optionalDouble("limit-seconds")
                    ?? config.durationSeconds,
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath))

        case "transcribe-moss":
            try await MossTranscriptRunner.run(
                configURL: try arguments.url("config"),
                audioURL: try arguments.url("audio"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId: arguments.optionalString("attempt-id") ?? "1",
                chunkDurationSeconds: try arguments.optionalDouble("chunk-duration-seconds")
                    ?? 1800,
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath))

        case "probe-moss-local-purity":
            try await MossLocalPurityProbeRunner.run(
                configURL: try arguments.url("config"),
                architectureConfigURL: try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                sourceTranscriptURL: try arguments.url("source-transcript"),
                resumeRawURL: arguments.optionalURL("resume-raw"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId: arguments.optionalString("attempt-id") ?? "1",
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath))

        case "score-moss-speaker-path-development":
            try MossSpeakerPathDevelopmentScorer.score(
                configURL: try arguments.url("config"),
                inferenceRawURL: try arguments.url("inference-raw"),
                referenceRTTMURL: try arguments.url("reference-rttm"),
                outputURL: try arguments.url("output"))

        case "reinterpret-moss-deferred-boundaries":
            try await MossDeferredBoundaryReinterpretationRunner.run(
                configURL: try arguments.url("config"),
                architectureConfigURL:
                    try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                sourceTranscriptURL:
                    try arguments.url("source-transcript"),
                montageCheckpointDirectoryURL:
                    try arguments.url("montage-checkpoint-directory"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId:
                    arguments.optionalString("attempt-id") ?? "1",
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(
                        fileURLWithPath:
                            FileManager.default.currentDirectoryPath))

        case "infer-moss-observer-window":
            try await MossObserverWindowInferenceRunner.run(
                configURL: try arguments.url("config"),
                architectureConfigURL:
                    try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                windowIndex: try arguments.int("window-index"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId:
                    arguments.optionalString("attempt-id") ?? "1",
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(
                        fileURLWithPath:
                            FileManager.default.currentDirectoryPath))

        case "aggregate-moss-observer-paths":
            try MossObserverPathAggregationRunner.run(
                configURL: try arguments.url("config"),
                architectureConfigURL:
                    try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                canonicalRawURL:
                    try arguments.url("canonical-raw"),
                firstObserverTranscriptURL:
                    try arguments.url("first-observer-transcript"),
                secondObserverRawURL:
                    try arguments.url("second-observer-raw"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId:
                    arguments.optionalString("attempt-id") ?? "1",
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(
                        fileURLWithPath:
                            FileManager.default.currentDirectoryPath))

        case "continue-moss-global-path-audit":
            try await MossGlobalPathAuditContinuationRunner.run(
                configURL: try arguments.url("config"),
                architectureConfigURL:
                    try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                multiContextRawURL:
                    try arguments.url("multi-context-raw"),
                resumeRawURL: arguments.optionalURL("resume-raw"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId:
                    arguments.optionalString("attempt-id") ?? "1",
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(
                        fileURLWithPath:
                            FileManager.default.currentDirectoryPath))

        case "continue-moss-anchored-context-path":
            try await MossAnchoredContextContinuationRunner.run(
                configURL: try arguments.url("config"),
                architectureConfigURL:
                    try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                multiContextRawURL:
                    try arguments.url("multi-context-raw"),
                resumeRawURL: arguments.optionalURL("resume-raw"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId:
                    arguments.optionalString("attempt-id") ?? "1",
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(
                        fileURLWithPath:
                            FileManager.default.currentDirectoryPath))

        case "continue-moss-speaker-path":
            try await MossSpeakerPathContinuationRunner.run(
                configURL: try arguments.url("config"),
                architectureConfigURL:
                    try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                localPurityRawURL:
                    try arguments.url("local-purity-raw"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId:
                    arguments.optionalString("attempt-id") ?? "1",
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(
                        fileURLWithPath:
                            FileManager.default.currentDirectoryPath))

        case "run-attribution":
            let configURL = try arguments.url("config")
            let config = try EvidenceIO.loadJSON(
                DiarizationBenchmarkConfig.self, from: configURL)
            try await HybridBenchmarkRunner.run(
                configURL: configURL,
                architectureConfigURL: try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                transcriptSourceAudioURL: arguments.optionalURL("transcript-source-audio"),
                transcriptURL: try arguments.url("transcript"),
                rttmURL: try arguments.url("rttm"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId: arguments.optionalString("attempt-id") ?? "1",
                limitSeconds: try arguments.optionalDouble("limit-seconds")
                    ?? config.durationSeconds,
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath))

        case "run-lseend":
            let configURL = try arguments.url("config")
            let config = try EvidenceIO.loadJSON(
                DiarizationBenchmarkConfig.self, from: configURL)
            try await EndToEndBenchmarkRunner.run(
                configURL: configURL,
                architectureConfigURL: try arguments.url("architecture-config"),
                audioURL: try arguments.url("audio"),
                rttmURL: try arguments.url("rttm"),
                outputURL: try arguments.url("output"),
                runId: try arguments.string("run-id"),
                attemptId: arguments.optionalString("attempt-id") ?? "1",
                limitSeconds: try arguments.optionalDouble("limit-seconds")
                    ?? config.durationSeconds,
                workspaceURL: arguments.optionalURL("workspace")
                    ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath))

        case "transform":
            try CanonicalTransform.build(
                configURL: try arguments.url("config"),
                rawURL: try arguments.url("raw"),
                outputDirectory: try arguments.url("output-directory"),
                command: commandText)

        case "score-rttm":
            try RTTMScoring.score(
                acceptanceURL: try arguments.url("acceptance"),
                recipeURL: try arguments.url("recipe"),
                modelURL: try arguments.url("model"),
                inferenceManifestURL: try arguments.url("inference-manifest"),
                audioURL: try arguments.url("audio"),
                referenceRTTMURL: try arguments.url("reference-rttm"),
                hypothesisRTTMURL: try arguments.url("hypothesis-rttm"),
                outputURL: try arguments.url("output"),
                recordingId: try arguments.string("recording-id"),
                language: try arguments.string("language"),
                attemptId: arguments.optionalString("attempt-id") ?? "1")

        case "report":
            try ReportGenerator.generate(
                configURL: try arguments.url("config"),
                tablesDirectory: try arguments.url("tables-directory"),
                outputDirectory: try arguments.url("output-directory"),
                command: commandText)

        case "help", "--help", "-h":
            printUsage()

        default:
            printUsage()
            throw BenchmarkError.invalidArgument("unknown command \(command)")
        }
    }

    private static func printUsage() {
        print(
            """
            mask-diarization-benchmark select \\
              --config CONFIG --rttm-directory DIR --output SELECTION.json

            mask-diarization-benchmark select-holdout \\
              --config CONFIG --rttm-directory DIR --development-selection SELECTION.json \\
              --output HOLDOUT.json

            mask-diarization-benchmark run \\
              --config CONFIG --engine-config ENGINE.json \\
              --audio AUDIO.wav --rttm REF.rttm --output RAW.json \\
              --run-id ID [--attempt-id 1] [--limit-seconds 3600] [--workspace PATH]

            mask-diarization-benchmark transcribe-moss \\
              --config CONFIG --audio AUDIO.wav --output TRANSCRIPT.json \\
              --run-id ID [--attempt-id 1] [--chunk-duration-seconds 1800] \\
              [--workspace PATH]

            mask-diarization-benchmark probe-moss-local-purity \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --source-transcript TRANSCRIPT.json \\
              --output RAW.json --run-id ID [--attempt-id 1] [--workspace PATH]
              [--resume-raw PRIOR_RAW.json]

            mask-diarization-benchmark score-moss-speaker-path-development \\
              --config CONFIG --inference-raw RAW.json --reference-rttm REF.rttm \\
              --output SCORE.json

            mask-diarization-benchmark reinterpret-moss-deferred-boundaries \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --source-transcript TRANSCRIPT.json \\
              --montage-checkpoint-directory DIR --output RAW.json \\
              --run-id ID [--attempt-id 1] [--workspace PATH]

            mask-diarization-benchmark infer-moss-observer-window \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --window-index 2 --output OBSERVER.json \\
              --run-id ID [--attempt-id 1] [--workspace PATH]

            mask-diarization-benchmark aggregate-moss-observer-paths \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --canonical-raw RAW.json \\
              --first-observer-transcript TRANSCRIPT.json \\
              --second-observer-raw OBSERVER.json --output PATH_RAW.json \\
              --run-id ID [--attempt-id 1] [--workspace PATH]

            mask-diarization-benchmark continue-moss-global-path-audit \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --multi-context-raw PATH_RAW.json \\
              --output GLOBAL_RAW.json --run-id ID [--attempt-id 1] \\
              [--resume-raw PRIOR_RAW.json] [--workspace PATH]

            mask-diarization-benchmark continue-moss-anchored-context-path \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --multi-context-raw PATH_RAW.json \\
              --output ANCHORED_RAW.json --run-id ID [--attempt-id 1] \\
              [--resume-raw PRIOR_RAW.json] [--workspace PATH]

            mask-diarization-benchmark continue-moss-speaker-path \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --local-purity-raw RAW.json \\
              --output PATH_RAW.json --run-id ID [--attempt-id 1] \\
              [--workspace PATH]

            mask-diarization-benchmark run-attribution \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --transcript TRANSCRIPT.json --rttm REF.rttm \\
              --output RAW.json --run-id ID [--attempt-id 1] \\
              [--transcript-source-audio SOURCE.wav] [--limit-seconds 3600] \\
              [--workspace PATH]

            mask-diarization-benchmark run-lseend \\
              --config CONFIG --architecture-config ARCHITECTURE.json \\
              --audio AUDIO.wav --rttm REF.rttm --output RAW.json --run-id ID \\
              [--attempt-id 1] [--limit-seconds 3600] [--workspace PATH]

            mask-diarization-benchmark compose-rttm \\
              --selection SELECTION.json --output COMPOSITE.rttm [--duration-seconds 3600]

            mask-diarization-benchmark score-rttm
              --acceptance ACCEPTANCE.json --recipe RECIPE.json --model MODEL.tar
              --inference-manifest INFER.jsonl --audio AUDIO.wav
              --reference-rttm REF.rttm --hypothesis-rttm HYP.rttm
              --recording-id ID --language zh|en --output SCORE.json [--attempt-id 1]

            mask-diarization-benchmark manifest \\
              --config CONFIG --selection SELECTION.json --source-audio-directory DIR \\
              --composite-audio AUDIO.wav --composite-rttm REF.rttm --output MANIFEST.json \\
              --preparation-command COMMAND --source-url-template TEMPLATE

            mask-diarization-benchmark transform \\
              --config CONFIG --raw RAW.json --output-directory DIR

            mask-diarization-benchmark report \\
              --config CONFIG --tables-directory DIR --output-directory DIR
            """)
    }
}

private struct NamedArguments {
    private var values: [String: String] = [:]

    init(_ arguments: [String]) throws {
        guard arguments.count.isMultiple(of: 2) else {
            throw BenchmarkError.invalidArgument("options must be --name value pairs")
        }
        var index = 0
        while index < arguments.count {
            let name = arguments[index]
            guard name.hasPrefix("--"), name.count > 2 else {
                throw BenchmarkError.invalidArgument("expected option name, received \(name)")
            }
            let key = String(name.dropFirst(2))
            guard values[key] == nil else {
                throw BenchmarkError.invalidArgument("duplicate --\(key)")
            }
            values[key] = arguments[index + 1]
            index += 2
        }
    }

    func string(_ name: String) throws -> String {
        guard let value = values[name], !value.isEmpty else {
            throw BenchmarkError.invalidArgument("missing --\(name)")
        }
        return value
    }

    func optionalString(_ name: String) -> String? { values[name] }

    func url(_ name: String) throws -> URL {
        URL(fileURLWithPath: try string(name)).standardizedFileURL
    }

    func optionalURL(_ name: String) -> URL? {
        values[name].map { URL(fileURLWithPath: $0).standardizedFileURL }
    }

    func optionalDouble(_ name: String) throws -> Double? {
        guard let raw = values[name] else { return nil }
        guard let value = Double(raw), value.isFinite, value > 0 else {
            throw BenchmarkError.invalidArgument("--\(name) must be a positive number")
        }
        return value
    }

    func int(_ name: String) throws -> Int {
        let raw = try string(name)
        guard let value = Int(raw) else {
            throw BenchmarkError.invalidArgument(
                "--\(name) must be an integer")
        }
        return value
    }
}
