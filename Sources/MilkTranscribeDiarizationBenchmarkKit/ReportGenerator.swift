import Foundation

public struct ReportManifest: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var generatedAt: String
    public var analysisCommand: String
    public var inputSHA256: [String: String]
    public var outputSHA256: [String: String]
    public var panelId: String
    public var metricNames: [String]
}

public enum ReportGenerator {
    public static func generate(
        configURL: URL,
        tablesDirectory: URL,
        outputDirectory: URL,
        command: String
    ) throws {
        let config = try EvidenceIO.loadJSON(DiarizationBenchmarkConfig.self, from: configURL)
        let runURL = tablesDirectory.appendingPathComponent("run.json")
        let metricsURL = tablesDirectory.appendingPathComponent("metrics.json")
        let speakersURL = tablesDirectory.appendingPathComponent("speakers.json")
        let canonicalManifestURL = tablesDirectory.appendingPathComponent("MANIFEST.json")
        let run = try EvidenceIO.loadJSON(CanonicalRun.self, from: runURL)
        let metrics = try EvidenceIO.loadJSON([CanonicalMetric].self, from: metricsURL)
        let speakers = try EvidenceIO.loadJSON([SpeakerEvaluation].self, from: speakersURL)
        let canonicalManifest = try EvidenceIO.loadJSON(
            CanonicalManifest.self, from: canonicalManifestURL)

        try FileManager.default.createDirectory(
            at: outputDirectory, withIntermediateDirectories: true)
        let reportURL = outputDirectory.appendingPathComponent("REPORT.md")
        let evidenceURL = outputDirectory.appendingPathComponent("claim_evidence.md")
        let manifestURL = outputDirectory.appendingPathComponent("MANIFEST.json")

        let primary = metrics.first { $0.name == config.primaryMetric }
        let passed = run.status == .succeeded && primary?.passed == true
        let report = makeReport(
            config: config, run: run, metrics: metrics, speakers: speakers, passed: passed)
        try report.data(using: .utf8)?.write(to: reportURL, options: .atomic)

        let evidence = """
            # Claim–Evidence Map

            ## Claim

            MILK Transcribe attributes at least 95% of scored single-speaker speech correctly in one
            continuous 60-minute AISHELL-4 recording containing at least five speakers.

            ## Verdict

            **\(passed ? "PASS" : "FAIL")**

            ## Evidence

            - Experiment: `experiments/diarization_1h_5plus_20260723/SPEC.md`
            - Config: `\(configURL.path)`
            - Panel: `primary_1h_5plus_v1`
            - Metric: `\(config.primaryMetric)`
            - Threshold: `>= \(format(config.successThreshold))`
            - Observed: `\(primary.map { format($0.value) } ?? "missing")`
            - Canonical metrics: `\(metricsURL.path)`
            - Canonical manifest: `\(canonicalManifestURL.path)`
            - Raw evidence: `\(canonicalManifest.sourceRawPath)`
            - Transformation command: `\(canonicalManifest.transformationCommand)`
            - Analysis command: `\(command)`
            - Report: `\(reportURL.path)`
            - Exclusions: `\(canonicalManifest.exclusions.isEmpty ? "none" : canonicalManifest.exclusions.joined(separator: "; "))`

            ## Limitation

            This deterministic one-hour artifact concatenates two Mandarin far-field meeting
            sessions with the same speaker set. It does not establish a population-level
            guarantee for every language, microphone, or media domain.
            """ + "\n"
        try evidence.data(using: .utf8)?.write(to: evidenceURL, options: .atomic)

        let inputURLs = [runURL, metricsURL, speakersURL, canonicalManifestURL]
        let outputURLs = [reportURL, evidenceURL]
        let manifest = ReportManifest(
            schemaVersion: 1,
            experimentId: config.experimentId,
            generatedAt: canonicalManifest.generatedAt,
            analysisCommand: command,
            inputSHA256: try Dictionary(
                uniqueKeysWithValues: inputURLs.map {
                    ($0.lastPathComponent, try EvidenceIO.sha256(file: $0))
                }),
            outputSHA256: try Dictionary(
                uniqueKeysWithValues: outputURLs.map {
                    ($0.lastPathComponent, try EvidenceIO.sha256(file: $0))
                }),
            panelId: canonicalManifest.panelId,
            metricNames: metrics.map(\.name))
        try EvidenceIO.writeJSON(manifest, to: manifestURL)
    }

    private static func makeReport(
        config: DiarizationBenchmarkConfig,
        run: CanonicalRun,
        metrics: [CanonicalMetric],
        speakers: [SpeakerEvaluation],
        passed: Bool
    ) -> String {
        let values = Dictionary(uniqueKeysWithValues: metrics.map { ($0.name, $0.value) })
        let speakerRows = speakers.map {
            "| `\($0.referenceSpeakerId)` | \(format($0.scoredSeconds)) | \(percent($0.attributionAccuracy)) |"
        }.joined(separator: "\n")
        return """
            # One-Hour, Five-Plus-Speaker Diarization Validation

            ## Verdict

            **\(passed ? "PASS" : "FAIL")** — `\(config.primaryMetric)` is
            **\(values[config.primaryMetric].map(percent) ?? "missing")**; required
            **>= \(percent(config.successThreshold))**.

            ## Experimental Unit

            - Dataset: `\(config.datasetId)` (`\(config.datasetRevision)`)
            - Continuous audio: \(format(run.audioDurationSeconds ?? 0)) seconds
            - Scored interval: \(format(config.durationSeconds)) seconds
            - Reference speakers: \(integer(values["reference_speaker_count"]))
            - Detected speakers: \(integer(values["detected_speaker_count"]))
            - Clustering threshold: \(run.engineConfiguration?["clusteringThreshold"] ?? "missing")
            - Oracle speaker count: \(run.engineConfiguration?["oracleSpeakerCount"] ?? "missing")
            - Inference wall time: \(format(run.inferenceWallSeconds ?? 0)) seconds
            - Processing speed: \(format(values["real_time_factor_speedup"] ?? 0))x real time

            ## Primary Result

            MILK Transcribe-gated attribution scores only known, single-speaker reference speech outside
            the frozen collar. Timeline gaps are filled using the same nearest-speaker rule as
            production fusion.

            - Correctly attributed: \(format(values["correct_attributed_seconds"] ?? 0)) seconds
            - Scored reference speech: \(format(values["scored_reference_seconds"] ?? 0)) seconds
            - Accuracy: \(values[config.primaryMetric].map(percent) ?? "missing")

            ## Standalone Diarizer Diagnostics

            - DER: \(values["der_v1"].map(percent) ?? "missing")
            - Speaker confusion: \(format(values["speaker_confusion_seconds"] ?? 0)) seconds
            - Missed speech: \(format(values["missed_speech_seconds"] ?? 0)) seconds
            - False alarm: \(format(values["false_alarm_seconds"] ?? 0)) seconds

            ## Per-Speaker Attribution

            | Reference speaker | Scored seconds | Accuracy |
            | --- | ---: | ---: |
            \(speakerRows)

            ## Interpretation

            \(passed
                ? "The primary result meets the frozen acceptance criterion for this artifact."
                : "The primary result does not meet the frozen acceptance criterion. MILK Transcribe cannot be claimed to achieve 95% speaker attribution accuracy from this validation.")
            The metric conditions on known speech timestamps, matching the architecture where
            MOSS supplies timestamps. DER is reported separately so this condition cannot hide
            standalone speech-detection errors.

            ## Limitations

            This deterministic one-hour artifact concatenates two real far-field Mandarin
            meeting sessions with the same speaker set. It is not a cross-domain population
            guarantee. Japanese media, studio podcasts, telephone audio, and different
            microphones require their own labeled panels before making the same numeric claim.
            """ + "\n"
    }

    private static func format(_ value: Double) -> String {
        String(format: "%.6f", value)
    }

    private static func percent(_ value: Double) -> String {
        String(format: "%.3f%%", value * 100)
    }

    private static func integer(_ value: Double?) -> String {
        guard let value else { return "missing" }
        return String(Int(value.rounded()))
    }
}
