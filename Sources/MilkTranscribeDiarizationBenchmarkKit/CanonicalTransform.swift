import Foundation

public enum CanonicalTransform {
    public static func build(
        configURL: URL,
        rawURL: URL,
        outputDirectory: URL,
        command: String
    ) throws {
        let config = try EvidenceIO.loadJSON(DiarizationBenchmarkConfig.self, from: configURL)
        let raw = try EvidenceIO.loadJSON(BenchmarkRawRecord.self, from: rawURL)
        guard raw.experimentId == config.experimentId else {
            throw BenchmarkError.invalidArgument("raw/config experiment IDs differ")
        }

        try FileManager.default.createDirectory(
            at: outputDirectory, withIntermediateDirectories: true)
        let runURL = outputDirectory.appendingPathComponent("run.json")
        let metricsURL = outputDirectory.appendingPathComponent("metrics.json")
        let speakersURL = outputDirectory.appendingPathComponent("speakers.json")
        let manifestURL = outputDirectory.appendingPathComponent("MANIFEST.json")

        let canonicalRun = CanonicalRun(
            schemaVersion: 1,
            experimentId: raw.experimentId,
            runId: raw.runId,
            attemptId: raw.attemptId,
            status: raw.status,
            audioDurationSeconds: raw.audioDurationSeconds,
            inferenceWallSeconds: raw.inferenceWallSeconds,
            realTimeFactor: raw.inferenceWallSeconds.flatMap { wall in
                wall > 0 ? raw.limitSeconds / wall : nil
            },
            rawRecordPath: rawURL.path,
            error: raw.error,
            engineConfigPath: raw.engineConfigPath,
            engineConfigSHA256: raw.engineConfigSHA256,
            engineConfiguration: raw.engineConfiguration)

        var metrics: [CanonicalMetric] = []
        var speakers: [SpeakerEvaluation] = []
        var exclusions: [String] = []
        if raw.status == .succeeded {
            let evaluation = try DiarizationEvaluator.evaluate(
                reference: raw.referenceSegments,
                hypothesis: raw.hypothesisTurns,
                durationSeconds: raw.limitSeconds,
                frameStepSeconds: config.frameStepSeconds,
                collarSeconds: config.collarSeconds,
                ignoreReferenceOverlap: config.ignoreReferenceOverlap)
            speakers = evaluation.perSpeaker
            metrics = metricRows(
                evaluation: evaluation,
                config: config,
                realTimeFactor: canonicalRun.realTimeFactor)
        } else {
            exclusions.append("failed_run: \(raw.error ?? "unknown error")")
        }

        try EvidenceIO.writeJSON(canonicalRun, to: runURL)
        try EvidenceIO.writeJSON(metrics, to: metricsURL)
        try EvidenceIO.writeJSON(speakers, to: speakersURL)

        let outputPaths = [runURL, metricsURL, speakersURL]
        let hashes = try Dictionary(
            uniqueKeysWithValues: outputPaths.map { ($0.lastPathComponent, try EvidenceIO.sha256(file: $0)) })
        let manifest = CanonicalManifest(
            schemaVersion: 1,
            experimentId: config.experimentId,
            generatedAt: raw.endedAt,
            transformationCommand: command,
            sourceRawPath: rawURL.path,
            sourceRawSHA256: try EvidenceIO.sha256(file: rawURL),
            outputPaths: outputPaths.map(\.path),
            outputSHA256: hashes,
            rowCounts: ["run": 1, "metrics": metrics.count, "speakers": speakers.count],
            panelId: "primary_1h_5plus_v1",
            exclusions: exclusions)
        try EvidenceIO.writeJSON(manifest, to: manifestURL)
    }

    private static func metricRows(
        evaluation: AggregateEvaluation,
        config: DiarizationBenchmarkConfig,
        realTimeFactor: Double?
    ) -> [CanonicalMetric] {
        var result = [
            CanonicalMetric(
                name: config.primaryMetric,
                value: evaluation.attributionAccuracy,
                unit: "ratio",
                threshold: config.successThreshold,
                passed: evaluation.attributionAccuracy >= config.successThreshold),
            CanonicalMetric(
                name: "correct_attributed_seconds",
                value: evaluation.correctAttributedSeconds,
                unit: "seconds", threshold: nil, passed: nil),
            CanonicalMetric(
                name: "scored_reference_seconds",
                value: evaluation.scoredReferenceSeconds,
                unit: "seconds", threshold: nil, passed: nil),
            CanonicalMetric(
                name: "der_v1",
                value: evaluation.der,
                unit: "ratio", threshold: nil, passed: nil),
            CanonicalMetric(
                name: "speaker_confusion_seconds",
                value: evaluation.confusionSeconds,
                unit: "seconds", threshold: nil, passed: nil),
            CanonicalMetric(
                name: "missed_speech_seconds",
                value: evaluation.missedSpeechSeconds,
                unit: "seconds", threshold: nil, passed: nil),
            CanonicalMetric(
                name: "false_alarm_seconds",
                value: evaluation.falseAlarmSeconds,
                unit: "seconds", threshold: nil, passed: nil),
            CanonicalMetric(
                name: "reference_speaker_count",
                value: Double(evaluation.referenceSpeakerCount),
                unit: "count", threshold: 5, passed: evaluation.referenceSpeakerCount >= 5),
            CanonicalMetric(
                name: "detected_speaker_count",
                value: Double(evaluation.detectedSpeakerCount),
                unit: "count", threshold: nil, passed: nil),
        ]
        if let realTimeFactor {
            result.append(
                CanonicalMetric(
                    name: "real_time_factor_speedup",
                    value: realTimeFactor,
                    unit: "x", threshold: nil, passed: nil))
        }
        return result
    }
}
