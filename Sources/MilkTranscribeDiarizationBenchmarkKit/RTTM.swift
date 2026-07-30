import Foundation

public enum RTTM {
    public static func parse(url: URL, limitSeconds: Double? = nil) throws -> [RTTMSegment] {
        let text = try String(contentsOf: url, encoding: .utf8)
        var segments: [RTTMSegment] = []
        for (lineIndex, line) in text.split(whereSeparator: \Character.isNewline).enumerated() {
            let fields = line.split(whereSeparator: \Character.isWhitespace).map(String.init)
            guard !fields.isEmpty else { continue }
            guard fields.count >= 8, fields[0] == "SPEAKER",
                let start = Double(fields[3]), let duration = Double(fields[4]),
                start.isFinite, duration.isFinite, start >= 0, duration > 0
            else {
                throw BenchmarkError.invalidRTTM("\(url.lastPathComponent):\(lineIndex + 1)")
            }
            let end = start + duration
            let clippedEnd = min(end, limitSeconds ?? end)
            guard start < clippedEnd else { continue }
            segments.append(
                RTTMSegment(
                    recordingId: fields[1], speakerId: fields[7],
                    start: start, end: clippedEnd))
        }
        return segments.sorted {
            ($0.start, $0.end, $0.speakerId) < ($1.start, $1.end, $1.speakerId)
        }
    }

    public static func select(
        config: DiarizationBenchmarkConfig,
        directory: URL,
        configURL: URL
    ) throws -> BenchmarkSelection {
        let candidates = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles])
            .filter { $0.pathExtension.lowercased() == "rttm" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        let metadata = try candidates.map { candidate in
            let segments = try parse(url: candidate)
            return (
                url: candidate,
                recordingId: segments.first?.recordingId
                    ?? candidate.deletingPathExtension().lastPathComponent,
                speakerIds: Array(Set(segments.map(\.speakerId))).sorted(),
                duration: segments.map(\.end).max() ?? 0)
        }

        for startIndex in metadata.indices {
            let first = metadata[startIndex]
            guard first.speakerIds.count >= config.minimumReferenceSpeakers else { continue }
            var sources: [BenchmarkSelectionSource] = []
            var cumulativeDuration = 0.0
            for candidate in metadata[startIndex...] {
                guard candidate.speakerIds == first.speakerIds else { break }
                sources.append(
                    BenchmarkSelectionSource(
                        rttmPath: candidate.url.path,
                        recordingId: candidate.recordingId,
                        referenceSpeakerIds: candidate.speakerIds,
                        annotatedDurationSeconds: candidate.duration,
                        compositeOffsetSeconds: cumulativeDuration))
                cumulativeDuration += candidate.duration
                if cumulativeDuration >= config.durationSeconds {
                    return BenchmarkSelection(
                        experimentId: config.experimentId,
                        sources: sources,
                        referenceSpeakerIds: first.speakerIds,
                        referenceSpeakerCount: first.speakerIds.count,
                        combinedAnnotatedSeconds: cumulativeDuration,
                        selectionRule: config.selectionRule,
                        configSHA256: try EvidenceIO.sha256(file: configURL),
                        selectedAt: EvidenceIO.now())
                }
            }
        }
        throw BenchmarkError.noEligibleRecording
    }

    public static func selectDistinctHoldout(
        config: DiarizationBenchmarkConfig,
        directory: URL,
        configURL: URL,
        developmentSelectionURL: URL
    ) throws -> BenchmarkSelection {
        let development = try EvidenceIO.loadJSON(
            BenchmarkSelection.self, from: developmentSelectionURL)
        guard let lastDevelopmentSource = development.sources.last else {
            throw BenchmarkError.invalidArgument("development selection has no sources")
        }
        let lastFilename = URL(fileURLWithPath: lastDevelopmentSource.rttmPath).lastPathComponent
        let candidates = try sourceMetadata(directory: directory)
            .filter { $0.url.lastPathComponent > lastFilename }

        for startIndex in candidates.indices {
            let first = candidates[startIndex]
            guard first.speakerIds.count >= config.minimumReferenceSpeakers,
                first.speakerIds != development.referenceSpeakerIds
            else { continue }
            var sources: [BenchmarkSelectionSource] = []
            var cumulativeDuration = 0.0
            for candidate in candidates[startIndex...] {
                guard candidate.speakerIds == first.speakerIds else { break }
                sources.append(
                    BenchmarkSelectionSource(
                        rttmPath: candidate.url.path,
                        recordingId: candidate.recordingId,
                        referenceSpeakerIds: candidate.speakerIds,
                        annotatedDurationSeconds: candidate.duration,
                        compositeOffsetSeconds: cumulativeDuration))
                cumulativeDuration += candidate.duration
                if cumulativeDuration >= config.durationSeconds {
                    return BenchmarkSelection(
                        experimentId: config.experimentId,
                        sources: sources,
                        referenceSpeakerIds: first.speakerIds,
                        referenceSpeakerCount: first.speakerIds.count,
                        combinedAnnotatedSeconds: cumulativeDuration,
                        selectionRule: "first post-development consecutive RTTMs with a distinct identical >=5-speaker set and cumulative duration >=3600s",
                        configSHA256: try EvidenceIO.sha256(file: configURL),
                        selectedAt: EvidenceIO.now())
                }
            }
        }
        throw BenchmarkError.noEligibleRecording
    }

    public static func compose(
        selectionURL: URL,
        outputURL: URL,
        durationSeconds: Double
    ) throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw BenchmarkError.outputAlreadyExists(outputURL.path)
        }
        let selection = try EvidenceIO.loadJSON(BenchmarkSelection.self, from: selectionURL)
        var composite: [RTTMSegment] = []
        for source in selection.sources {
            let segments = try parse(url: URL(fileURLWithPath: source.rttmPath))
            for segment in segments {
                let start = segment.start + source.compositeOffsetSeconds
                let end = min(segment.end + source.compositeOffsetSeconds, durationSeconds)
                guard start < end else { continue }
                composite.append(
                    RTTMSegment(
                        recordingId: selection.experimentId,
                        speakerId: segment.speakerId,
                        start: start,
                        end: end))
            }
        }
        composite.sort { ($0.start, $0.end, $0.speakerId) < ($1.start, $1.end, $1.speakerId) }
        let text = composite.map { segment in
            let duration = segment.end - segment.start
            return String(
                format: "SPEAKER %@ 1 %.4f %.4f <NA> <NA> %@ <NA> <NA>",
                segment.recordingId, segment.start, duration, segment.speakerId)
        }.joined(separator: "\n") + "\n"
        try FileManager.default.createDirectory(
            at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try text.write(to: outputURL, atomically: true, encoding: .utf8)
    }

    private static func sourceMetadata(directory: URL) throws -> [(
        url: URL, recordingId: String, speakerIds: [String], duration: Double
    )] {
        let candidates = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles])
            .filter { $0.lastPathComponent.hasPrefix("L_") && $0.pathExtension.lowercased() == "rttm" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        return try candidates.map { candidate in
            let segments = try parse(url: candidate)
            return (
                url: candidate,
                recordingId: segments.first?.recordingId
                    ?? candidate.deletingPathExtension().lastPathComponent,
                speakerIds: Array(Set(segments.map(\.speakerId))).sorted(),
                duration: segments.map(\.end).max() ?? 0)
        }
    }
}
