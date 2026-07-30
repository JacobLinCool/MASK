import Foundation

/// Deterministic long-context plan used by the sole MOSS speaker-path architecture.
public struct MossOverlapWindowPlanner: MossContextWindowPlanning, Sendable {
    public let configuration: MossSpeakerPathConfiguration

    public init(configuration: MossSpeakerPathConfiguration = .init()) {
        self.configuration = configuration
    }

    public func plan(durationSeconds: Double) throws -> [MossContextWindow] {
        try configuration.validate()
        guard durationSeconds.isFinite, durationSeconds > 0 else {
            throw MilkTranscribeError.speakerAnalysisFailed("錄音長度必須是有限正數")
        }

        let contexts = canonicalContexts(durationSeconds: durationSeconds)
        let ownership = ownershipIntervals(
            contexts: contexts, durationSeconds: durationSeconds)

        var windows = zip(contexts, ownership).enumerated().map { index, pair in
            MossContextWindow(
                index: index,
                role: .canonical,
                context: pair.0,
                ownership: pair.1)
        }

        if durationSeconds == configuration.canonicalContextSeconds {
            let observers = configuration.observerContextsForOneHour
                .filter { $0.start >= 0 && $0.end <= durationSeconds }
                .filter { interval in
                    !contexts.contains(interval)
                }
            for context in observers {
                windows.append(
                    MossContextWindow(
                        index: windows.count,
                        role: .observer,
                        context: context,
                        ownership: nil))
            }
        }

        try validate(windows: windows, durationSeconds: durationSeconds)
        return windows
    }

    private func canonicalContexts(durationSeconds: Double) -> [MossSourceInterval] {
        let contextLength = min(configuration.canonicalContextSeconds, durationSeconds)
        guard durationSeconds > contextLength else {
            return [MossSourceInterval(start: 0, end: durationSeconds)]
        }

        let finalStart = durationSeconds - contextLength
        var starts: [Double] = [0]
        var next = configuration.canonicalHopSeconds
        while next < finalStart {
            starts.append(next)
            next += configuration.canonicalHopSeconds
        }
        if starts.last != finalStart {
            starts.append(finalStart)
        }
        return starts.map {
            MossSourceInterval(start: $0, end: min($0 + contextLength, durationSeconds))
        }
    }

    private func ownershipIntervals(
        contexts: [MossSourceInterval],
        durationSeconds: Double
    ) -> [MossSourceInterval] {
        let centers = contexts.map { ($0.start + $0.end) / 2 }
        return contexts.indices.map { index in
            let start = index == contexts.startIndex
                ? 0
                : (centers[index - 1] + centers[index]) / 2
            let end = index == contexts.index(before: contexts.endIndex)
                ? durationSeconds
                : (centers[index] + centers[index + 1]) / 2
            return MossSourceInterval(start: start, end: end)
        }
    }

    private func validate(
        windows: [MossContextWindow],
        durationSeconds: Double
    ) throws {
        guard windows.map(\.index) == Array(windows.indices) else {
            throw MilkTranscribeError.speakerAnalysisFailed("MOSS window index 不連續")
        }
        for window in windows {
            guard window.context.start.isFinite,
                window.context.end.isFinite,
                window.context.start >= 0,
                window.context.start < window.context.end,
                window.context.end <= durationSeconds
            else {
                throw MilkTranscribeError.speakerAnalysisFailed("MOSS context window 超出錄音範圍")
            }
            switch (window.role, window.ownership) {
            case (.canonical, .some(let ownership)):
                guard ownership.start >= window.context.start,
                    ownership.end <= window.context.end,
                    ownership.start < ownership.end
                else {
                    throw MilkTranscribeError.speakerAnalysisFailed(
                        "canonical ownership 必須位於 context 內")
                }
            case (.observer, .none):
                break
            default:
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "observer 不可擁有 transcript，canonical 必須有 ownership")
            }
        }

        let owned = windows.compactMap(\.ownership).sorted {
            ($0.start, $0.end) < ($1.start, $1.end)
        }
        guard let first = owned.first, let last = owned.last,
            first.start == 0, last.end == durationSeconds
        else {
            throw MilkTranscribeError.speakerAnalysisFailed("ownership 未覆蓋完整錄音")
        }
        for index in owned.indices.dropFirst() {
            guard owned[index - 1].end == owned[index].start else {
                throw MilkTranscribeError.speakerAnalysisFailed("ownership 必須無縫且不重疊")
            }
        }
    }
}
