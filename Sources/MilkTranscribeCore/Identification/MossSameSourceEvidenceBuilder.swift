import Foundation

/// Builds exact same-audio duration matrices over deferred, unmodified occurrences.
///
/// The injective assignment is a roster permutation between two MOSS observations of
/// the same samples. Unselected matrix cells are retained as evidence and are not
/// converted into negative identity claims.
public struct MossSameSourceEvidenceBuilder: Sendable {
    public init() {}

    public func build(
        windowTranscripts: [MossWindowTranscript],
        localPurity: MossLocalLabelPurityResult
    ) throws -> MossSpeakerPathProblem {
        let windows = windowTranscripts.map(\.window).sorted { $0.index < $1.index }
        let sourceOccurrences =
            windowTranscripts.flatMap(\.occurrences).sorted(by: occurrenceOrder)
        let occurrences =
            localPurity.auditedOccurrences.sorted(by: occurrenceOrder)
        try validate(
            windows: windows,
            sourceOccurrences: sourceOccurrences,
            occurrences: occurrences,
            localPurity: localPurity)

        let occurrenceById = Dictionary(
            uniqueKeysWithValues: occurrences.map { ($0.id, $0) })
        var matrices: [MossSameSourceWindowEvidence] = []
        var witnesses: [MossSpeakerPathWitness] = []

        for leftIndex in windows.indices {
            for rightIndex in windows.indices where rightIndex > leftIndex {
                let leftWindow = windows[leftIndex]
                let rightWindow = windows[rightIndex]
                guard let shared = intersection(leftWindow.context, rightWindow.context)
                else { continue }

                let leftTracklets = localPurity.tracklets
                    .filter { $0.id.windowIndex == leftWindow.index }
                    .sorted { $0.id < $1.id }
                let rightTracklets = localPurity.tracklets
                    .filter { $0.id.windowIndex == rightWindow.index }
                    .sorted { $0.id < $1.id }
                guard !leftTracklets.isEmpty, !rightTracklets.isEmpty else { continue }

                var weights = [Double](
                    repeating: 0,
                    count: leftTracklets.count * rightTracklets.count)
                var supportingOccurrences: [[String]] = Array(
                    repeating: [],
                    count: weights.count)

                for (leftRow, left) in leftTracklets.enumerated() {
                    for (rightColumn, right) in rightTracklets.enumerated() {
                        let cellIndex = leftRow * rightTracklets.count + rightColumn
                        var occurrenceIds: Set<String> = []
                        for leftId in left.occurrenceIds {
                            guard let leftOccurrence = occurrenceById[leftId] else {
                                throw MilkTranscribeError.speakerAnalysisFailed(
                                    "tracklet 引用了不存在的 occurrence \(leftId)")
                            }
                            for rightId in right.occurrenceIds {
                                guard let rightOccurrence = occurrenceById[rightId] else {
                                    throw MilkTranscribeError.speakerAnalysisFailed(
                                        "tracklet 引用了不存在的 occurrence \(rightId)")
                                }
                                let seconds = sharedSeconds(
                                    leftOccurrence, rightOccurrence, within: shared)
                                guard seconds > 0 else { continue }
                                weights[cellIndex] += seconds
                                occurrenceIds.insert(leftId)
                                occurrenceIds.insert(rightId)
                            }
                        }
                        supportingOccurrences[cellIndex] = occurrenceIds.sorted()
                    }
                }

                let assignment = MossMaximumWeightAssignment.solve(
                    weights: weights,
                    rows: leftTracklets.count,
                    columns: rightTracklets.count)
                var cells: [MossSameSourceEvidenceCell] = []
                for (leftRow, left) in leftTracklets.enumerated() {
                    for (rightColumn, right) in rightTracklets.enumerated() {
                        let cellIndex = leftRow * rightTracklets.count + rightColumn
                        let selected =
                            assignment[leftRow] == rightColumn && weights[cellIndex] > 0
                        cells.append(
                            MossSameSourceEvidenceCell(
                                left: left.id,
                                right: right.id,
                                sharedSourceSeconds: weights[cellIndex],
                                selectedByInjectiveAssignment: selected))
                        guard selected else { continue }
                        witnesses.append(
                            MossSpeakerPathWitness(
                                id:
                                    "same-source-w\(leftWindow.index)-w\(rightWindow.index)-r\(leftRow)-c\(rightColumn)",
                                kind: .sameSourceAudio,
                                left: left.id,
                                right: right.id,
                                supportsSameIdentity: true,
                                sourceSeconds: weights[cellIndex],
                                sourceOccurrenceIds: supportingOccurrences[cellIndex]))
                    }
                }
                matrices.append(
                    MossSameSourceWindowEvidence(
                        leftWindowIndex: leftWindow.index,
                        rightWindowIndex: rightWindow.index,
                        sharedContext: shared,
                        cells: cells))
            }
        }

        let cannotLinks = try categoricalCannotLinks(localPurity: localPurity)
        return MossSpeakerPathProblem(
            windows: windows,
            occurrences: occurrences,
            tracklets: localPurity.tracklets.sorted { $0.id < $1.id },
            localPurityAudits: localPurity.audits.sorted { $0.id < $1.id },
            localPurityWitnesses: localPurity.witnesses.sorted { $0.id < $1.id },
            boundaryHypotheses:
                localPurity.boundaryHypotheses.sorted { $0.id < $1.id },
            montageTranscripts: localPurity.montageTranscripts.sorted { $0.id < $1.id },
            sameSourceEvidence: matrices,
            witnesses: witnesses.sorted { $0.id < $1.id },
            cannotLinks: cannotLinks)
    }

    private func validate(
        windows: [MossContextWindow],
        sourceOccurrences: [MossWindowSegmentOccurrence],
        occurrences: [MossWindowSegmentOccurrence],
        localPurity: MossLocalLabelPurityResult
    ) throws {
        guard Set(windows.map(\.index)).count == windows.count else {
            throw MilkTranscribeError.speakerAnalysisFailed("MOSS window index 重複")
        }
        guard Set(occurrences.map(\.id)).count == occurrences.count else {
            throw MilkTranscribeError.speakerAnalysisFailed("audited occurrence ID 重複")
        }
        let occurrenceIds = Set(occurrences.map(\.id))
        let auditedIds = localPurity.audits.map(\.occurrenceId)
        guard Set(auditedIds) == occurrenceIds, auditedIds.count == occurrenceIds.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 occurrence 必須恰好有一筆 local purity audit")
        }
        let trackletIds = localPurity.tracklets.flatMap(\.occurrenceIds)
        guard Set(trackletIds) == occurrenceIds, trackletIds.count == occurrenceIds.count else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 occurrence 必須恰好屬於一個 purity tracklet")
        }
        let sourceOccurrenceById = Dictionary(
            uniqueKeysWithValues: sourceOccurrences.map { ($0.id, $0) })
        guard sourceOccurrenceById.count == sourceOccurrences.count,
            Set(localPurity.audits.map(\.sourceOccurrenceId))
                == Set(sourceOccurrenceById.keys)
        else {
            throw MilkTranscribeError.speakerAnalysisFailed(
                "每個 source occurrence 必須保留一個 deferred audit")
        }
        let occurrenceById = Dictionary(
            uniqueKeysWithValues: occurrences.map { ($0.id, $0) })
        for audit in localPurity.audits {
            guard let fragment = occurrenceById[audit.occurrenceId],
                let source = sourceOccurrenceById[audit.sourceOccurrenceId],
                fragment.windowIndex == source.windowIndex,
                fragment.start >= source.start,
                fragment.end <= source.end
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "deferred audit 不再對應原始 source occurrence")
            }
        }
    }

    private func categoricalCannotLinks(
        localPurity: MossLocalLabelPurityResult
    ) throws -> [MossSpeakerCannotLink] {
        let knownTracklets = Set(localPurity.tracklets.map(\.id))
        var result: Set<MossSpeakerCannotLink> = []
        for audit in localPurity.anchorRelationAudits
        where audit.disposition == .unanimousDifferent
        {
            guard let leftIdentity =
                MossIdentityMontagePlanner.parseIdentityId(
                    audit.leftIdentityId),
                let rightIdentity =
                    MossIdentityMontagePlanner.parseIdentityId(
                        audit.rightIdentityId)
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchor relation identity 無法還原為 local path node")
            }
            let left = MossSpeakerTrackletID(
                windowIndex: leftIdentity.windowIndex,
                localSpeakerLabel: leftIdentity.localLabel,
                purityFragmentIndex: 0)
            let right = MossSpeakerTrackletID(
                windowIndex: rightIdentity.windowIndex,
                localSpeakerLabel: rightIdentity.localLabel,
                purityFragmentIndex: 0)
            guard left != right,
                knownTracklets.contains(left),
                knownTracklets.contains(right)
            else {
                throw MilkTranscribeError.speakerAnalysisFailed(
                    "anchor relation cannot-link 引用了不存在的 path node")
            }
            result.insert(
                left < right
                    ? MossSpeakerCannotLink(left: left, right: right)
                    : MossSpeakerCannotLink(left: right, right: left))
        }
        return result.sorted {
            ($0.left, $0.right) < ($1.left, $1.right)
        }
    }

    private func intersection(
        _ left: MossSourceInterval,
        _ right: MossSourceInterval
    ) -> MossSourceInterval? {
        let start = max(left.start, right.start)
        let end = min(left.end, right.end)
        return start < end ? MossSourceInterval(start: start, end: end) : nil
    }

    private func sharedSeconds(
        _ left: MossWindowSegmentOccurrence,
        _ right: MossWindowSegmentOccurrence,
        within interval: MossSourceInterval
    ) -> Double {
        max(
            0,
            min(left.end, right.end, interval.end)
                - max(left.start, right.start, interval.start))
    }

    private func occurrenceOrder(
        _ left: MossWindowSegmentOccurrence,
        _ right: MossWindowSegmentOccurrence
    ) -> Bool {
        (left.start, left.end, left.windowIndex, left.id)
            < (right.start, right.end, right.windowIndex, right.id)
    }
}

/// Deterministic maximum-weight injective assignment with zero-weight dummy nodes.
enum MossMaximumWeightAssignment {
    static func solve(
        weights: [Double],
        rows: Int,
        columns: Int
    ) -> [Int] {
        guard rows > 0 else { return [] }
        precondition(weights.count == rows * columns)
        let size = max(rows, columns)
        let maximum = weights.max() ?? 0
        var costs = [Double](repeating: maximum, count: size * size)
        for row in 0..<rows {
            for column in 0..<columns {
                costs[row * size + column] =
                    maximum - weights[row * columns + column]
            }
        }
        let padded = hungarian(costs: costs, size: size)
        return (0..<rows).map { row in
            let column = padded[row]
            guard column >= 0, column < columns,
                weights[row * columns + column] > 0
            else { return -1 }
            return column
        }
    }

    private static func hungarian(costs: [Double], size: Int) -> [Int] {
        guard size > 0 else { return [] }
        var rowPotential = [Double](repeating: 0, count: size + 1)
        var columnPotential = [Double](repeating: 0, count: size + 1)
        var matchedRow = [Int](repeating: 0, count: size + 1)
        var previousColumn = [Int](repeating: 0, count: size + 1)

        for row in 1...size {
            matchedRow[0] = row
            var column = 0
            var minimum = [Double](repeating: .infinity, count: size + 1)
            var used = [Bool](repeating: false, count: size + 1)
            repeat {
                used[column] = true
                let currentRow = matchedRow[column]
                var delta = Double.infinity
                var nextColumn = 0
                for candidate in 1...size where !used[candidate] {
                    let reduced =
                        costs[(currentRow - 1) * size + candidate - 1]
                        - rowPotential[currentRow] - columnPotential[candidate]
                    if reduced < minimum[candidate] {
                        minimum[candidate] = reduced
                        previousColumn[candidate] = column
                    }
                    if minimum[candidate] < delta {
                        delta = minimum[candidate]
                        nextColumn = candidate
                    }
                }
                for candidate in 0...size {
                    if used[candidate] {
                        rowPotential[matchedRow[candidate]] += delta
                        columnPotential[candidate] -= delta
                    } else {
                        minimum[candidate] -= delta
                    }
                }
                column = nextColumn
            } while matchedRow[column] != 0

            repeat {
                let prior = previousColumn[column]
                matchedRow[column] = matchedRow[prior]
                column = prior
            } while column != 0
        }

        var assignment = [Int](repeating: -1, count: size)
        for column in 1...size where matchedRow[column] > 0 {
            assignment[matchedRow[column] - 1] = column - 1
        }
        return assignment
    }
}
