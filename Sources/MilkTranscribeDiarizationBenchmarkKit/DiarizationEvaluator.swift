import Foundation
import MilkTranscribeCore

public enum DiarizationEvaluator {
    public static func evaluate(
        reference: [RTTMSegment],
        hypothesis: [DiarizedSpeakerTurn],
        durationSeconds: Double,
        frameStepSeconds: Double,
        collarSeconds: Double,
        ignoreReferenceOverlap: Bool
    ) throws -> AggregateEvaluation {
        guard durationSeconds > 0, frameStepSeconds > 0, collarSeconds >= 0 else {
            throw BenchmarkError.invalidArgument("duration, frame step, or collar")
        }
        guard ignoreReferenceOverlap else {
            throw BenchmarkError.invalidArgument(
                "speaker attribution v1 requires reference-overlap exclusion")
        }

        let refLabels = Array(Set(reference.map(\.speakerId))).sorted()
        let hypLabels = Array(Set(hypothesis.map(\.speakerId))).sorted()
        guard refLabels.count <= 63 else {
            throw BenchmarkError.tooManySpeakers(actual: refLabels.count, maximum: 63)
        }
        guard hypLabels.count <= 63 else {
            throw BenchmarkError.tooManySpeakers(actual: hypLabels.count, maximum: 63)
        }

        let frameCount = Int(floor(durationSeconds / frameStepSeconds))
        let refIndex = Dictionary(uniqueKeysWithValues: refLabels.enumerated().map { ($1, $0) })
        let hypIndex = Dictionary(uniqueKeysWithValues: hypLabels.enumerated().map { ($1, $0) })
        let refMasks = rasterize(
            reference.map { ($0.speakerId, $0.start, $0.end) },
            labelIndex: refIndex,
            frameCount: frameCount,
            frameStep: frameStepSeconds,
            duration: durationSeconds)
        let hypMasks = rasterize(
            hypothesis.map { ($0.speakerId, $0.start, $0.end) },
            labelIndex: hypIndex,
            frameCount: frameCount,
            frameStep: frameStepSeconds,
            duration: durationSeconds)
        let scorable = collarMask(
            reference: reference,
            frameCount: frameCount,
            frameStep: frameStepSeconds,
            collar: collarSeconds)

        let filledHypothesis = nearestFilledSpeakers(masks: hypMasks)

        var attributionOverlap = [Int](
            repeating: 0, count: hypLabels.count * refLabels.count)
        var rawOverlap = [Int](
            repeating: 0, count: hypLabels.count * refLabels.count)

        for frame in 0..<frameCount where scorable[frame] {
            let refMask = refMasks[frame]
            guard refMask.nonzeroBitCount == 1 else { continue }
            let ref = refMask.trailingZeroBitCount
            let filledHyp = filledHypothesis[frame]
            if filledHyp >= 0 {
                attributionOverlap[filledHyp * refLabels.count + ref] += 1
            }
            for hyp in bitIndices(hypMasks[frame]) {
                rawOverlap[hyp * refLabels.count + ref] += 1
            }
        }

        let attributionAssignment = maximumWeightAssignment(
            weights: attributionOverlap,
            rows: hypLabels.count,
            columns: refLabels.count)
        let derAssignment = maximumWeightAssignment(
            weights: rawOverlap,
            rows: hypLabels.count,
            columns: refLabels.count)

        var correctAttributionFrames = 0
        var scoredReferenceFrames = 0
        var scoredByReference = [Int](repeating: 0, count: refLabels.count)
        var correctByReference = [Int](repeating: 0, count: refLabels.count)
        var missFrames = 0
        var falseAlarmFrames = 0
        var confusionFrames = 0
        var derReferenceFrames = 0

        for frame in 0..<frameCount where scorable[frame] {
            let refMask = refMasks[frame]
            let refCount = refMask.nonzeroBitCount
            guard refCount <= 1 else { continue }

            let hypMask = hypMasks[frame]
            let hypCount = hypMask.nonzeroBitCount
            if refCount == 1 {
                let ref = refMask.trailingZeroBitCount
                scoredReferenceFrames += 1
                scoredByReference[ref] += 1
                let filledHyp = filledHypothesis[frame]
                if filledHyp >= 0, attributionAssignment[filledHyp] == ref {
                    correctAttributionFrames += 1
                    correctByReference[ref] += 1
                }
            }

            var correctDER = 0
            for hyp in bitIndices(hypMask) {
                let mappedReference = derAssignment[hyp]
                if mappedReference >= 0,
                    refMask & (UInt64(1) << UInt64(mappedReference)) != 0
                {
                    correctDER += 1
                }
            }
            missFrames += max(0, refCount - hypCount)
            falseAlarmFrames += max(0, hypCount - refCount)
            confusionFrames += min(refCount, hypCount) - correctDER
            derReferenceFrames += refCount
        }

        let scoredSeconds = Double(scoredReferenceFrames) * frameStepSeconds
        let correctSeconds = Double(correctAttributionFrames) * frameStepSeconds
        let derReferenceSeconds = Double(derReferenceFrames) * frameStepSeconds
        let missSeconds = Double(missFrames) * frameStepSeconds
        let falseAlarmSeconds = Double(falseAlarmFrames) * frameStepSeconds
        let confusionSeconds = Double(confusionFrames) * frameStepSeconds
        let der = derReferenceSeconds > 0
            ? (missSeconds + falseAlarmSeconds + confusionSeconds) / derReferenceSeconds
            : 0

        let perSpeaker = refLabels.indices.map { index in
            let total = Double(scoredByReference[index]) * frameStepSeconds
            let correct = Double(correctByReference[index]) * frameStepSeconds
            return SpeakerEvaluation(
                referenceSpeakerId: refLabels[index],
                scoredSeconds: total,
                correctSeconds: correct,
                attributionAccuracy: total > 0 ? correct / total : 0)
        }

        return AggregateEvaluation(
            attributionAccuracy: scoredSeconds > 0 ? correctSeconds / scoredSeconds : 0,
            correctAttributedSeconds: correctSeconds,
            scoredReferenceSeconds: scoredSeconds,
            der: der,
            confusionSeconds: confusionSeconds,
            missedSpeechSeconds: missSeconds,
            falseAlarmSeconds: falseAlarmSeconds,
            referenceSpeakerCount: refLabels.count,
            detectedSpeakerCount: hypLabels.count,
            attributionMapping: labelMapping(
                assignment: attributionAssignment,
                rowLabels: hypLabels,
                columnLabels: refLabels),
            derMapping: labelMapping(
                assignment: derAssignment,
                rowLabels: hypLabels,
                columnLabels: refLabels),
            perSpeaker: perSpeaker)
    }

    private static func rasterize(
        _ segments: [(speaker: String, start: Double, end: Double)],
        labelIndex: [String: Int],
        frameCount: Int,
        frameStep: Double,
        duration: Double
    ) -> [UInt64] {
        var masks = [UInt64](repeating: 0, count: frameCount)
        for segment in segments {
            guard let label = labelIndex[segment.speaker] else { continue }
            let start = max(0, segment.start)
            let end = min(duration, segment.end)
            guard start < end else { continue }
            let first = max(0, Int(ceil(start / frameStep - 0.5)))
            let endExclusive = min(frameCount, Int(ceil(end / frameStep - 0.5)))
            guard first < endExclusive else { continue }
            let bit = UInt64(1) << UInt64(label)
            for frame in first..<endExclusive {
                masks[frame] |= bit
            }
        }
        return masks
    }

    private static func collarMask(
        reference: [RTTMSegment],
        frameCount: Int,
        frameStep: Double,
        collar: Double
    ) -> [Bool] {
        guard collar > 0 else { return [Bool](repeating: true, count: frameCount) }
        var result = [Bool](repeating: true, count: frameCount)
        let halfWidth = collar / 2
        for boundary in reference.flatMap({ [$0.start, $0.end] }) {
            let first = max(0, Int(floor((boundary - halfWidth) / frameStep)))
            let endExclusive = min(
                frameCount, Int(ceil((boundary + halfWidth) / frameStep)))
            guard first < endExclusive else { continue }
            for frame in first..<endExclusive {
                result[frame] = false
            }
        }
        return result
    }

    /// Fill hypothesis gaps with the nearest active speaker. A distance tie is resolved
    /// by the lexicographically sorted speaker index, matching `DiarizationFusion`.
    private static func nearestFilledSpeakers(masks: [UInt64]) -> [Int] {
        var result = masks.map { mask in
            mask == 0 ? -1 : mask.trailingZeroBitCount
        }
        var previousSpeaker = -1
        var previousFrame = -1
        var previous: [(speaker: Int, distance: Int)] = Array(
            repeating: (-1, .max), count: masks.count)
        for frame in masks.indices {
            if result[frame] >= 0 {
                previousSpeaker = result[frame]
                previousFrame = frame
            } else if previousSpeaker >= 0 {
                previous[frame] = (previousSpeaker, frame - previousFrame)
            }
        }

        var nextSpeaker = -1
        var nextFrame = masks.count
        for frame in masks.indices.reversed() {
            if result[frame] >= 0 {
                nextSpeaker = result[frame]
                nextFrame = frame
                continue
            }
            let before = previous[frame]
            let afterDistance = nextSpeaker >= 0 ? nextFrame - frame : Int.max
            if before.distance < afterDistance {
                result[frame] = before.speaker
            } else if afterDistance < before.distance {
                result[frame] = nextSpeaker
            } else {
                result[frame] = [before.speaker, nextSpeaker].filter { $0 >= 0 }.min() ?? -1
            }
        }
        return result
    }

    private static func bitIndices(_ mask: UInt64) -> [Int] {
        var remaining = mask
        var result: [Int] = []
        while remaining != 0 {
            let index = remaining.trailingZeroBitCount
            result.append(index)
            remaining &= remaining - 1
        }
        return result
    }

    private static func labelMapping(
        assignment: [Int],
        rowLabels: [String],
        columnLabels: [String]
    ) -> [String: String] {
        var result: [String: String] = [:]
        for row in rowLabels.indices {
            let column = assignment[row]
            if column >= 0 && column < columnLabels.count {
                result[rowLabels[row]] = columnLabels[column]
            }
        }
        return result
    }

    /// Maximum-weight one-to-one row→column assignment, with dummy rows/columns.
    private static func maximumWeightAssignment(
        weights: [Int], rows: Int, columns: Int
    ) -> [Int] {
        guard rows > 0 else { return [] }
        let size = max(rows, columns)
        guard size > 0 else { return [Int](repeating: -1, count: rows) }
        let maximum = weights.max() ?? 0
        var costs = [Int](repeating: maximum, count: size * size)
        for row in 0..<rows {
            for column in 0..<columns {
                costs[row * size + column] = maximum - weights[row * columns + column]
            }
        }
        let padded = Hungarian.solve(costs: costs, size: size)
        return (0..<rows).map { row in
            let column = padded[row]
            guard column >= 0, column < columns,
                weights[row * columns + column] > 0
            else { return -1 }
            return column
        }
    }
}

private enum Hungarian {
    static func solve(costs: [Int], size: Int) -> [Int] {
        guard size > 0 else { return [] }
        let infinity = Int.max / 4
        var rowPotential = [Int](repeating: 0, count: size + 1)
        var columnPotential = [Int](repeating: 0, count: size + 1)
        var matchedRow = [Int](repeating: 0, count: size + 1)
        var previousColumn = [Int](repeating: 0, count: size + 1)

        for row in 1...size {
            matchedRow[0] = row
            var column = 0
            var minimum = [Int](repeating: infinity, count: size + 1)
            var used = [Bool](repeating: false, count: size + 1)
            repeat {
                used[column] = true
                let currentRow = matchedRow[column]
                var delta = infinity
                var nextColumn = 0
                for candidate in 1...size where !used[candidate] {
                    let reducedCost =
                        costs[(currentRow - 1) * size + candidate - 1]
                        - rowPotential[currentRow] - columnPotential[candidate]
                    if reducedCost < minimum[candidate] {
                        minimum[candidate] = reducedCost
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
