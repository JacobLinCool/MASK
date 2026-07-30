import Foundation
import Testing

@testable import MilkTranscribeCore

@Suite("MOSS full-context speaker path")
struct MossSpeakerPathTests {
    @Test("one-hour plan preserves full context and adds two evidence-only observers")
    func oneHourWindowPlan() throws {
        let windows = try MossOverlapWindowPlanner().plan(durationSeconds: 3600)

        #expect(windows.count == 3)
        #expect(windows[0].role == .canonical)
        #expect(windows[0].context == MossSourceInterval(start: 0, end: 3600))
        #expect(windows[0].ownership == MossSourceInterval(start: 0, end: 3600))
        #expect(windows[1].role == .observer)
        #expect(windows[1].context == MossSourceInterval(start: 0, end: 2700))
        #expect(windows[1].ownership == nil)
        #expect(windows[2].role == .observer)
        #expect(windows[2].context == MossSourceInterval(start: 900, end: 3600))
        #expect(windows[2].ownership == nil)
    }

    @Test("long-recording ownership is an exact partition")
    func longRecordingOwnershipPartition() throws {
        let windows = try MossOverlapWindowPlanner().plan(durationSeconds: 7200)
        let canonical = windows.filter { $0.role == .canonical }

        #expect(canonical.map(\.context) == [
            MossSourceInterval(start: 0, end: 3600),
            MossSourceInterval(start: 1800, end: 5400),
            MossSourceInterval(start: 3600, end: 7200),
        ])
        #expect(canonical.compactMap(\.ownership) == [
            MossSourceInterval(start: 0, end: 2700),
            MossSourceInterval(start: 2700, end: 4500),
            MossSourceInterval(start: 4500, end: 7200),
        ])
    }

    @Test("every local occurrence is held out exactly once and never self-anchors")
    func montageIsCrossFitted() throws {
        let transcript = makeWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 60),
            labels: [
                ("a0", "S01", 0, 4),
                ("a1", "S01", 10, 13),
                ("a2", "S01", 20, 22),
                ("b0", "S02", 30, 35),
                ("b1", "S02", 40, 44),
                ("b2", "S02", 50, 53),
            ])
        var configuration = MossSpeakerPathConfiguration()
        configuration.maxMontageSourceSeconds = 120
        let plans = try MossIdentityMontagePlanner(
            configuration: configuration
        ).planLocalPurity(windowTranscript: transcript)

        let targets = plans.flatMap(\.items)
            .filter { $0.role == .heldOutOccurrence }
        #expect(targets.count == transcript.occurrences.count)
        #expect(Set(targets.map(\.occurrenceId)).count == targets.count)
        for plan in plans {
            let actualMontageSeconds =
                plan.items.reduce(0.0) {
                    $0 + $1.sourceContext.end - $1.sourceContext.start
                }
                + Double(max(0, plan.items.count - 1))
                    * configuration.montageSilenceSeconds
            #expect(
                actualMontageSeconds
                    <= configuration.maxMontageSourceSeconds)
            let anchors = Set(
                plan.items.filter { $0.role == .anchor }.map(\.occurrenceId))
            for target in plan.items where target.role == .heldOutOccurrence {
                #expect(!anchors.contains(target.occurrenceId))
            }
        }
    }

    @Test("held-out audit keeps natural neighbors but votes only in the target interval")
    func naturalConversationCarrier() throws {
        let transcript = makeWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 40),
            labels: [
                ("previous", "S01", 2, 10),
                ("target", "S02", 9.5, 10.2),
                ("next", "S01", 10, 22),
                ("tail", "S02", 30, 35),
            ])
        var configuration = MossSpeakerPathConfiguration()
        configuration.maxMontageSourceSeconds = 300
        let plans = try MossIdentityMontagePlanner(
            configuration: configuration
        ).planLocalPurity(windowTranscript: transcript)
        let target = try #require(
            plans.flatMap(\.items).first {
                $0.role == .heldOutOccurrence
                    && $0.occurrenceId == "target"
            })

        #expect(target.source == MossSourceInterval(start: 9.5, end: 10.2))
        #expect(target.sourceContext == MossSourceInterval(start: 2, end: 22))
        #expect(target.montageCopies.count == 1)
        #expect(target.montageContextCopies == [target.montage])
        let observation = try #require(target.montageCopies.first)
        #expect(
            abs(
                observation.start - target.montage.start
                    - (target.source.start - target.sourceContext.start))
                < 1e-12)
        #expect(
            abs(
                observation.end - target.montage.start
                    - (target.source.end - target.sourceContext.start))
                < 1e-12)
    }

    @Test("one categorical montage defers a contaminated boundary without splitting")
    func categoricalBoundaryIsDeferred() throws {
        var labels: [(id: String, label: String, start: Double, end: Double)] = []
        for index in 0..<6 {
            labels.append(
                (
                    id: "a\(index)",
                    label: "S01",
                    start: Double(index * 10),
                    end: Double(index * 10 + 9 - index)
                ))
        }
        for index in 0..<6 {
            labels.append(
                (
                    id: "b\(index)",
                    label: "S02",
                    start: Double(70 + index * 10),
                    end: Double(70 + index * 10 + 9 - index)
                ))
        }
        let transcript = makeWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 130),
            labels: labels)
        var configuration = MossSpeakerPathConfiguration()
        configuration.maxMontageSourceSeconds = 500
        let plans = try MossIdentityMontagePlanner(
            configuration: configuration
        ).planLocalPurity(windowTranscript: transcript)

        let montageTranscripts = plans.map { plan in
            let localLabels: [String: String] = Dictionary(
                uniqueKeysWithValues: plan.items.map { item in
                    let actualIdentity =
                        item.occurrenceId == "a5"
                        || item.occurrenceId.hasPrefix("b")
                        ? "MOSS-B" : "MOSS-A"
                    return (item.id, actualIdentity)
                })
            let mossOccurrences = plan.items.enumerated().flatMap {
                index, item -> [MossWindowSegmentOccurrence] in
                let observation = item.montageCopies[0]
                if item.role == .heldOutOccurrence
                    && item.occurrenceId == "a5"
                {
                    let midpoint = (observation.start + observation.end) / 2
                    return [
                        MossWindowSegmentOccurrence(
                            id: "\(plan.id)-synthetic-\(index)-a",
                            windowIndex: -1,
                            start: observation.start,
                            end: midpoint,
                            localSpeakerLabel: "MOSS-A",
                            text: "first speaker"),
                        MossWindowSegmentOccurrence(
                            id: "\(plan.id)-synthetic-\(index)-b",
                            windowIndex: -1,
                            start: midpoint,
                            end: observation.end,
                            localSpeakerLabel: "MOSS-B",
                            text: "second speaker"),
                    ]
                }
                return [
                    MossWindowSegmentOccurrence(
                        id: "\(plan.id)-synthetic-\(index)",
                        windowIndex: -1,
                        start: observation.start,
                        end: observation.end,
                        localSpeakerLabel: localLabels[item.id]!,
                        text: item.occurrenceId)
                ]
            }
            let transcriptLabels = localLabels.filter { itemId, _ in
                guard let item = plan.items.first(where: { $0.id == itemId })
                else { return false }
                return item.role != .heldOutOccurrence
                    || item.occurrenceId != "a5"
            }
            return MossIdentityMontageTranscript(
                id: plan.id,
                purpose: plan.purpose,
                foldIndex: plan.foldIndex,
                items: plan.items,
                occurrences: mossOccurrences,
                labelSecondsByItemId: Dictionary(
                    uniqueKeysWithValues: plan.items.map {
                        if $0.role == .heldOutOccurrence
                            && $0.occurrenceId == "a5"
                        {
                            let half =
                                ($0.montageCopies[0].end
                                    - $0.montageCopies[0].start) / 2
                            return ($0.id, ["MOSS-A": half, "MOSS-B": half])
                        }
                        return (
                            $0.id,
                            [
                                localLabels[$0.id]!:
                                    $0.montageCopies[0].end
                                    - $0.montageCopies[0].start
                            ]
                        )
                    }),
                localLabelByItemId: transcriptLabels)
        }
        let result = try MossCategoricalPurityInterpreter().interpretLocal(
            windowTranscripts: [transcript],
            montageTranscripts: montageTranscripts)

        #expect(result.audits.count == 12)
        #expect(result.auditedOccurrences.count == 12)
        #expect(result.tracklets.count == 2)
        #expect(
            result.audits.filter { $0.sourceOccurrenceId == "a5" }.count
                == 1)
        let deferred = try #require(
            result.audits.first {
                $0.sourceOccurrenceId == "a5"
                    && $0.disposition == .candidateBoundaryDeferred
            })
        #expect(
            deferred.disposition
                == MossOccurrencePurityDisposition.candidateBoundaryDeferred)
        #expect(deferred.originalLocalSpeakerLabel == "S01")
        #expect(deferred.resolvedTrackletId.localSpeakerLabel == "S01")
        let originalTracklet = result.tracklets.first {
            $0.id.localSpeakerLabel == "S01"
                && $0.id.purityFragmentIndex == 0
        }
        #expect(
            originalTracklet?.occurrenceIds.contains(deferred.occurrenceId)
                == true)
        let hypothesis = try #require(
            result.boundaryHypotheses.first {
                $0.sourceOccurrenceId == "a5"
            })
        #expect(hypothesis.spans.count == 2)
        #expect(
            hypothesis.spans.map(\.candidateIdentityIds)
                == [
                    ["window:0:label:S01"],
                    ["window:0:label:S02"],
                ])
    }

    @Test("same-source matrix follows label permutation without a similarity threshold")
    func sameSourcePermutation() throws {
        let left = makeWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 10),
            labels: [
                ("l-a", "S01", 0, 5),
                ("l-b", "S02", 5, 10),
            ])
        let right = makeWindow(
            index: 1,
            context: MossSourceInterval(start: 0, end: 10),
            labels: [
                ("r-b", "S09", 5, 10),
                ("r-a", "S10", 0, 5),
            ])
        let all = left.occurrences + right.occurrences
        let tracklets = all.map {
            MossSpeakerTracklet(
                id: MossSpeakerTrackletID(
                    windowIndex: $0.windowIndex,
                    localSpeakerLabel: $0.localSpeakerLabel,
                    purityFragmentIndex: 0),
                occurrenceIds: [$0.id])
        }
        let audits = all.map {
            MossLocalLabelPurityAudit(
                id: "audit-\($0.id)",
                occurrenceId: $0.id,
                originalLocalSpeakerLabel: $0.localSpeakerLabel,
                resolvedTrackletId: MossSpeakerTrackletID(
                    windowIndex: $0.windowIndex,
                    localSpeakerLabel: $0.localSpeakerLabel,
                    purityFragmentIndex: 0),
                disposition: .inlier,
                anchorOccurrenceIds: [],
                witnessIds: [])
        }
        let purity = MossLocalLabelPurityResult(
            auditedOccurrences: all,
            tracklets: tracklets,
            audits: audits,
            anchorRelationAudits: [],
            witnesses: [],
            montageTranscripts: [])

        let problem = try MossSameSourceEvidenceBuilder().build(
            windowTranscripts: [left, right],
            localPurity: purity)
        let selected = try #require(problem.sameSourceEvidence.first).cells.filter(
            \.selectedByInjectiveAssignment)

        #expect(selected.count == 2)
        #expect(
            selected.contains {
                $0.left.localSpeakerLabel == "S01"
                    && $0.right.localSpeakerLabel == "S10"
                    && $0.sharedSourceSeconds == 5
            })
        #expect(
            selected.contains {
                $0.left.localSpeakerLabel == "S02"
                    && $0.right.localSpeakerLabel == "S09"
                    && $0.sharedSourceSeconds == 5
            })
    }

    @Test("path solver traces categorical edges while preserving cannot-links")
    func pathSolverHonorsCannotLinks() throws {
        let transcript = makeWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 30),
            labels: [
                ("a", "S01", 0, 5),
                ("b", "S02", 10, 15),
                ("c", "S03", 20, 25),
            ])
        let occurrences = transcript.occurrences
        let tracklets = occurrences.map {
            MossSpeakerTracklet(
                id: MossSpeakerTrackletID(
                    windowIndex: 0,
                    localSpeakerLabel: $0.localSpeakerLabel,
                    purityFragmentIndex: 0),
                occurrenceIds: [$0.id])
        }
        let trackletByLabel = Dictionary(
            uniqueKeysWithValues: tracklets.map { ($0.id.localSpeakerLabel, $0.id) })
        let audits = occurrences.map {
            MossLocalLabelPurityAudit(
                id: "audit-\($0.id)",
                occurrenceId: $0.id,
                originalLocalSpeakerLabel: $0.localSpeakerLabel,
                resolvedTrackletId: trackletByLabel[$0.localSpeakerLabel]!,
                disposition: .inlier,
                anchorOccurrenceIds: [],
                witnessIds: [])
        }
        let a = trackletByLabel["S01"]!
        let b = trackletByLabel["S02"]!
        let c = trackletByLabel["S03"]!
        let problem = MossSpeakerPathProblem(
            windows: [transcript.window],
            occurrences: occurrences,
            tracklets: tracklets,
            localPurityAudits: audits,
            localPurityWitnesses: [],
            montageTranscripts: [],
            sameSourceEvidence: [],
            witnesses: [
                MossSpeakerPathWitness(
                    id: "same-a-b",
                    kind: .sameSourceAudio,
                    left: a,
                    right: b,
                    supportsSameIdentity: true,
                    sourceSeconds: 5,
                    sourceOccurrenceIds: ["a", "b"]),
                MossSpeakerPathWitness(
                    id: "montage-b-c",
                    kind: .forwardIdentityMontage,
                    left: b,
                    right: c,
                    supportsSameIdentity: true,
                    sourceSeconds: 4,
                    sourceOccurrenceIds: ["b", "c"]),
            ],
            cannotLinks: [MossSpeakerCannotLink(left: a, right: c)])

        let resolution = try MossSpeakerPathConstraintSolver().solve(problem)

        #expect(resolution.paths.count == 2)
        #expect(resolution.speakerIdByTracklet[a] == resolution.speakerIdByTracklet[b])
        #expect(resolution.speakerIdByTracklet[a] != resolution.speakerIdByTracklet[c])
        #expect(resolution.diagnostics.conflictingWitnessCount == 1)
    }

    @Test("leave-one-context-out audit isolates a hub-only path relation")
    func observerPathStabilityDetectsOutlierDependency() throws {
        let windows = (0..<3).map { index in
            makeWindow(
                index: index,
                context: MossSourceInterval(start: 0, end: 10),
                labels: [
                    ("w\(index)-a", "S\(index)", 0, 10)
                ])
        }
        let occurrences = windows.flatMap(\.occurrences)
        let tracklets = occurrences.map {
            MossSpeakerTracklet(
                id: MossSpeakerTrackletID(
                    windowIndex: $0.windowIndex,
                    localSpeakerLabel: $0.localSpeakerLabel,
                    purityFragmentIndex: 0),
                occurrenceIds: [$0.id])
        }
        let audits = zip(occurrences, tracklets).map { occurrence, tracklet in
            MossLocalLabelPurityAudit(
                id: "audit-\(occurrence.id)",
                occurrenceId: occurrence.id,
                originalLocalSpeakerLabel: occurrence.localSpeakerLabel,
                resolvedTrackletId: tracklet.id,
                disposition: .inlier,
                anchorOccurrenceIds: [],
                witnessIds: [])
        }
        let a = tracklets[0].id
        let b = tracklets[1].id
        let c = tracklets[2].id

        func witness(
            _ id: String,
            _ left: MossSpeakerTrackletID,
            _ right: MossSpeakerTrackletID
        ) -> MossSpeakerPathWitness {
            MossSpeakerPathWitness(
                id: id,
                kind: .sameSourceAudio,
                left: left,
                right: right,
                supportsSameIdentity: true,
                sourceSeconds: 10,
                sourceOccurrenceIds: [])
        }

        let hubProblem = MossSpeakerPathProblem(
            windows: windows.map(\.window),
            occurrences: occurrences,
            tracklets: tracklets,
            localPurityAudits: audits,
            localPurityWitnesses: [],
            montageTranscripts: [],
            sameSourceEvidence: [],
            witnesses: [
                witness("a-b", a, b),
                witness("a-c", a, c),
            ],
            cannotLinks: [])
        let unstable = try MossSpeakerPathConstraintSolver().solve(hubProblem)
        let unstableAudit = try #require(
            unstable.observerPathStabilityAudits.first)
        #expect(unstableAudit.disposition == .unstable)
        #expect(
            unstableAudit.leaveOneOutObservations.first {
                $0.omittedWindowIndex == 0
            }?.remainsConnected == false)

        var triangleProblem = hubProblem
        triangleProblem.witnesses.append(witness("b-c", b, c))
        let stable = try MossSpeakerPathConstraintSolver().solve(triangleProblem)
        let stableAudit = try #require(
            stable.observerPathStabilityAudits.first)
        #expect(stableAudit.disposition == .stable)
        #expect(
            stableAudit.leaveOneOutObservations.allSatisfy {
                $0.remainsConnected
            })
    }

    @Test("boundary commits only after two observer contexts support stable paths")
    func deferredBoundaryRequiresGlobalContextAgreement() throws {
        let canonical = makeWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 30),
            labels: [
                ("target", "A", 0, 10),
                ("anchor-b", "B", 20, 30),
            ])
        let observerOne = makeWindow(
            index: 1,
            context: MossSourceInterval(start: 0, end: 10),
            labels: [
                ("o1-a", "X", 0, 5),
                ("o1-b", "Y", 5, 10),
            ])
        let observerTwo = makeWindow(
            index: 2,
            context: MossSourceInterval(start: 0, end: 10),
            labels: [
                ("o2-a", "P", 0, 5),
                ("o2-b", "Q", 5, 10),
            ])
        let windows = [canonical, observerOne, observerTwo]
        let occurrences = windows.flatMap(\.occurrences)
        let grouped = Dictionary(grouping: occurrences) {
            MossSpeakerTrackletID(
                windowIndex: $0.windowIndex,
                localSpeakerLabel: $0.localSpeakerLabel,
                purityFragmentIndex: 0)
        }
        let tracklets = grouped.map {
            MossSpeakerTracklet(
                id: $0.key,
                occurrenceIds: $0.value.map(\.id).sorted())
        }.sorted { $0.id < $1.id }
        let trackletByOccurrence = Dictionary(
            uniqueKeysWithValues: tracklets.flatMap { tracklet in
                tracklet.occurrenceIds.map { ($0, tracklet.id) }
            })
        let audits = occurrences.map {
            MossLocalLabelPurityAudit(
                id: "audit-\($0.id)",
                occurrenceId: $0.id,
                originalLocalSpeakerLabel: $0.localSpeakerLabel,
                resolvedTrackletId: trackletByOccurrence[$0.id]!,
                disposition: .inlier,
                anchorOccurrenceIds: [],
                witnessIds: [])
        }
        let identityA = [
            trackletByOccurrence["target"]!,
            trackletByOccurrence["o1-a"]!,
            trackletByOccurrence["o2-a"]!,
        ]
        let identityB = [
            trackletByOccurrence["anchor-b"]!,
            trackletByOccurrence["o1-b"]!,
            trackletByOccurrence["o2-b"]!,
        ]
        let positiveWitnesses = [identityA, identityB].flatMap {
            identity -> [MossSpeakerPathWitness] in
            [
                MossSpeakerPathWitness(
                    id: "same-\(identity[0])-1",
                    kind: .sameSourceAudio,
                    left: identity[0],
                    right: identity[1],
                    supportsSameIdentity: true,
                    sourceSeconds: 5,
                    sourceOccurrenceIds: []),
                MossSpeakerPathWitness(
                    id: "same-\(identity[0])-2",
                    kind: .sameSourceAudio,
                    left: identity[0],
                    right: identity[2],
                    supportsSameIdentity: true,
                    sourceSeconds: 5,
                    sourceOccurrenceIds: []),
                MossSpeakerPathWitness(
                    id: "same-\(identity[1])-2",
                    kind: .sameSourceAudio,
                    left: identity[1],
                    right: identity[2],
                    supportsSameIdentity: true,
                    sourceSeconds: 5,
                    sourceOccurrenceIds: []),
            ]
        }
        let hypothesis = MossOccurrenceBoundaryHypothesis(
            id: "boundary-target",
            sourceOccurrenceId: "target",
            montageId: "local-purity",
            claimedIdentityId: "window:0:label:A",
            spans: [
                MossOccurrenceIdentitySpanHypothesis(
                    source: MossSourceInterval(start: 0, end: 5),
                    montageLabel: "M1",
                    candidateIdentityIds: ["window:0:label:A"],
                    text: "left"),
                MossOccurrenceIdentitySpanHypothesis(
                    source: MossSourceInterval(start: 5, end: 10),
                    montageLabel: "M2",
                    candidateIdentityIds: ["window:0:label:B"],
                    text: "right"),
            ])
        let problem = MossSpeakerPathProblem(
            windows: windows.map(\.window),
            occurrences: occurrences,
            tracklets: tracklets,
            localPurityAudits: audits,
            localPurityWitnesses: [],
            boundaryHypotheses: [hypothesis],
            montageTranscripts: [],
            sameSourceEvidence: [],
            witnesses: positiveWitnesses,
            cannotLinks: [
                MossSpeakerCannotLink(
                    left: identityA[0],
                    right: identityB[0])
            ])
        let resolution = try MossSpeakerPathConstraintSolver().solve(problem)
        #expect(
            resolution.observerPathStabilityAudits.allSatisfy {
                $0.disposition == .stable
            })

        let result = try MossDeferredBoundaryResolver().resolve(
            canonicalOccurrences: [canonical.occurrences[0]],
            problem: problem,
            resolution: resolution)
        let audit = try #require(result.first)
        #expect(audit.disposition == .committed)
        #expect(audit.supportingWindowIndices == [1, 2])
        #expect(audit.resolvedSegments.count == 2)
        #expect(
            audit.resolvedSegments[0].speakerId
                != audit.resolvedSegments[1].speakerId)
        #expect(audit.resolvedSegments.map(\.start) == [0, 5])
        #expect(audit.resolvedSegments.map(\.end) == [5, 10])
    }

    @Test("observer integration preserves canonical atoms and adds path-only evidence")
    func observerIntegrationDoesNotInventPurity() throws {
        let canonical = makeWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 10),
            labels: [("canonical-a", "A", 0, 10)])
        let observer = makeWindow(
            index: 1,
            context: MossSourceInterval(start: 0, end: 10),
            labels: [("observer-x", "X", 0, 10)])
        let canonicalTracklet = MossSpeakerTrackletID(
            windowIndex: 0,
            localSpeakerLabel: "A",
            purityFragmentIndex: 0)
        let canonicalPurity = MossLocalLabelPurityResult(
            auditedOccurrences: canonical.occurrences,
            tracklets: [
                MossSpeakerTracklet(
                    id: canonicalTracklet,
                    occurrenceIds: ["canonical-a"])
            ],
            audits: [
                MossLocalLabelPurityAudit(
                    id: "audit-canonical-a",
                    occurrenceId: "canonical-a",
                    originalLocalSpeakerLabel: "A",
                    resolvedTrackletId: canonicalTracklet,
                    disposition: .inlier,
                    anchorOccurrenceIds: [],
                    witnessIds: [])
            ],
            boundaryHypotheses: [
                MossOccurrenceBoundaryHypothesis(
                    id: "hypothesis-canonical-a",
                    sourceOccurrenceId: "canonical-a",
                    montageId: "m",
                    claimedIdentityId: "window:0:label:A",
                    spans: [])
            ],
            anchorRelationAudits: [],
            witnesses: [],
            montageTranscripts: [])

        let integrated = try MossObserverTranscriptIntegrator().integrate(
            canonicalPurity: canonicalPurity,
            canonicalTranscript: canonical,
            observerTranscripts: [observer])

        #expect(integrated.auditedOccurrences.count == 2)
        #expect(integrated.tracklets.count == 2)
        #expect(integrated.boundaryHypotheses.count == 1)
        let observerAudit = try #require(
            integrated.audits.first {
                $0.occurrenceId == "observer-x"
            })
        #expect(observerAudit.disposition == .observerPathOnly)
        #expect(observerAudit.witnessIds.isEmpty)
    }

    @Test("global audit cross-fits every target through two disjoint anchor banks")
    func globalAuditPlannerUsesDisjointAnchorBanks() throws {
        let occurrences = (0..<24).map { index in
            MossWindowSegmentOccurrence(
                id: "occurrence-\(index)",
                windowIndex: 0,
                start: Double(index * 4),
                end: Double(index * 4 + 3),
                localSpeakerLabel: index.isMultiple(of: 2) ? "A" : "B",
                text: "turn \(index)")
        }
        let window = MossContextWindow(
            index: 0,
            context: MossSourceInterval(start: 0, end: 100),
            ownership: MossSourceInterval(start: 0, end: 100))
        let trackletA = MossSpeakerTrackletID(
            windowIndex: 0,
            localSpeakerLabel: "A",
            purityFragmentIndex: 0)
        let trackletB = MossSpeakerTrackletID(
            windowIndex: 0,
            localSpeakerLabel: "B",
            purityFragmentIndex: 0)
        let problem = MossSpeakerPathProblem(
            windows: [window],
            occurrences: occurrences,
            tracklets: [
                MossSpeakerTracklet(
                    id: trackletA,
                    occurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "A"
                    }.map(\.id)),
                MossSpeakerTracklet(
                    id: trackletB,
                    occurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "B"
                    }.map(\.id)),
            ],
            localPurityAudits: [],
            localPurityWitnesses: [],
            montageTranscripts: [],
            sameSourceEvidence: [],
            witnesses: [],
            cannotLinks: [])
        let speakerByOccurrence = Dictionary(
            uniqueKeysWithValues: occurrences.map {
                (
                    $0.id,
                    $0.localSpeakerLabel == "A"
                        ? "path-a" : "path-b"
                )
            })
        let resolution = MossSpeakerPathResolution(
            paths: [
                MossSpeakerPath(
                    speakerId: "path-a",
                    orderedTrackletIds: [trackletA],
                    anchorOccurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "A"
                    }.map(\.id)),
                MossSpeakerPath(
                    speakerId: "path-b",
                    orderedTrackletIds: [trackletB],
                    anchorOccurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "B"
                    }.map(\.id)),
            ],
            speakerIdByTracklet: [
                trackletA: "path-a",
                trackletB: "path-b",
            ],
            speakerIdByOccurrence: speakerByOccurrence,
            diagnostics: MossSpeakerPathDiagnostics(
                windowCount: 1,
                trackletCount: 2,
                sameSourceWitnessCount: 0,
                identityMontageWitnessCount: 0,
                repairWitnessCount: 0,
                localPurityOutlierCount: 0,
                globalPurityOutlierCount: 0,
                conflictingWitnessCount: 0,
                inferredSpeakerCount: 2,
                stableObserverPathCount: 0,
                unstableObserverPathCount: 0,
                insufficientObserverPathCount: 2))
        var configuration = MossSpeakerPathConfiguration()
        configuration.maxMontageSourceSeconds = 1000
        let plans = try MossGlobalPurityMontagePlanner(
            configuration: configuration
        ).plan(problem: problem, resolution: resolution)

        let targetItems: [MossIdentityMontageItem] =
            plans.flatMap { $0.items }.filter {
            $0.role == .heldOutOccurrence
        }
        let targetCounts: [String: Int] = Dictionary(
            grouping: targetItems, by: { $0.occurrenceId }
        ).mapValues(\.count)
        #expect(targetItems.count == occurrences.count * 2)
        #expect(targetCounts.values.allSatisfy { $0 == 2 })
        for fold in 0..<2 {
            let passZeroPlans = plans.filter {
                $0.foldIndex == fold && $0.auditPassIndex == 0
            }
            let passOnePlans = plans.filter {
                $0.foldIndex == fold && $0.auditPassIndex == 1
            }
            let passZeroItems = passZeroPlans.flatMap { $0.items }
            let passOneItems = passOnePlans.flatMap { $0.items }
            let passZeroAnchors = Set(
                passZeroItems.filter {
                    $0.role == .anchor
                }.map(\.occurrenceId))
            let passOneAnchors = Set(
                passOneItems.filter {
                    $0.role == .anchor
                }.map(\.occurrenceId))
            #expect(!passZeroAnchors.isEmpty)
            #expect(!passOneAnchors.isEmpty)
            #expect(passZeroAnchors.isDisjoint(with: passOneAnchors))
        }
    }

    @Test("global audit reassigns only on two-pass agreement and audits relation outliers")
    func globalAuditInterpreterDefersMixedJudgments() throws {
        func item(
            _ id: String,
            role: MossIdentityMontageItemRole,
            speaker: String?,
            occurrence: String,
            start: Double
        ) -> MossIdentityMontageItem {
            MossIdentityMontageItem(
                id: id,
                role: role,
                expectedIdentityId: speaker,
                occurrenceId: occurrence,
                source: MossSourceInterval(
                    start: start, end: start + 1),
                montage: MossSourceInterval(
                    start: start, end: start + 1))
        }
        func transcript(
            id: String,
            pass: Int,
            includeTargets: Bool,
            mergedAnchors: Bool,
            firstTargetLabel: String = "LB",
            secondTargetLabel: String = "LB"
        ) -> MossIdentityMontageTranscript {
            let anchors = [
                item(
                    "\(id)-a0", role: .anchor, speaker: "path-a",
                    occurrence: "\(id)-source-a0", start: 0),
                item(
                    "\(id)-a1", role: .anchor, speaker: "path-a",
                    occurrence: "\(id)-source-a1", start: 1),
                item(
                    "\(id)-a2", role: .anchor, speaker: "path-a",
                    occurrence: "\(id)-source-a2", start: 2),
                item(
                    "\(id)-b0", role: .anchor, speaker: "path-b",
                    occurrence: "\(id)-source-b0", start: 3),
                item(
                    "\(id)-b1", role: .anchor, speaker: "path-b",
                    occurrence: "\(id)-source-b1", start: 4),
                item(
                    "\(id)-b2", role: .anchor, speaker: "path-b",
                    occurrence: "\(id)-source-b2", start: 5),
            ]
            let targets = includeTargets
                ? [
                    item(
                        "\(id)-target-reassign",
                        role: .heldOutOccurrence,
                        speaker: "path-a",
                        occurrence: "target-reassign",
                        start: 6),
                    item(
                        "\(id)-target-mixed",
                        role: .heldOutOccurrence,
                        speaker: "path-a",
                        occurrence: "target-mixed",
                        start: 7),
                ] : []
            var labels = Dictionary(
                uniqueKeysWithValues: anchors.map {
                    (
                        $0.id,
                        mergedAnchors
                            ? "MERGED"
                            : ($0.expectedIdentityId == "path-a"
                                ? "LA" : "LB")
                    )
                })
            if includeTargets {
                labels["\(id)-target-reassign"] = firstTargetLabel
                labels["\(id)-target-mixed"] = secondTargetLabel
            }
            return MossIdentityMontageTranscript(
                id: id,
                purpose: .globalPurity,
                foldIndex: 0,
                auditPassIndex: pass,
                items: anchors + targets,
                occurrences: [],
                localLabelByItemId: labels)
        }
        let result = try MossGlobalPurityMontageInterpreter().interpret(
            canonicalOccurrenceIds: [
                "target-reassign",
                "target-mixed",
            ],
            montageTranscripts: [
                transcript(
                    id: "pass-0", pass: 0, includeTargets: true,
                    mergedAnchors: false),
                transcript(
                    id: "pass-1", pass: 1, includeTargets: true,
                    mergedAnchors: false,
                    secondTargetLabel: "LA"),
                transcript(
                    id: "relation-outlier", pass: 1,
                    includeTargets: false, mergedAnchors: true),
            ])

        let reassigned = try #require(
            result.audits.first {
                $0.occurrenceId == "target-reassign"
            })
        #expect(reassigned.resolvedSpeakerId == "path-b")
        #expect(reassigned.disposition == .globalPathReassigned)
        let mixed = try #require(
            result.audits.first {
                $0.occurrenceId == "target-mixed"
            })
        #expect(mixed.resolvedSpeakerId == "path-a")
        #expect(mixed.disposition == .ambiguousPathDeferred)
        #expect(
            result.anchorRelationAudits.first {
                $0.leftIdentityId == "path-a"
                    && $0.rightIdentityId == "path-b"
            }?.disposition == .unstable)
    }

    @Test("anchored context keeps one continuous carrier and cross-fits every target")
    func anchoredContextPlannerPreservesConversation() throws {
        let occurrences = (0..<24).map { index in
            MossWindowSegmentOccurrence(
                id: "anchored-occurrence-\(index)",
                windowIndex: 0,
                start: Double(index * 4),
                end: Double(index * 4 + 3),
                localSpeakerLabel:
                    index.isMultiple(of: 2) ? "A" : "B",
                text: "turn \(index)")
        }
        let windows = [
            MossContextWindow(
                index: 0,
                context: MossSourceInterval(
                    start: 0, end: 100),
                ownership: MossSourceInterval(
                    start: 0, end: 100)),
            MossContextWindow(
                index: 1,
                role: .observer,
                context: MossSourceInterval(
                    start: 0, end: 70),
                ownership: nil),
            MossContextWindow(
                index: 2,
                role: .observer,
                context: MossSourceInterval(
                    start: 30, end: 100),
                ownership: nil),
        ]
        let trackletA = MossSpeakerTrackletID(
            windowIndex: 0,
            localSpeakerLabel: "A",
            purityFragmentIndex: 0)
        let trackletB = MossSpeakerTrackletID(
            windowIndex: 0,
            localSpeakerLabel: "B",
            purityFragmentIndex: 0)
        let problem = MossSpeakerPathProblem(
            windows: windows,
            occurrences: occurrences,
            tracklets: [
                MossSpeakerTracklet(
                    id: trackletA,
                    occurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "A"
                    }.map(\.id)),
                MossSpeakerTracklet(
                    id: trackletB,
                    occurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "B"
                    }.map(\.id)),
            ],
            localPurityAudits: [],
            localPurityWitnesses: [],
            montageTranscripts: [],
            sameSourceEvidence: [],
            witnesses: [],
            cannotLinks: [])
        let speakerByOccurrence = Dictionary(
            uniqueKeysWithValues: occurrences.map {
                (
                    $0.id,
                    $0.localSpeakerLabel == "A"
                        ? "path-a" : "path-b"
                )
            })
        let diagnostics = MossSpeakerPathDiagnostics(
            windowCount: 3,
            trackletCount: 2,
            sameSourceWitnessCount: 0,
            identityMontageWitnessCount: 0,
            repairWitnessCount: 0,
            localPurityOutlierCount: 0,
            globalPurityOutlierCount: 0,
            conflictingWitnessCount: 0,
            inferredSpeakerCount: 2,
            stableObserverPathCount: 2,
            unstableObserverPathCount: 0,
            insufficientObserverPathCount: 0)
        func stability(
            _ speakerId: String
        ) -> MossObserverPathStabilityAudit {
            MossObserverPathStabilityAudit(
                speakerId: speakerId,
                representedWindowIndices: [0, 1, 2],
                leaveOneOutObservations: [],
                disposition: .stable)
        }
        let resolution = MossSpeakerPathResolution(
            paths: [
                MossSpeakerPath(
                    speakerId: "path-a",
                    orderedTrackletIds: [trackletA],
                    anchorOccurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "A"
                    }.map(\.id)),
                MossSpeakerPath(
                    speakerId: "path-b",
                    orderedTrackletIds: [trackletB],
                    anchorOccurrenceIds: occurrences.filter {
                        $0.localSpeakerLabel == "B"
                    }.map(\.id)),
            ],
            speakerIdByTracklet: [
                trackletA: "path-a",
                trackletB: "path-b",
            ],
            speakerIdByOccurrence: speakerByOccurrence,
            diagnostics: diagnostics,
            observerPathStabilityAudits: [
                stability("path-a"),
                stability("path-b"),
            ])
        var configuration = MossSpeakerPathConfiguration()
        configuration.canonicalContextSeconds = 100
        configuration.canonicalHopSeconds = 50
        configuration.observerContextsForOneHour = [
            MossSourceInterval(start: 0, end: 70),
            MossSourceInterval(start: 30, end: 100),
        ]
        configuration.anchoredConversationContextsForOneHour = [
            MossSourceInterval(start: 0, end: 100)
        ]
        configuration.maxMontageSourceSeconds = 100
        let plans = try MossAnchoredContextPlanner(
            configuration: configuration
        ).plan(problem: problem, resolution: resolution)

        #expect(plans.count == 4)
        for plan in plans {
            #expect(
                plan.conversationMontage.end
                    - plan.conversationMontage.start == 100)
            #expect(plan.sourceWindow.index == 0)
            let anchorIds = Set(
                plan.anchorItems.map(\.occurrenceId))
            #expect(
                plan.targetOccurrences.allSatisfy {
                    !anchorIds.contains($0.id)
                })
        }
        let observations = Dictionary(
            grouping: plans.flatMap { plan in
                plan.targetOccurrences.map {
                    (
                        id: $0.id,
                        window: plan.sourceWindow.index,
                        pass: plan.auditPassIndex
                    )
                }
            },
            by: \.id)
        #expect(observations.count == occurrences.count)
        #expect(
            observations["anchored-occurrence-0"]?.count == 2)
        #expect(
            observations["anchored-occurrence-12"]?.count == 2)
        #expect(
            observations["anchored-occurrence-23"]?.count == 2)
        for fold in 0..<2 {
            let passZero = Set(
                plans.filter {
                    $0.foldIndex == fold
                        && $0.auditPassIndex == 0
                }.flatMap(\.anchorItems)
                    .map(\.occurrenceId))
            let passOne = Set(
                plans.filter {
                    $0.foldIndex == fold
                        && $0.auditPassIndex == 1
                }.flatMap(\.anchorItems)
                    .map(\.occurrenceId))
            #expect(passZero.isDisjoint(with: passOne))
        }
    }

    @Test("full-hour anchored context requires agreement across both passes")
    func anchoredContextInterpreterTracesStablePath() throws {
        func anchor(
            _ id: String,
            path: String,
            start: Double
        ) -> MossIdentityMontageItem {
            MossIdentityMontageItem(
                id: id,
                role: .anchor,
                expectedIdentityId: path,
                occurrenceId: "\(id)-source",
                source: MossSourceInterval(
                    start: start, end: start + 1),
                montage: MossSourceInterval(
                    start: start, end: start + 1))
        }
        let targets = [
            MossWindowSegmentOccurrence(
                id: "stable-target",
                windowIndex: 0,
                start: 10,
                end: 11,
                localSpeakerLabel: "A",
                text: "stable"),
            MossWindowSegmentOccurrence(
                id: "mixed-target",
                windowIndex: 0,
                start: 20,
                end: 21,
                localSpeakerLabel: "A",
                text: "mixed"),
        ]
        func transcript(
            windowIndex: Int,
            pass: Int,
            mixedLabel: String
        ) -> MossAnchoredContextTranscript {
            let id = "w\(windowIndex)-p\(pass)"
            let anchors = (0..<3).map {
                anchor(
                    "\(id)-a\($0)",
                    path: "path-a",
                    start: Double($0))
            } + (0..<3).map {
                anchor(
                    "\(id)-b\($0)",
                    path: "path-b",
                    start: Double($0 + 3))
            }
            let anchorLabels = Dictionary(
                uniqueKeysWithValues: anchors.map {
                    (
                        $0.id,
                        $0.expectedIdentityId == "path-a"
                            ? "LA" : "LB"
                    )
                })
            return MossAnchoredContextTranscript(
                id: id,
                sourceWindow: MossContextWindow(
                    index: windowIndex,
                    role: .observer,
                    context: MossSourceInterval(
                        start: 0, end: 30),
                    ownership: nil),
                foldIndex: 0,
                auditPassIndex: pass,
                anchorItems: anchors,
                targetOccurrences: targets,
                conversationMontage: MossSourceInterval(
                    start: 6, end: 36),
                montageOccurrences: [],
                conversationOccurrences: [],
                labelSecondsByAnchorItemId: [:],
                localLabelByAnchorItemId: anchorLabels,
                labelSecondsByTargetOccurrenceId: [:],
                localLabelByTargetOccurrenceId: [
                    "stable-target": "LB",
                    "mixed-target": mixedLabel,
                ])
        }
        let result = try MossAnchoredContextInterpreter()
            .interpret(
                canonicalOccurrenceIds: [
                    "stable-target",
                    "mixed-target",
                ],
                preliminarySpeakerIdByOccurrence: [
                    "stable-target": "path-a",
                    "mixed-target": "path-a",
                ],
                transcripts: [
                    transcript(
                        windowIndex: 0,
                        pass: 0,
                        mixedLabel: "LB"),
                    transcript(
                        windowIndex: 0,
                        pass: 1,
                        mixedLabel: "LA"),
                ])

        let stable = try #require(
            result.audits.first {
                $0.occurrenceId == "stable-target"
            })
        #expect(stable.resolvedSpeakerId == "path-b")
        #expect(stable.disposition == .globalPathReassigned)
        let mixed = try #require(
            result.audits.first {
                $0.occurrenceId == "mixed-target"
            })
        #expect(mixed.resolvedSpeakerId == "path-a")
        #expect(mixed.disposition == .ambiguousPathDeferred)
        #expect(
            result.anchorRelationAudits.first {
                $0.leftIdentityId == "path-a"
                    && $0.rightIdentityId == "path-b"
            }?.disposition == .unanimousDifferent)
    }

    private func makeWindow(
        index: Int,
        context: MossSourceInterval,
        labels: [(id: String, label: String, start: Double, end: Double)]
    ) -> MossWindowTranscript {
        let window = MossContextWindow(
            index: index,
            role: index == 0 ? .canonical : .observer,
            context: context,
            ownership: index == 0 ? context : nil)
        return MossWindowTranscript(
            window: window,
            occurrences: labels.map {
                MossWindowSegmentOccurrence(
                    id: $0.id,
                    windowIndex: index,
                    start: $0.start,
                    end: $0.end,
                    localSpeakerLabel: $0.label,
                    text: $0.id)
            },
            language: nil)
    }
}
