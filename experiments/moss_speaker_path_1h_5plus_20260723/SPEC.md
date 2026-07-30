# MOSS full-context speaker-path experiment

## Objective

Demonstrate `mask_speaker_attribution_accuracy_v1 > 0.975`, without rounding, on
Mandarin Chinese (`zh`) and English (`en`) independently. Every acceptance recording
must be continuous, exactly 3,600 seconds, previously untouched by this architecture,
and contain at least five reference speakers. The minimum score across all recordings
is the headline result; averages cannot hide a failure.

This experiment does not train a model. It treats
`OpenMOSS-Team/MOSS-Transcribe-Diarize` as the sole recording-internal speaker
reasoner and adds an auditable long-recording identity path around it.

## Frozen metric

- metric: `mask_speaker_attribution_accuracy_v1`
- raster step: 10 ms
- reference boundary collar: 250 ms
- reference-overlap frames: excluded
- anonymous-speaker mapping: global one-to-one maximum-weight assignment
- attribution-only hypothesis gaps: nearest decoded speaker
- acceptance: every recording is strictly greater than `0.975`
- attempts per acceptance recording: one
- minimum acceptance recordings: three Mandarin and three English

DER, missed speech, false alarm, confusion seconds, detected speaker count, per-speaker
accuracy, and runtime are secondary diagnostics and never replace the primary metric.

## Architecture under test

The current development architecture is
`moss_full_context_speaker_path_v8`:

1. MOSS transcribes deterministic overlapping long-context windows.
2. One longest-context window owns each source interval. Other windows are independent
   observations and cannot emit duplicate canonical text.
3. Every MOSS segment is an occurrence. A `(window, local label)` group is a provisional
   path node, not a recording-global identity.
4. Every occurrence receives a leave-one-out categorical MOSS audit. The montage
   contains independent anchors from its claimed local identity, contrast anchors from
   every other active identity, and the held-out occurrence. The occurrence cannot be
   one of its own anchors.
5. A local montage may propose source-aligned identity spans and speaker boundaries,
   but it cannot split or reassign the occurrence before global paths exist. Missing
   and contradictory observations remain explicit deferred evidence.
6. Raw `(window, local label)` nodes become ordered provisional tracklets. Exact
   duplicate source-time observations connect them across the canonical and observer
   contexts. Same-window labels are hard cannot-links.
7. Forward and backward identity montages connect dormant or re-entering tracklets.
   The global solver assigns every tracklet to one complete speaker path while honoring
   categorical cannot-links.
8. Every stable global path contributes three cross-fitted roster anchors. MOSS sees
   those anchors followed by the exact, uninterrupted 3,600-second recording, copied
   once and still in source order. The 0.9B model and the pinned local snapshot expose
   a 128k text context and support up to 90 minutes, so the previous 3,600-second
   materialization limit is not a model constraint. Each target fold is decoded twice
   using disjoint anchor banks.
9. A canonical occurrence may move to another existing path only when both anchor
   banks agree and the two paths remain categorically different in every full-hour
   anchored-context same-speaker audit. Missing, novel, shared-label, and
   pass-disagreement observations remain deferred.
10. A proposed internal boundary is committed only when independent contexts support
    both sides and the identities remain stable under leave-one-context-out
    reconstruction. Disagreement remains explicit evidence; there is no embedding
    threshold.
11. Only ownership-window text and timestamps are projected to the final transcript.

There is no Fluid diarization, AHC, embedding clustering, cosine gate, oracle speaker
count, raw-label fallback, reference-conditioned retry, or per-recording parameter
search. Voice embeddings may be used only after this path is complete to associate a
recording-global identity with a saved person.

## Frozen structural settings

The settings below are runtime-capacity and evidence-layout choices. They are frozen
before holdout inference and are not accuracy thresholds.

- canonical MOSS context: at most 3,600 seconds
- canonical context hop for recordings longer than one hour: 1,800 seconds
- one-hour observer contexts used by the preliminary path graph: `[0, 2700]` and
  `[900, 3600]`
- ownership boundaries: midpoints between adjacent canonical context centers
- montage silence separator: 0.50 seconds
- maximum materialized montage duration: 1,800 seconds, including every silence
  separator; this bounds checkpoint latency while source-window inference remains
  full-context
- held-out audit folds: deterministic even/odd occurrence rank
- anchors per identity per fold: up to three, selected by descending source duration,
  then distance from source-window edge, then stable occurrence ID
- held-out target capsule: one unmodified natural conversation carrier containing the
  immediately preceding occurrence, the held-out occurrence, and the immediately
  following occurrence from the same MOSS source context; at a window boundary the
  available pair is used
- target source interval: always the complete MOSS occurrence, never an
  RTTM/VAD-derived interval
- target decision interval: only the exact held-out occurrence inside the carrier;
  neighboring audio preserves turn-taking and timestamp observability but never votes
  for the target
- anchor carrier: the complete anchor occurrence only; anchors are selected from the
  longest available segments and do not need duplicated neighboring conversation
- decoding: temperature zero, single categorical MOSS result
- anchored path conversation carrier: the exact, uninterrupted `[0, 3600]` recording,
  materialized once after the roster anchors
- anchored path context limit: at most 5,400 materialized seconds including anchors,
  every separator, and the full conversation carrier; this is the model's published
  90-minute input contract, not an accuracy parameter
- anchored path target isolation: one plan interprets only one deterministic target
  fold, while every roster anchor comes from the opposite fold; a target occurrence
  is never copied into its own roster

For recordings longer than one hour, the same fixed window and bounded-montage policy
continues indefinitely; no length-dependent alternate algorithm exists.

Development architecture configs v1 and v2 isolated each target from its original
conversation. V1 failed on a 0.8-second `嗯`. V2 repeated the target three times, but
the append-only attempt-5 observation showed that all three copies of a 0.5-second `对`
fell into explicit gaps between timestamped MOSS outputs. Repetition was therefore
falsified and removed rather than retained as a fallback.

Development config v3 implements architecture v2's natural conversation carrier. Its width is determined
only by transcript adjacency, not a tuned number of seconds. The complete carrier is
materialized once, while categorical evidence is intersected only with the exact
held-out source interval. A target containing several timestamped categorical labels
is split into source-aligned purity fragments; it is not collapsed by plurality.
Completely unobserved targets and ambiguous anchor rosters remain strict failures.
Nearest-label filling, acoustic thresholds, and the original local label as a fallback
remain forbidden.

Development attempt 7 then proved that a natural carrier can still leave an entire
short backchannel unobserved. Architecture v3 does not inherit its raw local label.
Instead it creates a unique unresolved tracklet with no positive or negative identity
witness. That atom may join a speaker only through same-source evidence from another
overlapping full-context MOSS window or a later path-conditioned montage. A final
unresolved atom is an explicit pipeline failure, not a fallback assignment.

Config v4 removed neighboring context from the already-long anchor excerpts and tested
3,600 seconds of source audio per montage. Attempt 8 exposed that source-only
accounting omitted silence separators and made actual materialized audio exceed the
declared limit. That run was terminated and is ineligible.

Architecture v4 / config v5 counts source carriers and all separators together, caps
each montage at 1,800 actual seconds, and writes a create-once checkpoint immediately
after every MOSS montage. The canonical source-window inference remains a full
3,600-second context; only the auditable identity montage is bounded and resumed.

The same-speaker decision between anchor identities is itself cross-batch audited.
Every montage supplies a categorical same/different observation for every anchor pair.
Only unanimous same observations join their identity components; unanimous different
observations create separation evidence. Mixed observations are recorded as unstable
MOSS relation outliers and never force a merge. A target whose montage label touches
several still-distinct components becomes an unresolved path atom for later
same-source/path evidence.

Architecture v5 removes that eager fragmentation rule. Attempt 10 expanded 753 raw
occurrences into 1,574 fragments and 43 provisional tracklets; bidirectional path
montages in attempt 14 could contract them only to 32 paths and scored
`0.7724035533633642`. This falsifies "split first, merge later." In v5, the raw
occurrence and raw local-label tracklet remain the path atoms. The source-aligned
montage spans are retained as boundary hypotheses. A hypothesis has no authority to
create a speaker until the global multi-context path graph is solved and the proposed
left/right identities survive leave-one-context-out reconstruction. Mixed MOSS
same-speaker judgments remain relation outliers rather than votes.

Architecture v6 adds the missing independent evidence source after attempt 19 showed
that the canonical and two observer source views have a per-frame development oracle
of only `0.9598359211817702`; even adding the existing local montage hypotheses raises
that diagnostic ceiling only to `0.9629636287159502`. Multi-view selection therefore
cannot meet the target. Every canonical occurrence is now audited twice against the
seven stable global paths. The two passes use disjoint anchor banks from the opposite
cross-fit fold. A target reassignment is admissible only when both passes produce the
same unique path identity. Missing, novel, ambiguous, or mixed observations remain
deferred. Global anchor same/different relations are audited across all montage
batches; mixed relations are MOSS judgment outliers and never merge paths.

Architecture v7 rejects v6's rearranged target-carrier montage. Attempt 21 completed
17 such montages and 1,506 target observations, but its 79 two-pass reassignments
reduced development accuracy from `0.9413357108704014` to
`0.924402949392254`. Fifteen long, originally correct `speaker-002` occurrences were
consistently relabelled `speaker-003` even though the two paths were categorically
different in all 17 anchor-relation observations. The two uninterrupted observer
contexts mostly preserved `speaker-002` through that interval. Independent anchor
banks therefore do not compensate for destroying the temporal speaker path.

V7 prepends the same cross-fitted global roster to a complete long conversation
carrier. The conversation audio remains in source order and is materialized once.
Two anchor banks detect roster outliers; two overlapping long contexts detect path
outliers. The target remains held out from roster anchors by fold. This is a new MOSS
observation, not a selector over v6 evidence: the append-only all-evidence diagnostic
showed that even a reference oracle over every v5/v6 candidate reaches only
`0.9735870491337688`, below the strict gate.

Attempt 22 falsified the v7 split-context reconstruction. All eight MOSS calls
completed, all checkpoint hashes matched, every one of 753 occurrences had the
expected two or four cross-fitted observations, and the disjoint anchor banks had no
overlap. Nevertheless, the separate score was only `0.9417958793352004`, versus the
v5 baseline `0.9413357108704014`. The 71 accepted reassignments contributed only
`+5.46` net correct seconds. A reference-only diagnostic found that the union of all
source, local, and anchored candidates has an oracle of `0.9759202470529446`: the
evidence barely contains enough information, but v7 does not select it reliably.

Architecture v8 removes the artificial split before adding a more elaborate graph
decoder. Each of the two deterministic target folds receives two independent
full-hour MOSS observations with disjoint anchor banks, for exactly four long calls.
The complete one-hour conversation provides the model's native long-range speaker
memory while the prepended roster registers local labels to already-stable global
paths. The held-out occurrence still appears naturally in the conversation but is
never duplicated as one of its own roster anchors. If the local implementation cannot
complete this 3,600-second carrier plus anchors under the frozen 5,400-second limit,
v8 fails; it may not fall back to v7 windows.

Attempt 23 subsequently completed all four v8 calls without truncation. Every
checkpoint observed 21/21 anchors, all conversation carriers reached the recording
tail, all 753 occurrences had exactly two observations, and both target folds had
disjoint anchor banks. The separate score was only `0.9415082740447009`. Thus the
2,700-second split was not the root cause. The 73 accepted reassignments added only
`3.95` net correct seconds. A reference-only evidence diagnostic measured:

- baseline plus v8 full-hour candidates: `0.9653795131561445`;
- all source views plus v8 candidates: `0.9714839354469925`;
- all source, local-boundary, and v8 candidates: `0.9771785201988791`.

The strict gate is present only in the union of every hard-label evidence source, with
insufficient margin for a generalizable selector. Architecture revisions after v8
must add information from inside MOSS decoding or an independently cross-fitted path
verifier. They may not retry window layouts, tune an acceptance threshold, or repeat
the previously falsified single-centroid ERes2NetV2 majority architecture, which
scored `0.8563552526062549` on its untouched one-hour holdout.

## Development and holdout split

Development audio and RTTM may be used after reference-free inference for architecture
iteration:

- Mandarin: AISHELL-4 `train_L/R001`, including the existing continuous 3,600-second
  `20200706` development recording.
- English: ICSI `Bed008` SDM channel 6, first continuous 3,600 seconds.

Acceptance uses the already frozen, reference-free six-recording corpus:

- Mandarin: three AISHELL-4 R002 one-hour composites.
- English: ICSI `Bro003`, `Bro004`, and `Bro005`, each a continuous first hour.

The acceptance RTTM, speaker IDs, and speaker count are unavailable to inference.
Development and acceptance raw records live in disjoint create-once directories.

## Prior evidence and rejected mechanism

The append-only predecessor evidence contains a continuous 3,600-second, seven-speaker
Mandarin development run:

- MOSS single full-context attribution: `0.94671752486887` in the canonical predecessor
  table (`0.945355782799482` in an independent direct raster diagnostic whose boundary
  implementation differs slightly).
- Aligning 1,200-, 2,700-, and 3,600-second local labels to the full-context roster and
  majority voting: `0.9453364520306973`.
- Even choosing the correct label whenever any of those three views happened to be
  correct has a diagnostic ceiling of only `0.9492683304015`.

Therefore simple label alignment, clustering, threshold tuning, or multi-view voting is
not an eligible repair. The experiment must test the held-out source occurrence against
independent identity anchors inside MOSS itself.

## Evidence contract

- `runs/raw/` is append-only. A failed invocation remains evidence.
- Every raw record hashes the configuration, source audio, MOSS model snapshot, and
  executable revision.
- Raw evidence retains every context window, occurrence, montage layout, montage MOSS
  output, categorical identity mapping, purity audit, path witness, path assignment,
  and final segment.
- References are opened only by a separate scoring command after inference succeeds.
- Development architecture revisions receive new run IDs and immutable raw records.
- Any semantic change after settings are frozen creates a new experiment ID.
- Canonical transforms are deterministic and write create-once tables plus a manifest
  containing input/output hashes and row counts.

## Acceptance gate

The objective remains unverified until all of the following are true:

1. unit and integration tests cover ownership partitioning, occurrence-level
   leave-one-out exclusion, contaminated-label splitting, categorical reassignment,
   cannot-link enforcement, dormant-speaker re-entry, deterministic ties, and
   append-only evidence;
2. one continuous 3,600-second Mandarin development recording with at least five
   reference speakers is strictly above `0.975`;
3. one continuous 3,600-second English development recording with at least five
   reference speakers is strictly above `0.975`;
4. architecture and configuration are frozen;
5. one reference-free attempt is executed on each of the six acceptance recordings;
6. every acceptance recording is strictly above `0.975`; and
7. the minimum-recording result, failure inventory, hashes, commands, and raw evidence
   paths are reported.

## Spec revision log

- 2026-07-23, architecture v5 development revision:
  - Changed the pre-path row grain from montage-emitted purity fragments to unmodified
    raw MOSS occurrences grouped by `(window, local label)`.
  - Local montage spans are now immutable boundary hypotheses; splitting and
    reassignment are delayed until global path stability is available.
  - Added leave-one-context-out path stability as a reference-free development gate.
  - Reason: inspected attempts 10 and 14 showed structural over-fragmentation
    (753 occurrences -> 1,574 fragments -> 43 tracklets -> 32 final paths) and a
    development score of `0.7724035533633642`.
  - Prior raw records and score tables remain valid evidence for architectures v1-v4
    but are not comparable as v5 path-atom outputs. V5 receives new run and attempt
    identifiers and never overwrites those records.
- 2026-07-23, architecture v6 development revision:
  - Added two-pass global path-conditioned occurrence auditing with disjoint anchor
    banks and cross-batch anchor-relation outlier detection.
  - Reason: the three source-context views produced seven stable principal paths, but
    committed no score-changing correction; their development oracle, including local
    hypotheses, remained below the frozen 0.975 gate.
  - Results from attempts 16–20 had been inspected. They remain architecture-v5
    evidence and are not silently reinterpreted as v6 outputs.
  - Attempt 21 subsequently completed the frozen v6 reference-free inference before
    its development reference was opened. It scored `0.924402949392254`, below both
    the `> 0.975` gate and the v5 baseline. A new append-only diagnostic may inspect
    which of the already-frozen 79 reassignments were beneficial or harmful, but may
    not retroactively select them or change attempt 21.
- 2026-07-23, architecture v7 development revision:
  - Replaced independently rearranged occurrence carriers with one uninterrupted
    2,700-second conversation carrier after the global anchor roster.
  - Retained two cross-fit target folds and two disjoint anchor banks, then added
    agreement across both overlapping long conversation contexts.
  - A path reassignment now also requires a unanimous-different anchor relation for
    the claimed and proposed global paths.
  - Reason: attempt 21 proved that target-level two-pass agreement can share a
    context-destruction bias; all existing evidence has an oracle below the gate.
- 2026-07-24, architecture v8 development revision:
  - Replaced the two overlapping 2,700-second anchored carriers with the exact
    uninterrupted 3,600-second recording in every cross-fitted pass.
  - Raised only the materialized anchored-context capacity from 3,600 to 5,400
    seconds, matching the published 90-minute model contract and the pinned
    snapshot's 131,072-token context. Canonical source windows remain 3,600 seconds.
  - Retained two target folds, two disjoint anchor banks, categorical
    same/different relation outlier detection, and reference isolation.
  - Reason: attempt 22 was structurally valid but scored `0.9417958793352004`;
    splitting the conversation discarded MOSS's native full-hour speaker memory and
    produced only `+5.46` net correct seconds from 71 accepted reassignments.
