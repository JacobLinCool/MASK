# MOSS full-context speaker-path architecture

## Status: target architecture, not the shipping path

**This document describes where speaker attribution is going, not what MILK Transcribe currently
ships.** Read this section before treating anything below as a description of runtime
behaviour.

As of this revision:

- **What ships**: `HybridSpeakerAttributionEngine` (`Sources/MilkTranscribeEngine/`). It is the only
  attribution engine instantiated in the product — `Apps/MilkTranscribe/MilkTranscribeApp/AppModel.swift`,
  `Sources/MilkTranscribeCLI/MilkTranscribeCLI.swift`, and `Sources/MilkTranscribeDiarizationBenchmarkKit/` all
  construct it directly. The README describes this path, and the README is accurate.
- **What is described below**: the MOSS full-context speaker-path design.
  `MossFullContextSpeakerPathDiarizer` and the surrounding types in
  `Sources/MilkTranscribeEngine/MossSpeakerPathInference.swift` exist and compile, but the symbol is
  **never instantiated anywhere in the repository**. That code is experimental and unwired.
- The "previous production path is not the target architecture" paragraph in *Decision*
  refers to the Hybrid path. That paragraph states a design intent about the future; it is
  not a statement that the Hybrid path has been retired. It has not.

Two consequences for anyone editing this area:

1. Changing behaviour that users observe means changing
   `HybridSpeakerAttributionEngine`. Editing the Moss speaker-path code changes nothing
   that ships.
2. Whether to wire the Moss path in, keep both behind a switch, or delete it is an
   **open product decision that has not been made**. Do not resolve it as a side effect of
   another change.

Accuracy claims below are targets and acceptance criteria, not measured results for
shipped code.

## Decision

Long-form diarization is one canonical MOSS-based inference path. MILK Transcribe does not train a
new diarization model and does not repair MOSS with a competing clustering backend.
Instead, it preserves MOSS's strongest property—speaker consistency inside a long
context—and supplies the missing recording-length identity memory explicitly.

The previous production path is not the target architecture. It split recordings longer
than 45 minutes into non-overlapping chunks, reduced every chunk-local speaker to one
embedding centroid, iteratively aligned those centroids, and voted with an independent
Fluid timeline. That destroys the evidence required to distinguish:

- a local-label permutation at a chunk boundary;
- a speaker who becomes dormant and later returns;
- a contaminated local tracklet from a genuinely new identity; and
- a boundary error from a recording-global identity error.

The replacement keeps temporal order, duplicate observations of the same source audio,
and multiple MOSS-labelled exemplars for every identity. Speaker identity is a path
through time, not a cluster around one averaged vector.

## Evidence status

Repository research records a roughly 94.7% MOSS full-context result. That makes this
architecture a justified candidate, not a completed accuracy claim. The new path may be
called successful only after its frozen implementation exceeds `0.975` on every untouched
one-hour Mandarin and English acceptance recording with at least five reference speakers.

## Canonical inference path

```text
one source waveform
  -> deterministic overlapping long-context windows
  -> one MOSS transcript and local speaker roster per window
  -> overlap witnesses from the same source-time intervals
  -> leave-one-out purity audit for every same-label occurrence
  -> split contaminated labels into ordered pure tracklet fragments
  -> forward and backward speaker paths
  -> bounded MOSS identity montages for dormant/re-entering paths
  -> exact global path assignment with audited cannot-link constraints
  -> core-window transcript projection
  -> path-anchor outlier re-audit and MOSS repair
  -> recording-global speaker IDs and auditable evidence
```

There is no alternate Fluid, AHC, cosine-threshold, or raw-label fallback branch.
Voiceprint embeddings remain useful after diarization for matching a final recording
identity to a saved person. They do not decide recording-internal speaker paths.

## 1. Overlapping long-context windows

An inference window has two time ranges:

- `context`: all audio presented to MOSS;
- `ownership`: the non-overlapping core whose text and timestamps may enter the final
  transcript.

Ownership ranges partition the recording exactly once. Context ranges overlap, so every
interior source interval is observed by more than one MOSS invocation and appears at
different relative positions inside the model context. Window duration, hop, and edge
placement are frozen model/runtime capacity settings. They are not searched per
recording or changed after seeing reference labels.

Every parsed segment keeps an occurrence ID and its source window. A local label such as
`S03` is meaningful only inside that window.

## 2. Same-label purity audit

A MOSS local label is a hypothesis, not a promise that every occurrence under that label
has the same speaker. MILK Transcribe audits every occurrence before the label may become path
evidence. A whole `(window, local label)` group is never accepted as one indivisible
tracklet.

The audit is leave-one-out:

1. the occurrence under test may not serve as its own anchor;
2. same-source observations from other overlapping windows are the first witnesses;
3. an audit montage places the tested occurrence beside multiple independently selected
   same-label anchors and contrast anchors from other local labels;
4. MOSS's categorical montage labels decide whether the tested occurrence joins the
   anchor component, another speaker component, or a new component; and
5. the decision and all source/montage provenance are retained.

There is no cosine distance or outlier threshold. The test is structural: does MOSS,
when given independent anchors in one full context, place the occurrence in the same
categorical speaker component?

The output is one of:

- `inlier`: the occurrence is independently consistent with its claimed component;
- `outlierReassigned`: it consistently joins another local/global component;
- `outlierNewFragment`: it forms a distinct component; or
- explicit failure when the frozen evidence contract cannot audit it.

An outlier is excluded from the original component's anchors and witnesses. It is moved
into a separate tracklet fragment before path solving; it is never dropped from the
transcript. Consequently, one MOSS local label may yield several
`(window, local label, fragment index)` tracklets.

Anchor selection is cross-fitted. Every occurrence used as an anchor in one fold is
tested using different occurrences in another fold. This prevents one contaminated
segment from validating itself or contaminating all later path decisions.

## 3. Same-audio overlap witnesses

For each pair of overlapping windows, MILK Transcribe constructs the duration matrix between their
local labels over the exact shared source-time interval. An injective assignment maps
the two local rosters without treating the labels themselves as identities.

This is stronger than acoustic clustering: both predictions describe the same samples.
The full matrix is retained, including contradictory duration, rather than collapsed
into a match/no-match threshold. A local-label difference alone is not a hard
`cannot-share-path` constraint: the purity audit may discover that one label was split
or contaminated. Hard cannot-links require source-time incompatibility or independent
categorical audit evidence.

The resulting tracklets form a layered temporal graph:

- a node is `(window index, local speaker label, purity fragment index)`;
- a same-audio witness connects nodes observed over shared source time;
- a path may contain several sequential purity fragments from one window when an
  independently audited label split is repaired;
- nodes may enter, become dormant, re-enter, or terminate; and
- every node must belong to exactly one recording-global path.

No greedy merge is final. The solver considers the whole ordered graph so later evidence
can correct an earlier ambiguous permutation.

## 4. MOSS identity montage

Overlap cannot identify a speaker who is absent throughout the shared interval. MILK Transcribe
resolves this without training another model and without a similarity cutoff.

For every unresolved path fragment, the montage builder selects multiple source-audio
exemplars that are:

1. supported by the largest number of overlapping MOSS windows;
2. away from an inference-window edge;
3. non-overlapping with competing local labels; and
4. long enough to preserve speaker characteristics.

Selection is deterministic and rank-based. It does not test a learned or hand-tuned
accept/reject threshold. The selected excerpts are separated by fixed silence and
interleaved in a bounded audio montage. Provenance maps every montage interval back to
its tracklet.

MOSS then sees representatives from old paths and new fragments in one full context. Its
categorical local labels supply set-wise identity witnesses:

- a fragment receiving the same montage label as a roster anchor is a re-entry;
- a montage label not used by any roster anchor creates a new path; and
- fragments with a proven cannot-link remain forbidden from sharing a global path even
  if one montage is inconsistent.

This is not embedding clustering. MOSS performs the cross-fragment speaker comparison in
the same long-context regime that already produced the strong baseline.

### Recordings longer than one montage

The path state stores several source-audio exemplars per identity rather than an averaged
centroid. A bounded bridge montage contains the current roster anchors plus the next
unresolved fragments. Dormant paths remain in the roster, so a long silence does not
erase identity.

The recording is traversed in both chronological directions. Forward and backward
montage witnesses enter one global constraint problem; neither traversal is accepted as
a standalone answer. This prevents one early identity error from becoming irreversible
state. If the number of identities or required anchor audio cannot fit the model's
validated context contract, inference fails explicitly instead of silently changing
algorithms.

## 5. Global speaker-path solve

The solver receives evidence, not pre-decided cluster IDs. Its hard constraints are:

1. every local tracklet belongs to exactly one global path;
2. every proven source-time or categorical cannot-link separates two paths, while a raw
   local-label difference by itself remains revisable;
3. each segment occurrence has exactly one completed purity audit and inherits the path
   of its post-audit tracklet fragment;
4. all source windows and witnesses are consumed exactly once; and
5. every output path has source-audio evidence.

The objective is lexicographic:

1. satisfy all hard constraints;
2. maximize agreement on duplicated source audio;
3. maximize independent identity-montage agreement for disconnected path fragments;
4. maximize forward/backward path consistency; and
5. use deterministic stable ordering only to break exact ties.

There is no cosine gate, clustering cut, oracle speaker count, reference-conditioned
weight, or per-recording parameter search. The inferred speaker count is the number of
feasible global paths induced by MOSS's overlap and montage label spaces.

## 6. Path-conditioned outlier re-audit and refinement

After global paths are known, MILK Transcribe projects every window occurrence into that identity
space and audits it again with stronger recording-global anchors. The second audit is
also leave-one-out: the tested occurrence cannot contribute to the path anchors used to
judge it.

- Text and timestamps come from the owning core window, so duplicated context never
  duplicates the transcript.
- Speaker identity uses all windows that cover the source interval.
- Consistent observations are accepted directly.
- An occurrence that disagrees with its assigned path anchors is removed from that
  path's anchor bank before any repair decision.
- Structural disagreement—two valid covering windows map the same source interval to
  different paths—triggers one targeted repair montage.

A repair montage contains the disputed source interval and multiple clean anchors from
each candidate path. MOSS labels all of them in one context; the disputed interval
inherits the path whose anchors share its montage label. Triggering is categorical
disagreement, not a confidence threshold.

For a transition observed at slightly different timestamps in several windows, the
final boundary is the deterministic median after all labels are mapped to global paths.
Repair may change an interval assignment or a boundary, but it cannot create a second
identity system.

Every final occurrence therefore has two auditable claims: the pre-path local-label
purity result and the post-path global-identity purity result. A segment that cannot pass
the required audit is an explicit inference failure, not a low-confidence silent
assignment.

## Public abstractions

- `MossContextWindow`: context and ownership ranges for one inference pass.
- `MossWindowTranscript`: raw, absolute-time MOSS occurrences for one window.
- `MossOccurrencePurityAudit`: leave-one-out MOSS evidence and the resulting disposition
  for one occurrence.
- `MossSpeakerTracklet`: one purity-consistent fragment of a window-local label.
- `MossSpeakerPathWitness`: same-audio, identity-montage, or repair-montage evidence
  between two tracklets.
- `MossSpeakerPathProblem`: the complete ordered graph and hard cannot-link constraints.
- `MossSpeakerPathResolution`: global paths plus exhaustive tracklet and occurrence
  assignments.
- `MossLongFormDiarizationEngine`: the sole component allowed to emit recording-global
  speaker IDs from MOSS.

Window planning, MOSS inference, witness construction, path solving, and refinement are
separate test seams. They are stages of one pipeline, not swappable production methods.

## Failure semantics

Inference fails explicitly for:

- invalid or non-covering window plans;
- missing MOSS labels or malformed timestamps;
- an occurrence outside its source context;
- missing overlap coverage required by the frozen plan;
- a same-label occurrence without an independent leave-one-out purity audit;
- a montage that cannot represent every unresolved fragment;
- contradictory hard constraints with no feasible path assignment;
- incomplete occurrence-to-path projection; or
- a requested recording/speaker regime outside the validated MOSS context contract.

It never returns raw chunk labels, a centroid clustering result, or a partially repaired
timeline.

## Verification ladder

Implementation is verified in one progressive path:

1. property tests for exact ownership partition and required context overlap;
2. synthetic same-label contamination, permutation, dormant-speaker, re-entry, and
   contradictory-witness tests;
3. fixture tests for cross-fitted purity audit, montage provenance, and exhaustive path
   projection;
4. development recordings using raw MOSS window outputs, with append-only evidence;
5. ablations that remove one stage from the same path to locate remaining error; and
6. one untouched acceptance run per frozen one-hour recording.

The final report must include per-recording scored time, correctly attributed time,
unrounded accuracy, inferred speaker count, path/witness diagnostics, model hash, window
plan, montage provenance, and repair decisions. A rounded display value or pooled average
cannot establish the `> 0.975` claim.
