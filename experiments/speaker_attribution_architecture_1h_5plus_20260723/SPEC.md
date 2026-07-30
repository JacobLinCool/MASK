# Experiment Spec

## Experiment ID

`speaker_attribution_architecture_1h_5plus_20260723`

## Research Question / Claim

Can MILK Transcribe's recording-level multi-view speaker-attribution architecture achieve
`mask_speaker_attribution_accuracy_v1 >= 0.95`, without rounding, on one previously unseen
continuous 3,600-second recording containing at least five reference speakers?

## Experimental Unit

One deterministic production inference over one exactly 3,600-second composite made from
complete, consecutive real AISHELL-4 sessions with the same official speaker set.

## System / Condition

Architecture version `moss_eres2netv2_recording_attribution_v6` (frozen before any
holdout audio download or model inference):

- actual MOSS-Transcribe-Diarize segments provide text timestamps and chunk-local labels;
- MOSS chunk counts infer recording speaker rank by lower median, and the inferred rank is
  passed to Fluid as an exact count; no reference speaker count is used;
- Fluid/WeSpeaker first registers anonymous MOSS tracklets and the auxiliary timeline into
  one recording identity space; neither is accepted as the final identity decision;
- official ERes2NetV2 v1.0.1, trained on 200k labeled speakers, provides independent
  192-dimensional acoustic observations over 1.5-second windows with 0.75-second steps;
- every MOSS segment is represented by the unit-normalized mean of all of its overlapping
  ERes2NetV2 windows; sub-0.75-second segments use the official circular-padding behavior;
- for each aligned identity, its duration-weighted prototype uses the longest half of its
  observed segments, selected by count with stable segment-order tie breaking;
- each segment's final identity is the stable discrete majority of ERes2NetV2 nearest
  prototype, aligned MOSS-local identity, and aligned Fluid-timeline identity;
- Fluid Community-1/VBx output is auxiliary evidence and is not a final identity space;
- no clustering-threshold grid, oracle speaker count, RTTM input, manual correction, or
  accuracy-dependent retry is allowed.

The prior experiment `diarization_1h_5plus_20260723` and all of its recordings are
development evidence only and cannot validate this claim.

## Benchmark / Dataset / Task Version

- AISHELL-4 `train_L`, Hugging Face snapshot
  `711b0da412cc91f52ad7be1d07fe4e639ae0a659`.
- Holdout selection is frozen before model inference: exclude every calendar-day/room
  meeting group used by `diarization_1h_5plus_20260723`, then choose the lexicographically
  first later group and its first consecutive sessions with an identical official set of
  at least five speakers whose cumulative annotated endpoint is at least 3,600 seconds.
- Select channel 0, resample to 16 kHz mono PCM WAV, concatenate in selection order, and
  trim exactly to `[0, 3600)`.
- Offset the matching official RTTM by the same deterministic session endpoints and trim
  exactly to `[0, 3600)`.
- The frozen selection manifest and source hashes are append-only raw evidence.

## Primary Metric

`mask_speaker_attribution_accuracy_v1`, unchanged from the closed negative experiment:

1. Score a 10 ms frame grid over `[0, 3600)`.
2. Exclude reference overlap, reference non-speech, and a 250 ms total-width collar around
   reference speaker boundaries.
3. Fill known-speech gaps with the temporally nearest attributed speaker, with stable ID
   tie-breaking.
4. Find the global one-to-one hypothesis/reference mapping maximizing correctly attributed
   scored duration.
5. Divide correctly attributed duration by all scored reference duration.

Success is the unrounded value `>= 0.95`.

## Secondary Metrics / Diagnostics

- DER and missed/false-alarm/confusion components under the same frame/collar rules.
- reference, MOSS-per-chunk, Fluid-evidence, and final speaker counts.
- per-reference-speaker attribution accuracy and duration.
- number of MOSS segments, local tracklets, and acoustic observations.
- transcription and attribution wall time and real-time factor.
- deterministic transform/report hash equality on repeat generation.

## Planned Panels

- `primary_1h_5plus_actual_moss_v1`: the single frozen holdout attempt.
- `development_seen_failures_v1`: previously inspected recordings, diagnostics only.

## Failure, Timeout, and Exclusion Rules

- Invalid unit: audio shorter than 3,600 seconds, fewer than five scored reference
  speakers, differing source speaker sets, or any source previously used for development.
- Failed run: decode, MOSS, attribution, serialization, transformation, or scoring error.
- Missing MOSS speaker labels remain raw evidence; inference must handle them without RTTM.
- No model-output segment, label, identity, or timestamp may be manually corrected.
- The frozen holdout runs once. A failure closes this architecture version; changing the
  architecture requires a new version and a newly frozen holdout.
- There is no accuracy-dependent retry and no fixed timeout.

## Trial Plan / Budget

1. Unit/synthetic tests and smoke inference.
2. Any number of explicitly diagnostic runs on already-seen development artifacts.
3. Freeze one unused holdout before its audio is passed to MOSS or speaker attribution.
4. Run exactly one complete holdout attempt after code/config hashes are frozen.

The production path is deterministic and has no user-controlled seed.

## Execution / Raw Evidence / Canonical Tables

The Swift benchmark executable records commands, code/config/spec hashes, environment,
model versions, audio/RTTM hashes, actual MOSS segments and stats, unmodified attribution
assignments/centroids metadata/diagnostics, progress, timing, status, and errors. Raw JSON
is append-only. Deterministic transforms produce one row per attempt, one aggregate metric
row per metric, and one row per reference speaker, plus manifests and explicit exclusions.

## Planned Report

Generated `REPORT.md`, machine-readable manifest, and `claim_evidence.md` tracing the
acceptance statement through analysis, canonical tables, transformation, raw evidence,
runner/config, and this spec.

## Known Limitations

One hour-long Mandarin far-field meeting is the requested acceptance case, not a population
confidence interval across languages, microphones, and domains. The primary metric
conditions on usable MOSS timing; DER remains visible so VAD/timing errors are not hidden.

## Revision Log

- `v1`, 2026-07-23: Written before selecting the new holdout and before running the new
  architecture. The metric, 95% threshold, no-oracle rule, one-attempt rule, and exclusion
  of every previously inspected recording are frozen.
- `v2`, 2026-07-23: Before any MOSS or speaker-model inference, official file metadata
  showed that the lexicographically next unused files belonged to the same 2020-07-06
  room/participant group as the previous failed holdout. Strengthened independence from
  source-file exclusion to calendar-day/room-group exclusion. Only filenames, speaker
  count, and annotated endpoints had been inspected; no audio or model result had been
  accessed. Metrics, threshold, architecture, and one-attempt rule are unchanged.
- `v3`, 2026-07-23: Development-only MOSS output on the previously used 2020-07-06
  recording exposed 7 and 11 local labels across two chunks while Fluid exposed 4 clusters.
  Before inspecting any new-holdout audio or running any new-holdout model inference,
  architecture v2 replaced equal identity voting with robust prototype construction and
  segment attribution in the full-resolution WeSpeaker space. MOSS and Fluid remain rank,
  initialization, alignment, and missing-evidence inputs; neither can outvote an available
  segment embedding. No score threshold or acceptance rule changed.
- `v4`, 2026-07-23: Development v2 showed that unconstrained segment-nearest-centroid
  attribution loses tracklet continuity for acoustically similar speakers. Architecture v3
  retains robust prototype purification but treats aligned tracklets as the segment prior;
  an available segment embedding repairs that prior only when the independent Fluid
  timeline maps to the same alternative identity. This is a discrete agreement rule with
  no tunable similarity or accuracy threshold. The frozen new holdout remains untouched.
- `v5`, 2026-07-23: Development v3 confirmed that robust centroid purification degraded
  acoustically similar identities. Restored the strongest development solver while adding
  a reference-free, append-only inference trace containing segment embeddings and each
  evidence path's identity mapping. This trace is diagnostic input for a structural latent
  attribution model; it is not an accepted final architecture and does not alter metrics.
- `v6`, 2026-07-23: Development-only exact-rank Fluid, alternate MOSS context lengths,
  synchronized-microphone voting, spatial IPD/GCC, temporal HMM, independent spherical
  clustering, and leave-one-tracklet-out models all remained below 95%. Error analysis
  showed systematic 002-M/007-M collapse in the existing WeSpeaker representation. The
  final architecture replaces its segment-level representation with official ERes2NetV2
  v1.0.1 while retaining reference-free MOSS/Fluid identity registration. Official
  1.5-second/0.75-second windowing, circular padding, duration-weighted longest-half
  prototypes, and discrete three-view majority are frozen. Canonical development accuracy
  is 0.9516427654686708. The untouched 2020-07-07 holdout audio has not been downloaded or
  passed to any model. The primary metric, 0.95 threshold, and one-attempt holdout rule are
  unchanged.
