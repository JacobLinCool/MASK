# Experiment Spec

## Experiment ID

`diarization_1h_5plus_20260723`

## Research Question / Claim

Can MILK Transcribe's production speaker-analysis path attribute at least 95% of single-speaker
speech to the correct person in one continuous 60-minute recording containing at least
five reference speakers?

The claim passes only when `mask_speaker_attribution_accuracy_v1 >= 0.95`. Standard
diarization error rate (DER) is reported separately and cannot substitute for the primary
metric.

## Background and Motivation

MOSS already supplies the product's text and timestamps. The changed identity layer uses
FluidAudio's offline Community-1 segmentation, WeSpeaker embeddings, and PLDA/VBx
clustering, followed by MILK Transcribe timeline fusion. The primary metric therefore isolates
speaker attribution on known speech regions, while secondary DER exposes missed speech,
false alarm, and speaker-confusion behavior of the standalone diarizer.

## Experimental Unit

One production inference run over one uninterrupted, exactly 3,600-second audio file.
The validation artifact is a deterministic concatenation of complete real meeting sessions
whose official speaker IDs are identical, so the same six people remain the identity set
across the full hour.
The run is invalid unless the scored first hour contains at least five distinct reference
speakers.

## System Under Test

- `FluidSpeakerEngine` from the checked-out MILK Transcribe source tree.
- Baseline production configuration: clustering threshold `0.7`, segmentation step
  ratio `0.1`, minimum segment duration `0`, exclusive segments enabled.
- After the baseline failure, only the clustering threshold may vary on the development
  artifact. The frozen grid is `0.75`, `0.80`, and `0.85`; all other settings remain
  unchanged. Select the threshold with highest unrounded development attribution
  accuracy, breaking an exact tie toward the lower threshold.
- The selected threshold is promoted to production only if a separate confirmatory
  holdout passes the unchanged `>= 0.95` criterion.
- `DiarizationFusion` semantics for filling a known-speech interval with the overlapping
  speaker, local consensus when available, or the nearest diarized speaker when the
  timeline has a gap.
- FluidAudio dependency resolved by `Package.resolved`; the runner records the exact
  version and current Git state.

No oracle speaker count is supplied to the system.

## Benchmark / Dataset / Task Version

- AISHELL-4 official test split, OpenSLR SLR111.
- Source mirror snapshot: Hugging Face `AISHELL/AISHELL-4`, commit `c059452`.
- AISHELL-4 contains real far-field Mandarin meetings with 4–8 participants, overlap,
  quick turns, and room noise.
- Deterministic selection rule: sort official test RTTM filenames lexicographically and
  choose the first consecutive sequence that (a) has an identical official speaker-ID
  set of at least five people and (b) reaches at least 3,600 seconds when every source is
  clipped at its final annotated RTTM endpoint.
- Audio preparation: for each selected source, choose array channel 0, resample to 16 kHz
  mono PCM WAV, and clip at that source's final annotated endpoint. Concatenate sources in
  selection order and trim the composite exactly to `[0, 3600)` with ffmpeg.
- RTTM preparation: retain official speaker IDs, offset each source by the cumulative
  clipped duration of preceding sources, and trim exactly to `[0, 3600)`.

The original deterministic artifact (`L_R003S01C02` + `L_R003S02C02`, six speakers) is
the development artifact after its baseline result failed. Before any calibration-grid
result was run, the confirmatory holdout was frozen as the lexicographically first
consecutive source sequence after the development speaker set that has a different
speaker-ID set, at least five speakers, and at least 3,600 cumulative annotated seconds:
`L_R004S01C01` + `L_R004S02C01` (seven different speakers). It uses the identical audio
and RTTM preparation procedure.

This selection rule is frozen before RTTM inspection or model execution.

## Primary Metric

`mask_speaker_attribution_accuracy_v1`:

1. Score a 10 ms frame grid over `[0, 3600)`.
2. Exclude reference-overlap frames and non-speech frames.
3. Exclude a 250 ms total-width collar (±125 ms) around every reference speaker
   boundary, matching FluidAudio's benchmark convention.
4. For each remaining frame, use the production timeline's active speaker. If the
   diarizer has a gap, use the temporally nearest diarized speaker, matching MILK Transcribe's
   known-speech fusion behavior. Deterministic speaker-ID ordering breaks ties.
5. Compute a global one-to-one hypothesis-to-reference mapping that maximizes correctly
   attributed scored duration.
6. Accuracy is correctly mapped scored frames divided by all scored reference frames.

Success threshold: `>= 0.95` with no rounding before comparison.

## Secondary Metrics

- NIST-style frame DER with the same 10 ms grid, 250 ms total-width collar, and
  reference-overlap exclusion.
- DER components: missed speech, false alarm, and speaker confusion.
- Detected and reference speaker counts.
- Per-reference-speaker attribution accuracy and scored duration.
- Wall-clock inference time and real-time factor.
- Exact repeat consistency of the deterministic transformation and analysis stages.

## Planned Panels / Slices

- `primary_1h_5plus_v1`: all scored single-speaker, non-collar frames.
- Per-reference-speaker rows for diagnostics only; they do not replace the aggregate
  primary result.

## Failure, Timeout, and Exclusion Rules

- Invalid dataset unit: composite audio shorter than 3,600 seconds, source speaker-ID sets
  differ, or fewer than five speakers occur in the scored first hour.
- Failed run: model download, audio decode, inference, or result serialization error.
- Failed run remains raw evidence and does not count as a passing result.
- No model-output segment or speaker may be manually corrected.
- No meeting may be substituted after inspecting model accuracy. A source-file failure
  requires a documented spec revision before selecting another unit.
- The run has no fixed timeout; resource failure is recorded rather than silently retried.

## Trial Plan / Seeds / Budget

- One baseline full-hour inference run at threshold `0.7`; this run failed the acceptance
  criterion and is retained as immutable raw evidence.
- Three development calibration runs at thresholds `0.75`, `0.80`, and `0.85`; these may
  select a configuration but cannot validate the claim.
- One confirmatory full-hour inference run on the frozen holdout using the selected
  threshold. The production pipeline is deterministic and has no user-controlled seed.
- One smoke run over the first 60 seconds succeeded before the baseline run.
- Transformation and report generation are rerun twice and hashes compared.

## Execution Code / Run Command

Runner: `mask-diarization-benchmark` Swift executable target.

Commands are recorded verbatim in `RUNS.md` and each run manifest. The intended flow is:

```sh
swift run -c release mask-diarization-benchmark select ...
swift run -c release mask-diarization-benchmark run ... --engine-config configs/threshold_070_baseline.json --limit-seconds 60
swift run -c release mask-diarization-benchmark run ... --engine-config configs/threshold_080.json --limit-seconds 3600
swift run -c release mask-diarization-benchmark transform ...
swift run -c release mask-diarization-benchmark report ...
```

## Raw Evidence to Collect

- Frozen config and spec hash.
- Source RTTM, source URLs, AISHELL/Hugging Face revision, and SHA-256 checksums.
- Prepared-audio checksum and ffmpeg preparation command.
- Environment, OS, architecture, dependency, Git revision, and dirty-state manifest.
- Unmodified production diarizer timeline and speaker centroids metadata.
- Progress log, wall time, status, and failure details.

Large source and composite audio stay in ignored `runs/raw/artifacts/audio/`; their
checksums and provenance are versioned.

## Canonical Tables to Produce

- `runs/tables/run.json`: one row per attempt.
- `runs/tables/metrics.json`: one row per aggregate metric.
- `runs/tables/speakers.json`: one row per reference speaker.
- `runs/tables/MANIFEST.json`: inputs, hashes, row counts, schema and command.

Canonical files are generated only by the transform command.

## Planned Analysis Outputs

- `runs/reports/REPORT.md` with pass/fail, metric definitions, aggregate results, speaker
  count, runtime, error decomposition, limitations, and reproducible commands.
- `runs/reports/claim_evidence.md` tracing the 95% claim to config, raw record, canonical
  metrics, and analysis command.
- Machine-readable report manifest with input/output hashes.

## Known Limitations

- The artifact contains one deterministic seam between two sessions with the same six
  official speakers. It validates a difficult Mandarin far-field meeting condition, not
  every language, microphone, or media domain.
- The primary metric assumes speech timing is already known, matching MILK Transcribe's architecture
  and the stated requirement that transcription timestamps are good. Standard DER is
  reported to prevent this assumption from hiding standalone VAD errors.
- A single one-hour run establishes the requested acceptance case but not a population
  confidence interval. Broader claims require more meetings and domains.

## Spec Revision Log

- `v1`, 2026-07-23: Initial spec written before dataset metadata inspection and before
  inference. No results had been inspected.
- `v2`, 2026-07-23: The frozen single-file selector found that every official AISHELL-4
  test recording is shorter than one hour (about 2,182–2,383 annotated seconds). Before
  any model inference, replaced the impossible single-file rule with deterministic
  concatenation of consecutive sessions sharing the identical official speaker set.
  Primary/secondary metrics and the 95% threshold did not change; v1 produced no result.
- `v3`, 2026-07-23: Baseline production threshold `0.7` failed at `0.7155131052` because
  the system merged six reference speakers into five clusters. The result was not hidden
  or reclassified as passing. Before running any calibration candidate, froze a three
  value threshold grid and an independent seven-speaker holdout made from
  `L_R004S01C01` + `L_R004S02C01`. The primary metric, collar, overlap rule, duration,
  and `>= 0.95` acceptance threshold remain unchanged.
- `v4`, 2026-07-23: The first confirmatory holdout at selected threshold `0.75` failed
  narrowly at `0.9449450345`; it is now diagnostic data and cannot validate the claim.
  Before running any threshold diagnostic on that artifact, froze a final holdout from
  the separate official AISHELL-4 `train_L` snapshot
  `711b0da412cc91f52ad7be1d07fe4e639ae0a659`: the lexicographically first two
  consecutive sessions (`20200706_L_R001S01C01` + `20200706_L_R001S02C01`) have seven
  speakers and 4,081.0343 cumulative annotated seconds. These recordings were not used
  in either earlier run. The only remaining diagnostic candidates are the already
  registered thresholds `0.80` and `0.85`; the better unrounded attribution result,
  with the lower-threshold tie-break, is frozen before final-holdout inference. All
  acceptance rules remain unchanged.
- `v5`, 2026-07-23: The frozen final holdout ran once at threshold `0.80` and failed at
  `0.8395450084` despite detecting seven clusters for seven reference speakers. One
  reference speaker was effectively absorbed into other clusters while another true
  identity was split, so speaker-count equality did not imply identity correctness.
  The experiment is closed as a negative result: the current production architecture
  is not verified at 95% for one-hour recordings with five or more speakers.
