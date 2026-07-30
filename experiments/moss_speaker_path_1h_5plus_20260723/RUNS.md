# Run ledger

This file records commands and immutable result paths. `runs/raw/` is create-once.

## Reused predecessor evidence

No files below are copied or modified. They are input evidence for the rejected
alignment-only diagnostic documented in `SPEC.md`.

- `../speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_1200s_attempt1.json`
- `../speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_2700s_attempt1.json`
- `../speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json`
- `../speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_attribution_v6_full_context_channel0_attempt1.json`
- `../speaker_attribution_architecture_1h_5plus_20260723/runs/tables/development_20200706_v6_full_context_channel0_attempt1/metrics.json`

## Reportable runs

### Mandarin development local-purity probe

Purpose: isolate the architecture's required occurrence-level MOSS outlier mechanism
against the immutable 3,600-second full-context transcript. This probe is explicitly
not eligible for the final gate because overlapping source-window paths and the global
second audit are not yet active.

Attempt 1 status: process-level runtime failure before the append-only writer could
create a raw record. Directly launching `.build/debug/mask-diarization-benchmark`
terminated in MLX with `Failed to load the default metallib`. No model generation or
reference access occurred. The exact failed command is retained below.

```bash
.build/debug/mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v1.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt1.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 1 \
  --workspace .
```

The separate scorer command is recorded only after reference-free inference has
finished successfully.

Attempt 2 changes only the SwiftPM launch environment; architecture, audio, source
transcript, and inference configuration are identical:

```bash
swift run mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v1.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt2.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 2 \
  --workspace .
```

Attempt 2 status: process-level runtime failure before raw-record creation. `swift run`
used the debug executable directory, which contains no `mlx.metallib`, and terminated
with the same MLX error.

Runtime diagnosis found the generated 3.8 MB library at
`.build/arm64-apple-macosx/release/mlx.metallib`; mlx-swift first searches beside the
executable. Attempt 3 therefore uses the supported release layout. No inference field
changes:

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v1.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt3.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 3 \
  --workspace .
```

Attempt 3 status: failed after the first real montage inference. The append-only raw
record is
`runs/raw/records/zh_development_20200706_local_purity_probe_attempt3.json`.
MOSS did not emit a unique label for item 121, the 0.8-second occurrence
`source-full-context-000193` (`S01`, text `嗯`, source time 943.04–943.84). The strict
interpreter stopped; it did not use the original label or nearest output.

Attempt 4 uses architecture config v2. Its only semantic change is the target capsule
documented in `SPEC.md`: every held-out occurrence is presented as three exact copies
inside its one item so short utterances remain categorically observable.

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v2.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt4.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 4 \
  --workspace .
```

Attempt 4 status: failed after the first real montage inference. The append-only raw
record is
`runs/raw/records/zh_development_20200706_local_purity_probe_attempt4.json`.
Three exact target copies did not produce a unique categorical label for item 42,
the 0.5-second occurrence `source-full-context-000048` (`S02`, text `对`, source time
298.74–299.24). This falsifies repetition alone as a general observability mechanism.

Attempt 5 changes only raw-evidence instrumentation. The architecture remains v2.
Every montage now preserves the full speaker-label duration distribution for every
item, including unobservable and tied items, plus all completed montages before a
strict failure:

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v2.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt5.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 5 \
  --workspace .
```

Attempt 5 status: strict failure, with the previously missing evidence successfully
preserved in
`runs/raw/records/zh_development_20200706_local_purity_probe_attempt5.json`.
Item 42 has an empty `labelSecondsByItemId` entry. Its three target intervals are
704.9401875–705.4401875, 705.9401875–706.4401875, and
706.9401875–707.4401875. The nearest preceding MOSS segment ends at 704.61 and the
next begins at 707.98, so all three copies fell into explicit output gaps. This is
not a categorical tie and cannot be repaired by plurality or a tuned decision
threshold.

Attempt 6 uses architecture config v3. It removes the falsified repetition mechanism
and materializes each occurrence inside its transcript-adjacent natural conversation
carrier. The audited decision range remains exactly the held-out occurrence:

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v3.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt6.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 6 \
  --workspace .
```

Attempt 6 status: failed after three complete montage batches, with all four montage
transcripts preserved in
`runs/raw/records/zh_development_20200706_local_purity_probe_attempt6.json`.
The natural carrier eliminated the earlier unobserved short-target failure. The next
strict stop was item 29 in batch 3, source occurrence
`source-full-context-000109` (605.84–608.34): the target received S01 for 1.23 seconds,
S03 for 1.23 seconds, and S02 for 0.01 seconds. The raw source timeline contains an
overlapping S01 interjection inside this S02 occurrence, so treating the observation
as a single-label tie would preserve the exact contamination that the audit is meant
to detect.

Attempt 7 keeps architecture config v3 and changes the categorical interpreter from
one decision per raw occurrence to source-aligned outlier fragments. Every timestamped
label intersection inside a held-out occurrence becomes a path atom; completely
unobserved targets still fail:

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v3.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --resume-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt6.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt7.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 7 \
  --workspace .
```

Attempt 7 status: failed at fold-0 batch 7 after eight total montage transcripts; four
were hash-locked reuse from attempt 6 and four were newly inferred. The raw record is
`runs/raw/records/zh_development_20200706_local_purity_probe_attempt7.json`.
Item 33 is the 0.8-second `source-full-context-000332` (`嗯`, 1433.64–1434.44).
Its 11.5-second natural carrier was decoded immediately before and after the target,
but `labelSecondsByItemId` for the exact target is empty.

Attempt 8 uses architecture config v4. Unobserved targets become isolated unresolved
path atoms rather than failures or raw-label inheritance. Long anchors no longer carry
neighbors, and montage capacity matches MOSS's already-verified 3,600-second context:

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v4.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt8.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 8 \
  --workspace .
```

Attempt 8 status: manually terminated after the implementation audit found that
`maxMontageSourceSeconds` excluded item separators. Actual materialized audio could
therefore exceed 3,600 seconds, and the runner had no per-montage checkpoint. The
process exited with status 143 before creating a raw record; no reference was opened.

Attempt 9 uses architecture config v5. Actual carriers plus separators are hard-bounded
to 1,800 seconds, and every completed montage is written immediately as create-once
evidence before the next invocation:

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v5.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt9.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 9 \
  --workspace .
```

Attempt 9 status: all nine montage invocations completed and were preserved as
create-once checkpoints, but strict interpretation failed. In fold-0 batch 2, the
three S02 anchors and three S07 anchors all mapped to montage label S03. Across the
nine checkpoints, however, S02 and S07 were merged in four montages and separated in
five. The append-only raw record is
`runs/raw/records/zh_development_20200706_local_purity_probe_attempt9.json`.

Attempt 10 changes only derived categorical interpretation. It reloads all nine
checkpoint files through the attempt-9 raw hashes. Same-speaker anchor judgments are
accepted only when unanimous across independent batches; the 4/5 S02–S07 split is an
unstable relation outlier and cannot merge either identity:

```bash
swift run -c release mask-diarization-benchmark probe-moss-local-purity \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v5.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --resume-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt9.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt10.json \
  --run-id zh_development_20200706_local_purity_probe \
  --attempt-id 10 \
  --workspace .
```

Attempt 10 reference-free status: succeeded. It reused all nine hash-verified
checkpoints and produced
`runs/raw/records/zh_development_20200706_local_purity_probe_attempt10.json`.
The separate development-only scorer command is:

```bash
swift run -c release mask-diarization-benchmark score-moss-speaker-path-development \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --inference-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt10.json \
  --reference-rttm experiments/diarization_1h_5plus_20260723/runs/raw/artifacts/ground_truth/aishell4_final_holdout_1h_7spk.rttm \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/tables/zh_development_20200706_local_purity_probe_attempt10_score.json
```

Attempt 10 local-only diagnostic score:
`mask_speaker_attribution_accuracy_v1 = 0.7553449645706232`, with 43 temporary
paths. This is not an eligible architecture result because the bidirectional path
aggregation stage has not run.

Attempt 11 continues the successful reference-free attempt-10 record through forward
and backward MOSS path montages. The two plans contain 91 anchor items each and
materialize 561.739375 and 565.390375 seconds respectively:

```bash
swift run -c release mask-diarization-benchmark continue-moss-speaker-path \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v5.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --local-purity-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt10.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_bidirectional_path_probe_attempt11.json \
  --run-id zh_development_20200706_bidirectional_path_probe \
  --attempt-id 11 \
  --workspace .
```

Attempt 11 status: failed after the forward montage because 14 of 91 fine-grained path
anchors produced no timestamped label. The failed raw is
`runs/raw/records/zh_development_20200706_bidirectional_path_probe_attempt11.json`.
Absence is not a categorical identity judgment, so architecture v4 now omits an
unobserved path from that direction's relation table. Such a path remains separate;
it is neither merged nor cannot-linked and is not sent to targeted repair merely for
being absent.

Attempt 12 reruns the same two frozen path montages with absence-aware interpretation:

```bash
swift run -c release mask-diarization-benchmark continue-moss-speaker-path \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v5.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --local-purity-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt10.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_bidirectional_path_probe_attempt12.json \
  --run-id zh_development_20200706_bidirectional_path_probe \
  --attempt-id 12 \
  --workspace .
```

Attempt 12 status: forward/backward interpretation reached targeted repair planning,
then failed because at least one directional-disagreement pair had no third,
previously-unused anchor on both paths. Reusing a forward/backward anchor would not be
independent evidence. Attempt 13 leaves such a pair unresolved and separate; it creates
repair montages only when both sides have independent anchors:

```bash
swift run -c release mask-diarization-benchmark continue-moss-speaker-path \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v5.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --local-purity-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt10.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_bidirectional_path_probe_attempt13.json \
  --run-id zh_development_20200706_bidirectional_path_probe \
  --attempt-id 13 \
  --workspace .
```

Attempt 13 status: a targeted repair montage was generated with independent source
anchors, but MOSS observed only one of the two paths. A one-sided repair supplies no
same/different evidence. Attempt 14 therefore emits no witness for that repair and
keeps the pair separate:

```bash
swift run -c release mask-diarization-benchmark continue-moss-speaker-path \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v5.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --local-purity-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_local_purity_probe_attempt10.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_bidirectional_path_probe_attempt14.json \
  --run-id zh_development_20200706_bidirectional_path_probe \
  --attempt-id 14 \
  --workspace .
```

Attempt 14 reference-free status: succeeded. Bidirectional and independent repair
evidence reduced 43 temporary paths to 32. The development-only scorer command is:

```bash
swift run -c release mask-diarization-benchmark score-moss-speaker-path-development \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --inference-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_bidirectional_path_probe_attempt14.json \
  --reference-rttm experiments/diarization_1h_5plus_20260723/runs/raw/artifacts/ground_truth/aishell4_final_holdout_1h_7spk.rttm \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/tables/zh_development_20200706_bidirectional_path_probe_attempt14_score.json
```

Attempt 14 development-only diagnostic score:
`mask_speaker_attribution_accuracy_v1 = 0.7724035533633642`, with 32 detected
temporary paths. This is an improvement over attempt 10 but remains a failed
architecture gate. English and holdout inference are not eligible to start.

Attempt 15 introduced architecture v5's delayed-boundary reinterpretation over the
nine immutable local-purity checkpoints. The first runner version unnecessarily
constructed and unloaded an unused MLX transcriber. In the sandbox, `unload()` reached
Metal without an available device and the process terminated with uncaught
`NSRangeException` (exit 134) before it could create a raw record. No reference was
opened. The unused model lifecycle was removed; the corrected runner validates every
checkpoint against the current deterministic montage plan and directly invokes the
categorical interpreter.

Attempt 16 reran that evidence-only reinterpretation:

```bash
.build/debug/mask-diarization-benchmark reinterpret-moss-deferred-boundaries \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v6.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --source-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_3600s_attempt1.json \
  --montage-checkpoint-directory experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/montages/zh_development_20200706_local_purity_probe_attempt9 \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_deferred_boundary_probe_attempt16.json \
  --run-id zh_development_20200706_deferred_boundary_probe \
  --attempt-id 16 \
  --workspace .
```

Attempt 16 reference-free status: succeeded in 0.247 seconds without a new MOSS
invocation. It preserved 753 raw occurrences as 753 path atoms and produced exactly
seven provisional tracklets/paths. The 496 categorical disagreements became deferred
boundary hypotheses, 99 were ambiguous, two were unobserved, and only 156 were local
inliers. All seven paths were correctly marked
`insufficientIndependentContexts`, so no boundary was committed.

The separate development scorer produced
`runs/tables/zh_development_20200706_deferred_boundary_probe_attempt16_score.json`:
`mask_speaker_attribution_accuracy_v1 = 0.9413357108704014`, with seven detected
speakers. This restores the unfragmented baseline but remains below the gate.

Attempt 17 started the missing frozen observer `[900, 3600]` inside the filesystem
sandbox. MLX could not enumerate an Apple Metal device and terminated with uncaught
`NSRangeException` (exit 134) before creating a raw record. No reference was opened.
Attempt 18 reruns exactly the same observer inference outside that sandbox so Metal is
available:

```bash
.build/release/milk-transcribe-diarization-benchmark infer-moss-observer-window \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v6.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --window-index 2 \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_observer_w2_attempt18.json \
  --run-id zh_development_20200706_observer_w2 \
  --attempt-id 18 \
  --workspace .
```

Attempt 18 reference-free status: succeeded. The exact `[900, 3600]` observer
produced 677 timestamped occurrences in 708.896 seconds. The create-once raw SHA-256
is `1cb57a49c501b1ac94a7bd153075069f03a251de3436941becef2d158b4e61fd`.

Attempt 19 aggregates the canonical 3,600-second view, the existing immutable
`[0, 2700]` observer source, and attempt 18. It performs no new model inference:

```bash
.build/release/milk-transcribe-diarization-benchmark aggregate-moss-observer-paths \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v6.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --canonical-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_deferred_boundary_probe_attempt16.json \
  --first-observer-transcript experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/records/development_20200706_moss_2700s_attempt1.json \
  --second-observer-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_observer_w2_attempt18.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_multi_context_path_attempt19.json \
  --run-id zh_development_20200706_multi_context_path \
  --attempt-id 19 \
  --workspace .
```

Attempt 19 reference-free status: succeeded. The three views contain 753, 616, and
677 occurrences and form 22 local tracklets. Exact same-source injective assignment
adds 21 positive witnesses and resolves eight paths: seven survive every
leave-one-context-out reconstruction, one appears in too few independent contexts,
and none is unstable or conflicting. The first strict boundary resolver committed
nothing: 49 ambiguous, 563 context disagreements, 83 insufficient-context, and 58
retained-original dispositions. Raw SHA-256:
`8f4faa6a1e81d8512c6a9c6060be798a24723b5fe1c62bc67eab93cdcf43c9ee`.

Attempt 20 changes only the reference-free temporal question asked of each observer:
it reads the observer path active at the exact midpoint of a proposed source span,
instead of requiring every overlapping observer occurrence to share one path. The
same aggregation command was rerun with output
`runs/raw/records/zh_development_20200706_multi_context_path_attempt20.json` and
attempt ID 20.

Attempt 20 reference-free status: succeeded. Three proposed internal boundaries were
committed, producing 756 turns; 49 hypotheses remained ambiguous, 531 had observer
context disagreement, 98 lacked independent context, and 72 retained the original
occurrence. Raw SHA-256:
`f6c000b0932eaf5541a4c46557f3fc64e48635b5529be807347bedcb7c6c5ffe`.
The separate development score remained
`mask_speaker_attribution_accuracy_v1 = 0.9413357108704014` with seven detected and
seven reference speakers. The three tiny commits fell inside excluded collars,
unscored regions, or otherwise changed no scored frame.

The append-only observer-consensus diagnostic v3 then measured what any selector over
the three existing source views could possibly recover:

- canonical baseline: `0.9413357108704015`
- deterministic observer-consensus policy: `0.9393296639691687`
- per-frame three-view oracle: `0.9598359211817702`
- three-view plus local-hypothesis oracle: `0.9629636287159502`
- local-hypothesis conditional accuracy: `0.9081054006189514`
- proposed consensus changes: 1,352; 146 beneficial, 704 harmful, 502 neutral

This falsifies observer voting as a route to the frozen `> 0.975` gate. Architecture
v6 therefore adds new evidence: two independent, disjoint-anchor MOSS audits of every
canonical occurrence against the stable global path roster. Mixed target judgments
and mixed anchor same-speaker relations are outliers and cannot rewrite a path.

## Attempts 21–22: post-path outlier audits

Attempt 21 executed architecture v6's two-pass, cross-fitted global path audit:

```bash
.build/release/milk-transcribe-diarization-benchmark continue-moss-global-path-audit \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v7.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --multi-context-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_multi_context_path_attempt20.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_global_path_audit_attempt21.json \
  --run-id zh_development_20200706_global_path_audit \
  --attempt-id 21 \
  --workspace .
```

Reference-free status: succeeded after 4,872.124 seconds. Seventeen immutable
checkpoints contain 1,506 target observations and 753 occurrence audits: 361 inliers,
79 global-path reassignments, and 313 deferred ambiguities. The raw SHA-256 is
`0a2f48f3f0b081925e0bc56a6a77dec253fc63cb7fa2bef0f309d1d664dcf947`.

The separate development scorer reported
`mask_speaker_attribution_accuracy_v1 = 0.924402949392254`, below the
`0.9413357108704014` baseline. The score SHA-256 is
`0113f92a3d8de2fc125a324baa3add9e31895f5e4a432add12f0f8e1857c89ed`.
Of 79 reassignments, 24 were beneficial, 20 harmful, and 35 neutral or unscored.
The harmful changes outweighed the beneficial changes by 42.64 seconds. Even a
reference-only oracle over every existing source, local, and v6 candidate reached only
`0.9735870491337688`, so no selector over v6 evidence could pass the frozen gate.

Attempt 22 executed architecture v7. Each MOSS call prepended 21 cross-fitted path
anchors to one exact uninterrupted 2,700-second source context:

```bash
.build/release/milk-transcribe-diarization-benchmark continue-moss-anchored-context-path \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v8.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --multi-context-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_multi_context_path_attempt20.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_anchored_context_path_attempt22.json \
  --run-id zh_development_20200706_anchored_context_path \
  --attempt-id 22 \
  --workspace .
```

Attempt 23 reference-free status: succeeded after 4,263.996 seconds. Four create-once
checkpoints contain the two target folds under two disjoint anchor banks. All
checkpoint hashes matched; every checkpoint observed 21/21 anchors and its
uninterrupted conversation reached at least 3,599 seconds. The two folds contain 378
and 375 targets with union 753 and empty intersection. Every occurrence has exactly
two pass observations, and the pass-0/pass-1 anchor occurrence intersection is empty
in each fold. The result contains 373 inliers, 73 accepted reassignments, and 307
deferred ambiguities. Twenty path pairs are unanimous-different; only
`speaker-002`/`speaker-007` is unstable. Raw SHA-256:
`c34aa3fd84af257b906a614665a8786c3b09488e7cfa2d16e0fcc5bd86e08cd2`.

The separate score was `mask_speaker_attribution_accuracy_v1 =
0.9415082740447009`, below the frozen gate and slightly below v7. It detected the
correct seven-speaker rank. Score SHA-256:
`4e08f4b23d3867e2dcf9ee58ff3f53deb13c50f6e1159f1e70a3d8cddf2bcb02`.
Of 73 accepted reassignments, 32 were beneficial, eight harmful, and 33 neutral or
unscored; the net gain was only 3.95 seconds and their reference-only choice oracle
was `0.944916396737118`.

The append-only v2 evidence diagnostic then separated the available ceilings:

- baseline plus v8 candidates: `0.9653795131561445`;
- three source views without local boundary hypotheses: `0.9598359211817702`;
- source views plus v8 candidates: `0.9714839354469925`;
- source and local-boundary hypotheses: `0.9693161105698539`;
- all source, local, and v8 evidence: `0.9771785201988791`.

The full-hour carrier therefore falsified the split-context hypothesis but did not
solve path identity. No English or acceptance recording was opened.

Reference-free status: succeeded after 5,737.138 seconds. All eight checkpoint hashes
matched. The 753 canonical occurrences had exactly the frozen coverage
distribution—314 occurrences with two observations at the recording edges and 439
with four observations in the context overlap—and every context had both passes.
The two anchor banks were disjoint. The result contained 443 inliers, 71
reassignments, 239 deferred ambiguities, 20 unanimous-different path relations, and
one unstable `speaker-002`/`speaker-007` relation. Raw SHA-256:
`89672ea792b79d1700a5cfa2a5bb77514df8039c7be4b36fa58bd3bc1fe6afdb`.

The separate score was `0.9417958793352004`, only `0.0004601684647990`
above baseline and below the gate. The score SHA-256 is
`6858c3ccee0c67df9d5a0631c15309159ead1f472e5e60cb30e77ba854f45a76`.
The 71 accepted reassignments comprised 34 beneficial, four harmful, and 33 neutral
or unscored occurrences, for only `+5.46` net correct seconds. Their choice oracle was
`0.9449990832581365`. The union of all source, local, and v7 candidates had a
reference-only oracle of `0.9759202470529446`, barely above the gate; selecting a
whole MOSS local-label track as one speaker was separately rejected because its
duration-weighted truth oracle was only about `0.918`.

## Attempt 23: full-hour anchored context

Architecture v8 removes the artificial 2,700-second split. The frozen plan uses the
published 90-minute MOSS input contract: 21 cross-fitted path anchors followed by the
exact uninterrupted 3,600-second recording, for two target folds and two disjoint
anchor banks. The local model snapshot is
`e6d68cdfcddbdad1a7e8454f0cb859cad76e2502` and declares a 131,072-token text
context. The architecture config SHA-256 before inference is
`522c4424bcb85f7adeac0f28290a390143e0c59d4ee0ad1dada55b50882e2f99`.

```bash
.build/release/milk-transcribe-diarization-benchmark continue-moss-anchored-context-path \
  --config experiments/moss_speaker_path_1h_5plus_20260723/configs/development.json \
  --architecture-config experiments/moss_speaker_path_1h_5plus_20260723/configs/architecture_v9.json \
  --audio experiments/speaker_attribution_architecture_1h_5plus_20260723/runs/raw/artifacts/development_multichannel/channel_0.wav \
  --multi-context-raw experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_multi_context_path_attempt20.json \
  --output experiments/moss_speaker_path_1h_5plus_20260723/runs/raw/records/zh_development_20200706_full_hour_anchored_path_attempt23.json \
  --run-id zh_development_20200706_full_hour_anchored_path \
  --attempt-id 23 \
  --workspace .
```
