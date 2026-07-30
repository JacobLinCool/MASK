# Run Log

Commands and immutable run identifiers are appended here as the experiment proceeds.

## Selection attempt `selection-v1` — failed as specified

```sh
swift run -c release mask-diarization-benchmark select --config experiments/diarization_1h_5plus_20260723/configs/primary.json --rttm-directory experiments/diarization_1h_5plus_20260723/runs/raw/artifacts/ground_truth --output experiments/diarization_1h_5plus_20260723/runs/raw/artifacts/ground_truth/selection.json
```

Result: `No RTTM satisfies the frozen selection rule`. All 20 official test recordings
were shorter than one hour. No model inference or accuracy result existed. See `SPEC.md`
revision v2 for the pre-inference correction.

## Selection attempt `selection-v2` — succeeded

Selected `L_R003S01C02` and `L_R003S02C02`: 4,506.504 annotated seconds and the
same six official speaker IDs. The composite was trimmed to exactly 3,600 seconds.
Source and prepared-artifact hashes are in `runs/raw/manifests/preparation.json`.

## Smoke run `smoke_60s_attempt1` — succeeded

Production threshold `0.7`; 60/60 progress units, 38 turns, two detected clusters,
28.776 seconds inference wall time, no error.

## Baseline run `primary_1h_5plus_attempt1` — failed acceptance

Production threshold `0.7`; 3,600/3,600 progress units, 579 turns, five detected
clusters for six reference speakers, 22.015 seconds inference wall time, no execution
error. Frozen primary attribution accuracy: `0.7155131052256402`, below `0.95`.
The unmodified raw record is `runs/raw/records/primary_1h_5plus_attempt1.json`; the
derived failure report is `runs/reports/baseline_v2/REPORT.md`.

## Calibration and holdout registration

Before any calibration candidate ran, SPEC v3 froze thresholds `0.75`, `0.80`, `0.85`
on the failed development artifact and froze the independent holdout as
`L_R004S01C01` + `L_R004S02C01` (seven different official speakers).

## Calibration grid — completed

| threshold | attribution accuracy | DER | detected/reference speakers |
|---:|---:|---:|---:|
| 0.75 | 0.9740842792 | 0.0503954872 | 6/6 |
| 0.80 | 0.9740842792 | 0.0503954872 | 6/6 |
| 0.85 | 0.9740842792 | 0.0503954872 | 6/6 |

All three unrounded primary values tied. The pre-registered lower-threshold tie-break
therefore selected `0.75` before holdout inference.

## First holdout `holdout_1h_7spk_attempt1` — failed acceptance

The fixed `0.75` configuration completed 3,600/3,600 progress units and detected 7/7
speakers, but its unrounded attribution accuracy was `0.944945034544032`, below `0.95`.
This is retained as a failed confirmatory result, not rounded into a pass.

## Final holdout registration

Before running any additional configuration on the failed holdout, SPEC v4 froze a new
seven-speaker, one-hour final holdout from the separate official AISHELL-4 `train_L`
snapshot: `20200706_L_R001S01C01` + `20200706_L_R001S02C01`. Their annotations total
4,081.0343 seconds. The remaining diagnostic grid on the failed holdout is `0.80` and
`0.85`, with the same lower-threshold tie-break.

## Failed-holdout diagnostics — completed

Thresholds `0.80` and `0.85` both reproduced the `0.75` result exactly:
`0.944945034544032`, DER `0.0667707628860511`, 7/7 detected/reference speakers.
The frozen lower-threshold tie-break selected `0.80` for the final holdout.

## Final holdout `final_holdout_1h_7spk_attempt1` — failed acceptance

The fixed `0.80` configuration completed 3,600/3,600 progress units, emitted 1,197
turns, and detected 7/7 speakers in 24.877 seconds. Frozen attribution accuracy was
`0.83954500843043`, below `0.95`; DER was `0.181849230116588`. No retry, threshold
change, oracle count, or manual correction was applied. SPEC v5 closes the experiment
as a negative result.

## Deterministic derivation check — passed

The final transform and report commands were each run twice. All seven derived artifact
SHA-256 values matched byte-for-byte across runs, including canonical metrics, canonical
manifest, `REPORT.md`, claim-evidence map, and report manifest.
