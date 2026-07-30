# Claim–Evidence Map

## Claim

MILK Transcribe attributes at least 95% of scored single-speaker speech correctly in one
continuous 60-minute AISHELL-4 recording containing at least five speakers.

## Verdict

**FAIL**

## Evidence

- Experiment: `experiments/diarization_1h_5plus_20260723/SPEC.md`
- Config: `/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/diarization_1h_5plus_20260723/configs/final_holdout.json`
- Panel: `primary_1h_5plus_v1`
- Metric: `mask_speaker_attribution_accuracy_v1`
- Threshold: `>= 0.950000`
- Observed: `0.839545`
- Canonical metrics: `/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/diarization_1h_5plus_20260723/runs/tables/final_holdout/metrics.json`
- Canonical manifest: `/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/diarization_1h_5plus_20260723/runs/tables/final_holdout/MANIFEST.json`
- Raw evidence: `/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/diarization_1h_5plus_20260723/runs/raw/records/final_holdout_1h_7spk_attempt1.json`
- Transformation command: `.build/arm64-apple-macosx/release/mask-diarization-benchmark transform --config experiments/diarization_1h_5plus_20260723/configs/final_holdout.json --raw experiments/diarization_1h_5plus_20260723/runs/raw/records/final_holdout_1h_7spk_attempt1.json --output-directory experiments/diarization_1h_5plus_20260723/runs/tables/final_holdout`
- Analysis command: `.build/arm64-apple-macosx/release/mask-diarization-benchmark report --config experiments/diarization_1h_5plus_20260723/configs/final_holdout.json --tables-directory experiments/diarization_1h_5plus_20260723/runs/tables/final_holdout --output-directory experiments/diarization_1h_5plus_20260723/runs/reports/final`
- Report: `/Users/jacoblincool/Documents/GitHub/MILK Transcribe/experiments/diarization_1h_5plus_20260723/runs/reports/final/REPORT.md`
- Exclusions: `none`

## Limitation

This deterministic one-hour artifact concatenates two Mandarin far-field meeting
sessions with the same speaker set. It does not establish a population-level
guarantee for every language, microphone, or media domain.
