# Speaker diarization architecture validation

Date: 2026-07-23

## Outcome

The requested acceptance criterion is **not met**. The only valid, previously unseen
one-hour holdout contained seven speakers and scored
`mask_speaker_attribution_accuracy_v1 = 0.8563552526062549`, below the frozen `0.95`
requirement. It was inferred and transformed exactly once; no holdout-dependent retry
was performed.

This is an architectural failure, not a threshold calibration failure. The v6 design
still formed identities from contaminated MOSS/Fluid turns and only refined their
representations afterwards. The unseen recording demonstrated that this ordering can
lock in wrong identities for an entire recording.

## Acceptance evidence

- Duration: exactly 3600.000 seconds.
- Reference speaker count: 7.
- Detected speaker count: 7.
- Frozen architecture: `configs/architecture_v6.json`, SHA-256
  `59a2b42bb380423b95579e98fa6d937d5e585c5ff7e3604d82e6227dd829a289`.
- Final raw hypothesis: `runs/raw/records/holdout_20200707_attribution_v6_eres2netv2_attempt1.json`,
  SHA-256 `821c69cfa1491ca497d1175fe9dfd93508d4d95f3aefb667263bb0028882791b`.
- Canonical metrics: `runs/tables/holdout_20200707_v6_eres2netv2_attempt1/metrics.json`.
- Per-speaker metrics: `runs/tables/holdout_20200707_v6_eres2netv2_attempt1/speakers.json`.
- Correctly attributed speech: 2392.04 / 2793.28 scored seconds.
- Speaker confusion: 375.20 seconds.
- Worst speakers: `002-M = 70.6874%`, `003-M = 72.0585%`.

## Architecture experiments after the failed holdout

The failed holdout was promoted to development evidence. A second untouched holdout was
selected and frozen before audio download or inference in
`runs/raw/artifacts/ground_truth/holdout2_selection.json` (SHA-256
`96eccb22d841de79baa7b9d551092e7a4355eebca40810bfd7105af04bf5b7d5`).
Its audio remains unconsumed because no replacement architecture passed the two-day
development gate.

| Architecture | 2020-07-06 | 2020-07-07 | Finding |
|---|---:|---:|---|
| v6 ERes2NetV2 prototype refinement | 95.1643% canonical | 85.6355% canonical | Passed one day, failed unseen generalization |
| Recording-global ERes window graph | 94.8051% | 84.5943% | Removing Fluid identity anchors was insufficient |
| Equal-weight ERes + IPD/GCC graph | 94.8892% | 85.1256% | Eight-channel spatial features did not fix mixed turns |
| FSMN VAD → ERes → spectral graph | 84.0373% | not advanced | Cleaner VAD windows did not solve identity geometry |
| Cross-session CAM++ enrollment centroid | 93.9469% | not advanced | A single centroid destroys multimodal voice structure |
| Same-recording CAM++ roll-call, 30 s/person | 94.4592% | 85.1184% | Roll-call anchors alone were insufficient |
| Same-recording CAM++ roll-call, 120 s/person | not advanced | 86.3091% | More centroid coverage did not solve the model |
| WavLM Base+ SV + external enrollment | not advanced | 53.9171% | Short far-field windows were outside this model's useful regime |
| Active exemplar memory, 800 confirmations | not advanced | 93.3440% | Even 20 minutes of confirmed windows did not reach 95% |

The percentages after the canonical v6 rows use the same 10 ms, 250 ms total-collar,
injective diagnostic scorer. They are development results, not acceptance claims.

An oracle-only diagnostic retained every clean target CAM++ exemplar and reached
95.5099%. This proves that the MOSS timestamp layout and CAM++ representation have enough
information in aggregate, but it is not a deployable or valid inference result because
the exemplar labels came from target reference annotations. It must not be cited as a
system score.

## What architecture can succeed

The next implementation must replace the speaker path, not tune it:

1. Keep MOSS only for text and word/segment timestamps.
2. Run an independent, overlap-aware speaker-activity backbone on raw audio.
3. For five or more speakers and long recordings, use a cascaded meeting diarizer with
   multi-scale embeddings and a neural target-speaker VAD decoder. NVIDIA documents this
   as VAD → speaker embeddings → clustering → TS-VAD; the available Sortformer checkpoint
   is capped at four speakers and is therefore ineligible.
4. Train or fine-tune the activity decoder on the product's actual microphone geometry,
   languages, overlap rate, and five-to-ten-speaker meetings. Public generic checkpoints
   do not support a 95% guarantee on this domain: pyannote's current published AISHELL-4
   DER is 11.4% even for its premium Precision-2 pipeline.
5. Preserve multiple voiceprint exemplars per person. Do not collapse a person to one
   centroid and do not cap the bank by deleting acoustic modes. Voiceprints may identify
   activity streams, but must not define the activity boundaries.
6. Treat user corrections as hard constraints and re-decode the complete recording.
   Human review is required for a product-level 95–98% guarantee until the independent
   untouched evaluation suite demonstrates that the neural activity decoder itself meets
   the gate.
7. Require at least three untouched, continuous one-hour recordings with at least five
   speakers each. Freeze model, decoding, and speaker-count policy before any holdout
   audio is downloaded. Report the minimum recording accuracy, not the mean.

## Claim boundary

The repository now contains a reproducible negative result and several architecture
prototypes, but it does **not** contain a validated 95% diarizer. Shipping or describing
the current v6 path as 95% accurate would contradict the unseen evidence.

Official capability references:

- 3D-Speaker: <https://github.com/modelscope/3D-Speaker>
- pyannote benchmark: <https://github.com/pyannote/pyannote-audio>
- NVIDIA NeMo diarization architecture: <https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/intro.html>
- NVIDIA speaker-count limits/configuration: <https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/configs.html>
