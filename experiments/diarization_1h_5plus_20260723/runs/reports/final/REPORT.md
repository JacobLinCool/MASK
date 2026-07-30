# One-Hour, Five-Plus-Speaker Diarization Validation

## Verdict

**FAIL** — `mask_speaker_attribution_accuracy_v1` is
**83.955%**; required
**>= 95.000%**.

## Experimental Unit

- Dataset: `AISHELL/AISHELL-4-train_L` (`hf:711b0da412cc91f52ad7be1d07fe4e639ae0a659`)
- Continuous audio: 3600.000000 seconds
- Scored interval: 3600.000000 seconds
- Reference speakers: 7
- Detected speakers: 7
- Clustering threshold: 0.8
- Oracle speaker count: none
- Inference wall time: 24.877289 seconds
- Processing speed: 144.710302x real time

## Primary Result

MILK Transcribe-gated attribution scores only known, single-speaker reference speech outside
the frozen collar. Timeline gaps are filled using the same nearest-speaker rule as
production fusion.

- Correctly attributed: 2335.270000 seconds
- Scored reference speech: 2781.590000 seconds
- Accuracy: 83.955%

## Standalone Diarizer Diagnostics

- DER: 18.185%
- Speaker confusion: 432.680000 seconds
- Missed speech: 44.180000 seconds
- False alarm: 28.970000 seconds

## Per-Speaker Attribution

| Reference speaker | Scored seconds | Accuracy |
| --- | ---: | ---: |
| `001-M` | 416.270000 | 92.303% |
| `002-M` | 431.380000 | 89.870% |
| `003-M` | 613.950000 | 93.509% |
| `004-M` | 350.950000 | 97.683% |
| `005-F` | 387.940000 | 96.005% |
| `006-F` | 276.130000 | 98.964% |
| `007-M` | 304.970000 | 0.239% |

## Interpretation

The primary result does not meet the frozen acceptance criterion. MILK Transcribe cannot be claimed to achieve 95% speaker attribution accuracy from this validation.
The metric conditions on known speech timestamps, matching the architecture where
MOSS supplies timestamps. DER is reported separately so this condition cannot hide
standalone speech-detection errors.

## Limitations

This deterministic one-hour artifact concatenates two real far-field Mandarin
meeting sessions with the same speaker set. It is not a cross-domain population
guarantee. Japanese media, studio podcasts, telephone audio, and different
microphones require their own labeled panels before making the same numeric claim.
