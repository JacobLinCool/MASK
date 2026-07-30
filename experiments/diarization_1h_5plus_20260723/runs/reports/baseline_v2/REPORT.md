# One-Hour, Five-Plus-Speaker Diarization Validation

## Verdict

**FAIL** — `mask_speaker_attribution_accuracy_v1` is
**71.551%**; required
**>= 95.000%**.

## Experimental Unit

- Continuous audio: 3600.000000 seconds
- Scored interval: 3600.000000 seconds
- Reference speakers: 6
- Detected speakers: 5
- Inference wall time: 22.014711 seconds
- Processing speed: 163.527017x real time

## Primary Result

MILK Transcribe-gated attribution scores only known, single-speaker reference speech outside
the frozen collar. Timeline gaps are filled using the same nearest-speaker rule as
production fusion.

- Correctly attributed: 2087.810000 seconds
- Scored reference speech: 2917.920000 seconds
- Accuracy: 71.551%

## Standalone Diarizer Diagnostics

- DER: 29.963%
- Speaker confusion: 798.600000 seconds
- Missed speech: 50.810000 seconds
- False alarm: 24.900000 seconds

## Per-Speaker Attribution

| Reference speaker | Scored seconds | Accuracy |
| --- | ---: | ---: |
| `002-F` | 236.640000 | 93.919% |
| `003-F` | 118.090000 | 92.692% |
| `004-M` | 446.490000 | 98.759% |
| `005-M` | 779.030000 | 0.000% |
| `006-M` | 1231.670000 | 99.590% |
| `007-M` | 106.000000 | 83.519% |

## Interpretation

The primary result validates speaker identity attribution under the stated
architecture, where MOSS supplies speech timestamps. DER is intentionally reported
separately so known-timestamp scoring cannot conceal standalone speech-detection
errors.

## Limitations

One real far-field Mandarin meeting is the requested acceptance case, not a
cross-domain population guarantee. Japanese media, studio podcasts, telephone audio,
and different microphones require their own labeled panels before making the same
numeric claim.