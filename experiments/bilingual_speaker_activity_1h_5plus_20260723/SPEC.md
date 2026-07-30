# Bilingual overlap-aware speaker activity experiment

## Objective

Demonstrate `mask_speaker_attribution_accuracy_v1 > 0.975`, without rounding, on
Mandarin Chinese (`zh`) and English (`en`) independently. Every acceptance recording
must be previously unseen, continuous, exactly 3,600 seconds, and contain at least five
reference speakers. The minimum recording score is the headline result; language or
recording averages cannot hide a failure.

## Architecture under test

The prior MOSS/Fluid identity-registration path and pairwise NeMo MSDD are failed
baselines only and are not eligible for this claim. The candidate architecture is
`mask_global_memory_eend_vc_v1` and has four explicit stages:

1. WavLM Base+ and a Conformer decode each 16-second raw-audio window into one
   categorical distribution over silence, ten singleton speakers, and every speaker
   pair. A categorical K=0 through K=10 evidence head conditions directly on those
   tracks' posterior activity mass, so local count and activity cannot be predicted by
   independent branches. Window-local identities are anonymous and permutation-invariant. Frames with
   more than two reference speakers are explicitly outside this output space and masked
   during training; they remain reported in the data audit and DER.
2. Every local speaker emits a learned profile. The recording-global memory constructs
   ten complete association hypotheses (K=1 through K=10), each with its own
   same-window-constrained assignments and four exemplars per proposed speaker. Every
   local observation is assigned jointly to a real speaker or a learned null state, so
   local over-segmentation can be rejected without a similarity threshold. At inference,
   an exact maximum-weight assignment permits each real speaker slot at most once per
   local window while private null columns absorb any number of false local tracks.
   Learned model evidence selects one complete hypothesis by categorical `argmax`, so
   speaker count and identity association cannot disagree structurally. There is no
   AHC, cosine similarity boundary, minimum cluster duration, or oracle count.
3. A full-speaker neural resegmenter conditions every frame jointly on the complete
   inferred speaker set. Speaker-axis self-attention and audio cross-conditioning emit
   the same coherent categorical subset distribution. Two fixed passes perform a
   posterior-weighted profile update; a non-decaying recurrent state preserves identity
   across overlapping 64-second chunks. Training carries the recurrent state through
   every chunk in each 64/256/1024/1600-second curriculum segment (1/5/21/33 windows).
   It uses four-window truncated backpropagation only to bound activation memory; the
   recurrent forward state is never shortened to a four-window sample.
4. MOSS contributes text and timestamps only. A deterministic temporal projection maps
   the independently decoded activity streams onto text intervals.

The local model, global memory, and resegmenter are trained on speaker-disjoint bilingual
data with powerset CE, count CE, local-observation null CE, global Hungarian identity,
same-window cannot-link,
cross-window consistency, speaker contrastive, boundary-transition, and profile-error
objectives. Long-context training follows the frozen 64/256/1024/1600-second curriculum.
Every activity decision is categorical `argmax`; no threshold field exists. Model
selection ultimately uses the minimum development recording attribution score.
Acceptance RTTM never participates in checkpoint selection.

## Data and split contract

- Mandarin development source: real far-field AISHELL-4 `train_L/R001` meetings.
  Mandarin training uses every R003/R004 meeting from the frozen mirror's official
  `test` directory as a custom training split. Mandarin holdout source: three frozen
  `train_L/R002` one-hour composites from 2020-07-08 and
  2020-07-09. Each composite joins consecutive captures from the same meeting group,
  trims only the unannotated source tail, and is exactly 3,600 seconds. No R002 audio
  or speaker may enter training or development.
- English training source: the official 98-meeting AMI scenario training partition,
  LibriCSS, and disjoint simulated meeting mixtures. The official 20-meeting AMI
  scenario development partition is development-only and cannot enter training. A LibriCSS
  mini-session contains eight speakers, but its six overlap conditions do not retain one
  fixed speaker set; they must not be concatenated and misrepresented as an eight-speaker
  one-hour recording.
- AMI activity references use the only-words diarization setup derived from manual
  annotation 1.6.2, frozen at `pyannote/AMI-diarization-setup` commit
  `67c2d539286e89f68952d5dcf83912bd9f01dfae`. Corpus-global participant IDs are
  preserved; meeting-local aliases are forbidden.
- English development sources: the 20 official AMI scenario development meetings and
  ICSI `Bed008` channel 6 single-distant-microphone audio. AMI provides broad real
  far-field development coverage; Bed008 is the target-domain five-plus-speaker anchor.
  English holdouts are ICSI `Bro003`, `Bro004`, and `Bro005`. Each ICSI asset is the
  first 3,600 seconds of one genuinely continuous meeting, never a concatenation or
  repeated clip; the holdouts contain 7–8 annotated speakers.
- Training may include simulated bilingual meetings, but every mixture recipe, source
  speaker, room response, noise source, and overlap schedule must be disjoint from the
  holdout partitions.
- Group IDs and global speaker namespaces must be disjoint across train, development,
  and holdout splits.
- Prepared model input is 16 kHz, mono, signed 16-bit PCM WAV.
- Holdout inference manifests contain audio paths only. RTTM paths and speaker counts are
  written to a separate reference manifest that is unavailable to the inference process.
- The portable holdout corpus contains exactly six one-hour WAV files plus its manifest
  and freeze. Its schema contains no speaker field, including null-valued fields, and
  rejects symlinks, extra files, absolute paths, or untracked bytes.
- Development inference follows the same leak-resistant rule. Development RTTM is opened
  only after model inference and is eligible for architecture iteration; holdout RTTM is
  opened only by the final scorer after the one permitted holdout inference.
- The remote GPU development bundle contains exactly the `train` and `development`
  partitions. It contains no holdout audio, holdout RTTM, holdout manifest row, source
  filesystem path, or holdout inventory entry. The development runner rejects any bundle
  whose frozen inventory claims otherwise.
- The expanded GPU bundle requires exactly 96 usable AMI single-distant-microphone
  train meetings and 20 AMI development meetings. `IS1003b` and `IS1007d` are excluded
  because the official AMI data-problems inventory records their microphone-array audio
  as lost; `IS1002a` and `IS1005d` remain excluded by the official scenario partition.
  The bundle also requires at least 60 LibriCSS recordings, all AISHELL-4
  `test/R003,R004` custom
  training sessions, at least two development recordings per language, and at least one real
  five-plus-speaker development recording per language.
- Before a GPU run, the EEND-VC preparation audit must show that no 16-second window
  exceeds ten distinct speakers. It must report, rather than silently relabel, every
  frame with more than two simultaneous reference speakers.

## Acceptance gate

- Exactly one frozen model bundle and one frozen inference recipe.
- At least three untouched recordings per language.
- Every recording is exactly 3,600 seconds and has at least five speakers.
- One inference attempt and one canonical transform per recording.
- No oracle speaker count, RTTM, transcript label, manual correction, parameter change,
  or retry may enter automatic inference.
- `min(score for every zh and en holdout) > 0.975`.
- The primary metric is rasterized at 10 ms with a 250 ms reference boundary collar,
  excludes reference-overlap frames, globally maps anonymous speakers with a one-to-one
  maximum-weight assignment, and fills hypothesis gaps by the nearest decoded speaker for
  attribution only. DER is reported separately and gap filling does not alter DER.

Until all conditions pass, the repository must state that the bilingual 97.5% objective
is unverified.

## Execution and evidence contract

The exact unexecuted data-preparation and GPU commands are recorded in `RUNS.md`.
Each output directory is create-once. Download freezes, corpus freezes, stage journals,
logs, checkpoint candidates, development scores, model bundles, and completion
manifests are retained as raw evidence. The final six holdouts remain outside the GPU
development archive and are exposed only after one model bundle and inference recipe
have been frozen. The frozen holdout GPU archive contains only that model, the categorical
inference implementation, and the six reference-free WAVs. Local scoring verifies the
returned completion, model hash, corpus hash, prepared reference freeze, and six
prediction hashes before reading any RTTM reference.
