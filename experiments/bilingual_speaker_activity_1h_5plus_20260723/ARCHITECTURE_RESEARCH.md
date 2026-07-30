# Architecture research for bilingual long-form diarization

Access date: 2026-07-23

## Research question and scope

Which architecture can make `mask_speaker_attribution_accuracy_v1 > 0.975` on every
untouched Mandarin and English recording in the frozen acceptance suite, where each
recording is exactly one hour and has at least five reference speakers? The system may
use raw audio at inference, but not transcript speaker labels, reference RTTM, oracle
speaker count, per-recording threshold search, manual correction, or a second holdout
attempt.

The cascaded NeMo MSDD candidate was rejected as structurally insufficient. This note
records why it was replaced by the all-K global-memory EEND-VC architecture before any
single-attempt holdout evaluation.

## Internal codebase baseline

### Facts

- `SpeakerActivityEngine` defines the correct raw-audio-only, overlap-aware model
  boundary. `SpeakerActivityResult.validated` enforces complete activity streams,
  multiple voiceprint exemplars, a model hash, and a declared architecture ID.
- `TranscriptSpeakerAlignment` maps independently decoded activity streams to text
  timestamps and has no MOSS-label fallback.
- No source type implements `SpeakerActivityEngine`, and neither the App nor CLI invokes
  it. The production path remains `HybridSpeakerAttributionEngine`.
- `HybridSpeakerAttributionEngine` calls `MossSpeakerRankEstimator` and passes the
  resulting count into FluidAudio as an exact speaker count. It also treats MOSS
  chunk-local labels as an identity view. This violates the candidate architecture's
  raw-audio-only inference boundary.
- The previously tested MOSS/Fluid/ERes2NetV2 architecture scored
  `0.8563552526062549` on its first unseen one-hour seven-speaker holdout. Its failure
  was dominated by speaker confusion rather than an incorrect total speaker count.
- The new experiment has a strict, independently executable RTTM scorer, frozen
  one-hour Mandarin and English splits, speaker-disjoint partitions, audio-only
  inference manifests, and an exclusive per-recording `> 0.975` gate.
- The former candidate recipe used NeMo 2.7.3 TitaNet fine-tuning followed by a
  five-scale pairwise MSDD. Its executable path and generated bundles have been removed;
  it remains only as a documented failed architecture.
- The current local development package contains only 62 training recordings and two
  development recordings. All six holdout recordings and references are excluded.
- The AMI ingestion contract now freezes the 96 usable SDM training meetings and
  20 development meetings from the official scenario partition. `IS1003b` and
  `IS1007d` are excluded because the official AMI data-problems inventory records
  their microphone-array audio as lost. The `only_words` RTTM reference is frozen at
  `pyannote/AMI-diarization-setup` commit
  `67c2d539286e89f68952d5dcf83912bd9f01dfae`. Those RTTMs are derived directly from
  AMI manual annotations 1.6.2 and preserve corpus-global participant IDs across the
  four meetings in a session. No AMI audio has been downloaded in the current run.

### Inferences

- The repository has a valid experimental boundary but not a production implementation
  of that boundary. Passing an experiment alone will still require an engine adapter,
  model export contract, and App/CLI rewiring.
- Correct speaker count is not enough. The prior seven-speaker holdout had the correct
  rank and still lost more than 14 percentage points, so an architecture whose main
  improvement is clustering/count estimation is unlikely to close the gap.
- Pairwise MSDD cannot define one coherent K-speaker active-subset distribution and is
  no longer an eligible baseline. The single development recording per language also
  gives weak evidence about recording-level variance.
- The next architecture must learn joint speaker activity and long-range identity
  consistency, explicitly model overlap, and preserve speaker memory across one hour.
  It cannot rely on post-hoc centroid repair of already contaminated turns.

## External landscape findings

### What the literature does and does not establish

No primary source found by the 2026-07-23 review demonstrates one frozen,
audio-only system that exceeds 97.5% speaker-attribution accuracy on every
continuous one-hour, five-or-more-speaker, unknown-count, far-field Mandarin and
English recording. Published DER is not `1 - mask_speaker_attribution_accuracy_v1`:
DER includes miss and false alarm, commonly uses different collars and overlap rules,
and is normally pooled across a corpus. The MILK Transcribe metric evaluates only reference
single-speaker frames, excludes a 250 ms boundary collar, fills hypothesis gaps for
attribution only, and performs a recording-global one-to-one mapping. Only raw
hypothesis RTTM rescored by the frozen MILK Transcribe scorer can establish the claim.

The strongest relevant evidence is nevertheless decisive about topology:

- **DiariZen / EEND-VC** uses a WavLM plus Conformer local powerset model and
  recording-global vector clustering. On real far-field data it reports 0.25 s collar
  DER of 5.9% on Mandarin AISHELL-4 and 9.8% on English AMI, and 0-collar DER of
  11.7% and 15.4%. AISHELL-4 contains 5--7 speakers in the test partition. This is
  the most directly relevant reproducible local activity model, but its AHC backend is
  threshold-based and its public weights are CC BY-NC 4.0.
- **WavLM local EEND error decomposition** reports, with a 250 ms collar, AISHELL-4
  miss 1.52%, false alarm 1.48%, and speaker confusion 2.19%. The confusion component
  is close enough to justify development against the MILK Transcribe metric, but it is an aggregate,
  not a per-recording one-hour guarantee.
- **EEND-VC** is specifically designed for arbitrary recording-level speaker count:
  short windows have a bounded number of local tracks, while constrained global
  association joins them across a long recording. NeMo maintainers likewise recommend
  EEND-VC rather than the four-track Sortformer checkpoint for more than four speakers.
- **SphereVBx-PF / MS-SphereVBx** replaces cosine/AHC thresholding with a spherical
  Bayesian mixture, automatic relevance determination, and same-window cannot-link
  constraints. It improves EEND-VC modestly (for example AISHELL-4 9.7% DER and AMI
  13.7% DER in the paper), showing that global association matters but cannot repair
  weak local segmentation or contaminated embeddings by itself.
- **Full-speaker TS-VAD** jointly conditions on the complete speaker set rather than
  evaluating independent speaker pairs. The Transformer variant is invariant to profile
  order and was trained on 19,500 hours of 2--10-speaker simulation, but still reports
  4.57% VoxConverse DER and severe degradation on five- and six-speaker CALLHOME.
  Oracle profiles improve it to 3.45%, demonstrating that profile quality is a hard
  bottleneck. PET-TSVAD's explicit missing/corrupted-profile training improves robustness
  but does not solve the target regime.
- **Long-sequence EEND** shows that short-clip training does not automatically extrapolate
  to an hour. LS-EEND needs a progressive 200/400/800/1600-second curriculum and a
  non-decaying retention state, yet still reports 42.98% DER for DIHARD-III recordings
  with at least five speakers. Fixed-track EEND-TA, despite more than 80,000 training
  hours and 1--8 speaker mixtures, reports 13--24% 0-collar DER in five-to-eight-speaker
  conditions.
- **Joint speech/text models** are not a shortcut. MOSS has a useful global speaker
  memory but publishes cpCER-style metrics rather than DER. The repository's own full
  context test scored about 94.7%, and the production wrapper chunks audio longer than
  45 minutes. SoulX-Transcriber reports 2.89% AISHELL-4 DER on short groups but degrades
  to 7.73% on constructed five-minute audio, uses a 35B model and roughly 100,000 hours
  of partly proprietary pretraining, and provides no one-hour evidence.
- **Multichannel spatial EEND** is the only public result found with speaker confusion
  comfortably below 2.5%: MC-EEND reports 0.66% confusion and 4.68% total 0-collar DER
  on controlled, seven-channel, eight-speaker LibriCSS. This is useful evidence for a
  future multichannel product path, not evidence for the current single-waveform ICSI
  and AISHELL protocol.

The data-scale result is equally important. The most relevant WavLM system used about
288 hours of real AMI, AISHELL-4 and AliMeeting training data. Stronger attractor or joint
models use thousands to tens of thousands of hours. The current 62-recording package is
not adequate evidence for a 97.5% generalization claim.

## Architecture comparison

| Architecture | Global speaker capacity | Joint overlap model | Hour identity | Threshold-free activity | Decision |
| --- | ---: | --- | --- | --- | --- |
| TitaNet + pairwise MSDD | nominally 10 | no coherent K-way distribution | clustering centroid | no; sigmoid boundary and fallback | reject |
| Sortformer checkpoint | 4 | fixed tracks | cache/track state | no | reject for 5+ |
| DiaPer / EEND-EDA | up to 10/20 slots | yes | whole-sequence attention/attractors | partially | reject as final; poor 5+ evidence |
| DiariZen local EEND + AHC | arbitrary global | local powerset | window embeddings + AHC | local only | retain local model; replace backend |
| EEND-VC + SphereVBx-PF | arbitrary global | local powerset | Bayesian global association | local yes; identity Bayesian | initialization baseline |
| Full-set TS-VAD | configured K | complete K-speaker conditioning | profiles shared across chunks | normally no | retain decoder topology, replace sigmoid output |
| **MILK Transcribe all-K global-memory full-K EEND-VC** | **1--10 inferred** | **categorical active subset** | **complete K=1--10 identity hypotheses + recurrent state** | **yes** | **selected** |

Pairwise MSDD is structurally deficient for this requirement. For K speakers it runs
`K choose 2` independent two-speaker decoders and averages K-1 outputs per speaker.
Those pair decisions do not define a coherent distribution over the recording's active
speaker subset; they can be mutually inconsistent, replicate one bad profile across
every related pair, and dilute evidence as K grows. A full-speaker decoder instead lets
all K profiles compete and cooperate in one permutation-equivariant forward pass and
produces one categorical active-subset distribution.

## Gap analysis vs current repository

1. The prior recipe trained pairwise MSDD and therefore implemented the rejected row of
   the comparison. Only its research finding is retained; its executable and generated
   development bundles were removed and it is not eligible for the claim.
2. The replacement corpus builder now emits local powerset labels, global
   local-to-recording speaker assignments, boundary targets and length-curriculum
   shards. Profile corruptions are produced online by the global trainer.
3. One development recording per language cannot estimate the tail risk relevant to an
   exclusive per-recording gate. Architecture iteration needs several speaker-disjoint
   development meetings per language while preserving the six frozen holdouts.
4. The training set under-represents real Mandarin and English far-field acoustics and
   five-to-ten-speaker dynamics. LibriCSS mini-sessions are controlled loudspeaker replay;
   the current AISHELL R003/R004 rows are only two one-hour composites, and the
  mirror's full `test/R003,R004` sessions are now imported as the custom training
  split. AISHELL-4 preparation has completed with 20 training and 16 development
  recordings. AMI preparation remains pending until its 116 selected audio files
  finish downloading. An audit of all local
   five-plus-speaker ICSI meetings found that their speakers overlap Bed008/Bro003/Bro004/
   Bro005, so they are intentionally excluded rather than mislabeled speaker-disjoint.
5. The replacement implementation now contains differentiable all-K global identity
   hypotheses, a joint categorical speaker-count decision, full-K conditioned
   resegmentation, profile-error augmentation and hour-scale recurrent inference. These
   components remain unvalidated until development training completes.
6. There is still no production `SpeakerActivityEngine` implementation or App/CLI wiring.

The final evaluation transport is now an independent reference-free architecture
boundary. One archive carries one frozen model and exactly six one-hour audio files.
Its manifest has no speaker-shaped field at all; a separate GPU runner emits six
hash-frozen RTTMs without a scorer. References enter only in the local one-time scorer,
which binds them back to the original prepared-corpus freeze before evaluating the
exclusive per-recording gate.
   MOSS-derived rank and labels remain in the production hybrid path and are ineligible
   for the final claim.

## Recommendations and prioritization

### Frozen architecture decision

Replace MSDD with `mask_global_memory_eend_vc_v1`, trained end-to-end in three stages:

1. **Local categorical proposal.** Fine-tune a commercially usable WavLM Base+ encoder
   and Conformer on 16-second windows. The measured development corpus contains as many
   as seven distinct identities in one local window, so the model uses ten anonymous
   local tracks; the output is a powerset softmax over none, singletons and pairs. PIT
   aligns anonymous tracks. Boundary-transition, overlap-count and speaker-contrastive
   losses train representations rather than a post-processing boundary.
2. **Recording-global speaker memory.** Every active local track emits a
   posterior-weighted embedding. The memory solves ten complete, differentiable global
   association hypotheses, one for each K from 1 through 10. Every hypothesis has its
   own slots, repeated same-window-constrained assignment, multi-exemplar profiles and
   model-evidence score. A learned null assignment absorbs false local tracks. The
   inference projection is an exact maximum-weight speaker-or-null assignment: a real
   speaker can be used at most once per local window, while private null columns require
   no threshold and have sufficient capacity for every rejected observation. A single
   categorical argmax selects one whole K hypothesis;
   count is therefore coupled to identity association instead of being predicted by an
   unrelated pooled head. Hungarian supervision and cross-window identity consistency
   train the association. There is no AHC, similarity cutoff or post-hoc cluster cut.
3. **Full-K neural resegmentation.** A permutation-equivariant decoder processes all
   inferred speaker slots jointly. Speaker-axis self-attention models competition;
   audio cross-attention conditions each speaker on the same frames. The head defines a
   single categorical distribution over none, K singletons and all speaker pairs
   (`1 + K + K(K-1)/2`, at most 56 states), so inference is `argmax`, not K independent
   thresholds. Two fixed passes update every slot with soft posterior-weighted exemplars
   and decode again. A non-decaying recording state anchors identities across 64-second
   overlapping chunks. Each curriculum segment propagates state through every 64-second
   window at a 48-second hop: the 1600-second stage therefore executes 33 recurrent
   windows. Four-window truncated backpropagation bounds memory without truncating the
   forward context.

### Training and evidence order

1. Expand real, speaker-disjoint development/training data before training: all eligible
   AISHELL-4 `test/R003,R004`, the frozen AMI scenario train/development partition, and
   LibriCSS. Do not use the audited ICSI
   meetings that share speakers with development or holdout. Keep
   licenses and product-use eligibility explicit. AliMeeting is a possible later
   Mandarin domain ablation, not a substitute for AISHELL-4's directly relevant
   4--8-speaker recordings. Use simulation only for rare 8--10
   speaker, overlap and code-switch conditions; do not let it replace real far-field data.
2. Train local powerset and embedding objectives first, then jointly train global
   association and full-K refinement with the 64/256/1024/1600-second recurrent
   curriculum. Inject profile merge, split, missing, contamination, short-speech and
   same-voice hard-negative errors during training.
3. Select checkpoints only on the minimum development recording score, with Mandarin
   and English both represented. Report count accuracy, identity switches/hour, MILK Transcribe
   attribution accuracy, and 0/0.25-second DER decomposition.
4. Freeze architecture, model hash, corpus hash and inference recipe before making the
   six holdout audio files visible to inference. Run each once. Do not sweep thresholds,
   retry, manually repair, or use reference count/RTTM/transcript speaker labels.
5. Implement and wire `SpeakerActivityEngine` only after the experiment passes. Until
   then, retain `>0.975` as an unverified research target, not a product claim.

## Risks, unknowns, and assumptions

- The selected architecture is the best-supported route, not a guarantee. No published
  checkpoint meets the exact gate, and 97.5% on every far-field recording is beyond
  currently published evidence.
- The all-K learned evidence module has not yet been trained on the target domain. It
  removes the count/association inconsistency by construction, but whether its evidence
  scores generalize to bilingual far-field meetings is an empirical question.
- WavLM pretraining is English-heavy. Real Mandarin fine-tuning is mandatory; bilingual
  identity invariance and code-switching remain empirical questions.
- Ten local tracks cover the observed maximum of seven distinct identities per
  16-second window in the current development corpus. Frames with more than two active
  speakers are outside the 56-state output space; the audit found 7,960 such frames and
  masks them during training while retaining them in DER reporting.
- The current primary scorer is deliberately attribution-focused and can hide miss/false
  alarm. DER components and raw RTTM must remain part of every development and holdout
  report.
- Six holdouts establish this frozen acceptance suite only. A general product-level
  95--98% claim requires a larger unseen corpus and a lower confidence bound, not merely
  the six-recording minimum.
- AISHELL-4 and AliMeeting are distributed under CC BY-SA 4.0. They are suitable for
  this research validation only under those terms; distributing product model weights
  trained on them requires a separate legal decision or differently licensed data.

## Sources

- Han et al., *Leveraging Self-Supervised Learning for Speaker Diarization*, ICASSP
  2025, <https://arxiv.org/abs/2409.09408>; code:
  <https://github.com/BUTSpeechFIT/DiariZen>.
- Kinoshita et al., *Integrating End-to-End Neural and Clustering-Based Diarization*,
  2021, <https://arxiv.org/abs/2105.09040>.
- Pálka et al., *SphereVBx*, 2026, <https://arxiv.org/abs/2606.24528>.
- Landini et al., *VBx for EEND-VC*, 2025,
  <https://arxiv.org/abs/2510.19572>.
- He et al., *Target-Speaker Voice Activity Detection for Unknown Number of Speaker*,
  Interspeech 2021, <https://www.isca-archive.org/interspeech_2021/he21c_interspeech.pdf>.
- Cheng et al., *Transformer-Based Target Speaker Voice Activity Detection*, 2022,
  <https://arxiv.org/abs/2208.13085>.
- Wang et al., *Seq2Seq-TSVAD*, 2023, <https://arxiv.org/abs/2210.16127>.
- Cheng et al., *PET-TSVAD*, 2024, <https://arxiv.org/abs/2309.12521>.
- Li et al., *Long-Sequence End-to-End Speaker Diarization*, 2025,
  <https://arxiv.org/abs/2410.06670>.
- Broughton and Samarakoon, *EEND-TA Scaling*, Interspeech 2025,
  <https://www.isca-archive.org/interspeech_2025/broughton25_interspeech.pdf>.
- Kamo et al., *NTT CHiME-8 System*, 2024,
  <https://www.isca-archive.org/chime_2024/kamo24_chime.pdf>.
- Taherian and Wang, *MC-EEND*, 2024, <https://arxiv.org/abs/2311.08630>.
- Fu et al., *AISHELL-4*, Interspeech 2021,
  <https://www.isca-archive.org/interspeech_2021/fu21b_interspeech.pdf>.
- AMI Corpus, official scenario partition and manual annotation 1.6.2,
  <https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml>;
  only-words diarization reference,
  <https://github.com/pyannote/AMI-diarization-setup>.
- Chen et al., *LibriCSS*, ICASSP 2020,
  <https://www.microsoft.com/en-us/research/wp-content/uploads/2020/04/ICASSP2020__Continuous_speech_separation__dataset_and_analysis.pdf>.
- OpenMOSS, *MOSS-Transcribe-Diarize*, 2026,
  <https://arxiv.org/abs/2601.01554>.
- Soul AI Lab, *SoulX-Transcriber*, 2026, <https://arxiv.org/abs/2606.02400>.
