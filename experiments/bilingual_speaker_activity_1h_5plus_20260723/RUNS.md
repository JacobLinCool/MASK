# Frozen execution ledger

The objective remains **unverified** until the final `GATE.json` reports
`minimumAcrossAllRecordings > 0.975`. Every path below is create-once. A failed
stage is retained as evidence and is never replaced by a retry with changed
parameters.

## Completed local preparation

These commands were executed on 2026-07-23:

```bash
python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/prepare_corpus.py \
  --corpus experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/bilingual_corpus.jsonl \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/prepared_full_v2 \
  --scope full

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/package_holdout_inference_corpus.py \
  --manifest experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/prepared_full_v2/holdout_inference_manifest.jsonl \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/frozen_holdout_inference_corpus_v1
```

Frozen evidence:

- six audio files, exactly 3,600 seconds each, 691,200,264 bytes total;
- three English and three Mandarin recordings;
- portable manifest SHA-256
  `505df14d354d87ad7eb0826023e48d5a3b91181b87e847602c612540c0798fbc`;
- inference freeze SHA-256
  `3bec506d456536a15059bdbf4ac4e65de74d9bcc2c0d99b5f46472e45bb7a0d7`;
- no RTTM, speaker-count field, reference metadata, transcript, or symlink.

## Completed expanded development corpus

The following commands were executed successfully on 2026-07-23. Both downloads
are eligible because their create-once `DOWNLOAD_FREEZE.json` exists.

```bash
python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/download_ami_snapshot.py \
  --selection experiments/bilingual_speaker_activity_1h_5plus_20260723/configs/ami_selection.json \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/downloads/ami_scenario_1.6.2

uv run --python 3.12 --with huggingface-hub==0.33.4 \
  python experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/download_aishell4_snapshot.py \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/downloads/aishell4_711b0da

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/prepare_ami_corpus.py \
  --snapshot-root experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/downloads/ami_scenario_1.6.2 \
  --selection experiments/bilingual_speaker_activity_1h_5plus_20260723/configs/ami_selection.json \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/ami_scenario_corpus_v1

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/prepare_aishell4_corpus.py \
  --snapshot-root experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/downloads/aishell4_711b0da \
  --dataset-revision 711b0da412cc91f52ad7be1d07fe4e639ae0a659 \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/aishell4_training_development_v1

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/assemble_bilingual_corpus.py \
  --libricss-rows experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/libricss_training_sdm0/corpus_rows.jsonl \
  --ami-rows experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/ami_scenario_corpus_v1/corpus_rows.jsonl \
  --aishell-rows experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/aishell4_training_development_v1/corpus_rows.jsonl \
  --icsi-rows experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/icsi_sdm_evaluation_assets/corpus_rows.jsonl \
  --aishell-holdout-rows experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/aishell4_r002_holdouts/corpus_rows.jsonl \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/expanded_bilingual_corpus_v1.jsonl

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/prepare_corpus.py \
  --corpus experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/expanded_bilingual_corpus_v1.jsonl \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/prepared_expanded_full_v1 \
  --scope full

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/package_gpu_corpus.py \
  --corpus experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/expanded_bilingual_corpus_v1.jsonl \
  --include-split train \
  --include-split development \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/gpu_development_corpus_bundle_v3

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/package_gpu_development_input.py \
  --experiment-root experiments/bilingual_speaker_activity_1h_5plus_20260723 \
  --corpus-bundle experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/gpu_development_corpus_bundle_v3 \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/gpu_development_input_secretless.tar.zst \
  --manifest-output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/gpu_development_input_secretless.manifest.json
```

The development archive must contain exactly 96 usable AMI SDM training meetings,
20 AMI development meetings, every AISHELL-4 `test/R003,R004` session repurposed
for this custom training split, `train_L/R001` development, and the frozen
LibriCSS/ICSI sources. AMI `IS1003b` and `IS1007d` are excluded because the
[official data-problems inventory](https://groups.inf.ed.ac.uk/ami/corpus/dataproblems.shtml)
records their microphone-array audio as lost. The archive contains
no final holdout audio or reference.

Frozen evidence:

- AMI download freeze SHA-256
  `551e1fb8284156e34a6ac83679688cbda3a5d5fa0fe6abfd374e51a242c46b50`;
- AISHELL-4 download freeze SHA-256
  `af454af99063e3c05a364eec8ec9dad8b1f4b312bfdfa7213f609d0dab867dc9`;
- 96 AMI training and 20 AMI development recordings, all normalized to canonical
  mono; AMI preparation freeze SHA-256
  `c1b7e584fc944e12e9c3d0eae16b5198b76389a276df45cee222bc975e97d6ec`;
- 20 AISHELL-4 training and 16 AISHELL-4 development recordings with five to
  seven speakers; AISHELL-4 preparation freeze SHA-256
  `33bf290aca621d4d8dc7ccba5b1ecaa7c0ee98040f8f9017875b34c1eabc0bff`;
- 219 total corpus rows: 176 training, 37 development, and six holdout;
  expanded source manifest SHA-256
  `03af1b56ded1a8b3c4588f6064ec972aae9fb46c6484c5de70ee513adab289ed`;
- full split/speaker audit freeze SHA-256
  `8940be239a856ad317ef12d04150db4f21277663ea3673ebb3d5c655cd6347df`;
- development GPU bundle contains 213 recordings and excludes all six holdouts;
  its freeze SHA-256 is
  `bdc9b3151311c6d9f7e6e0c20c11684993aad8b8618ae76525720d55ee35b515`;
- the canonical 6,274,637,948-byte secretless autonomous GPU input archive has exactly
  451 members and SHA-256
  `5a7f0ed0f01e29877cb0bc28076ec17c8f936ca988bc367b81d8ab07ac1df121`.
  A complete streamed archive extraction through pinned Python zstandard then
  verified all 450 frozen payload files byte-for-byte and confirmed 213 recordings,
  `containsHoldoutAudio=false`, and `containsHoldoutReference=false`.

## Pending authorized RunPod development upload

Direct high-port SSH and Chrome control were unavailable from the execution
environment. Three GPU probes were stopped before data transfer. The validated
transport uses a one-time `runpodctl` relay for the input and a pod-local HTTPS
status server on port 19123 for progress and artifact download. No API key or
browser credential enters the pod.

The relay protocol was tested in both directions with a 24-byte probe. The
autonomous runner verifies the compressed archive hash and every file in
`INPUT_FREEZE.json`, runs the frozen bootstrap and development pipeline, then
publishes only the model bundle, completion record, selection evidence, logs,
and a hash-frozen evidence archive. The Linux transport binary is pinned to
official `runpodctl` 1.14.4 archive SHA-256
`12f0f44dd4d7bd82afeb29cd498b5748d842cad61074e898974a8992dec1572c`.
Remote decompression uses pinned Python `zstandard==0.23.0`; neither `curl` nor
a preinstalled `zstd` binary is assumed. The local
`build_autonomous_runpod_command.py` validates the real archive and manifest,
binds the separately relayed runner SHA-256, and emits a startup command that
contains no API key, token, or browser credential.

The only eligible model is
`mask_global_memory_eend_vc_v1.tar` emitted by the autonomous runner and bound
to `DEVELOPMENT_COMPLETE.json`, selected by the frozen maximum-minimum bilingual
development attribution metric. No holdout is visible during this run.

The 6.27 GB upload has not started because transferring local code and dataset
artifacts to RunPod requires explicit user authorization.

## Pending frozen holdout inference

After downloading the selected model bundle, package the second and separate
GPU input:

```bash
python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/package_frozen_holdout_gpu_input.py \
  --experiment-root experiments/bilingual_speaker_activity_1h_5plus_20260723 \
  --model-bundle experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/returned/development_run_v1/mask_global_memory_eend_vc_v1.tar \
  --inference-corpus experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/frozen_holdout_inference_corpus_v1 \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/frozen_holdout_gpu_input_v1.tar.zst \
  --manifest-output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/frozen_holdout_gpu_input_v1.manifest.json
```

Upload only that archive. It contains one frozen model plus six audio files;
the archive validator rejects any reference or speaker metadata. Run exactly
one attempt:

```bash
mkdir /workspace/frozen_holdout_gpu_input_v1
zstd -dc /workspace/frozen_holdout_gpu_input_v1.tar.zst |
  tar -xf - -C /workspace/frozen_holdout_gpu_input_v1
cd /workspace/frozen_holdout_gpu_input_v1
bash experiment/scripts/gpu_bootstrap.sh
python experiment/scripts/run_frozen_holdout_inference.py \
  --experiment-root experiment \
  --model-bundle model/mask_global_memory_eend_vc_v1.tar \
  --inference-corpus inference_corpus \
  --output /workspace/frozen_holdout_inference_attempt_1
```

The returned directory must contain
`HOLDOUT_INFERENCE_COMPLETE.json` and exactly six prediction RTTMs. It must not
contain a score or reference.

## Pending one-time local scoring

References become visible only after the preceding completion exists:

```bash
swift build --product mask-diarization-benchmark

python3 experiments/bilingual_speaker_activity_1h_5plus_20260723/scripts/score_frozen_holdouts.py \
  --scorer .build/debug/mask-diarization-benchmark \
  --acceptance experiments/bilingual_speaker_activity_1h_5plus_20260723/configs/acceptance.json \
  --recipe experiments/bilingual_speaker_activity_1h_5plus_20260723/configs/global_memory_eend_vc_recipe.json \
  --model-bundle experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/returned/development_run_v1/mask_global_memory_eend_vc_v1.tar \
  --inference-corpus experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/frozen_holdout_inference_corpus_v1 \
  --reference-manifest experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/prepared_full_v2/holdout_reference_manifest.jsonl \
  --preparation-freeze experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/artifacts/audio/prepared_full_v2/freeze.json \
  --gpu-output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/returned/frozen_holdout_inference_attempt_1 \
  --output experiments/bilingual_speaker_activity_1h_5plus_20260723/runs/raw/final_score_attempt_1
```

Success requires all six individual records—not an average—to exceed 0.975.
No second attempt, threshold search, language-specific parameter, or manual
correction is eligible.
