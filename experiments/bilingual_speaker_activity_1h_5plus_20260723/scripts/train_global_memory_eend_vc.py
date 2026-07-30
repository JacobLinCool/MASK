#!/usr/bin/env python3
"""Train the local threshold-free EEND front end.

Long-context memory training and inference are separate subcommands so cached features
can be used for 1600-second curriculum stages without retaining a WavLM graph for an
entire meeting.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


EXPERIMENT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(EXPERIMENT))

from model.architecture import LocalPowersetEEND, WavLMFrameEncoder
from model.dataset import LocalWindowDataset, local_collate
from model.losses import (
    categorical_activity_loss,
    pit_targets,
    supervised_contrastive_loss,
)


class TrainingError(RuntimeError):
    pass


class LocalModel(nn.Module):
    def __init__(self, model_id: str, revision: str) -> None:
        super().__init__()
        self.frame_encoder = WavLMFrameEncoder(model_id, revision)
        self.local = LocalPowersetEEND()

    def forward(
        self, audio: torch.Tensor, sample_lengths: torch.Tensor
    ) -> tuple[object, torch.Tensor | None]:
        frames, padding_mask = self.frame_encoder(audio, sample_lengths)
        return self.local(frames, padding_mask), padding_mask


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False


def atomic_torch_save(payload: object, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def aligned_profile_labels(
    mappings: torch.Tensor, reference_labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.full_like(reference_labels, -1)
    valid = torch.zeros_like(reference_labels, dtype=torch.bool)
    for batch_index in range(mappings.shape[0]):
        reference_slots = torch.nonzero(mappings[batch_index] >= 0, as_tuple=False).squeeze(1)
        if reference_slots.numel() == 0:
            continue
        predicted_slots = mappings[batch_index].index_select(0, reference_slots)
        labels[batch_index, predicted_slots] = reference_labels[
            batch_index, reference_slots
        ]
        valid[batch_index, predicted_slots] = True
    return labels, valid


def local_objective(
    model: LocalModel,
    batch: dict[str, object],
    boundary_multiplier: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    output, padding_mask = model(batch["audio"], batch["sampleLengths"])
    reference_activity = batch["referenceActivity"]
    frame_mask = batch["frameMask"]
    if output.subsets.marginals.shape != reference_activity.shape:
        raise TrainingError(
            "feature/label frame contract mismatch: "
            f"model={tuple(output.subsets.marginals.shape)}, "
            f"reference={tuple(reference_activity.shape)}"
        )
    if padding_mask is not None:
        frame_mask = frame_mask & ~padding_mask
    targets = pit_targets(
        output.subsets.marginals,
        reference_activity,
        batch["referenceSpeakerCount"],
        model.local.subset_head.state_matrix,
        frame_mask,
    )
    activity = categorical_activity_loss(
        output.subsets.logits, targets, boundary_multiplier
    )
    count = nn.functional.cross_entropy(
        output.local_count_logits, batch["referenceSpeakerCount"]
    )
    profile_labels, profile_mask = aligned_profile_labels(
        targets.reference_to_prediction, batch["referenceSpeakerLabels"]
    )
    contrastive = supervised_contrastive_loss(
        output.profiles.reshape(-1, output.profiles.shape[-1]),
        profile_labels.reshape(-1),
        profile_mask.reshape(-1),
    )
    total = activity + 0.25 * count + 0.2 * contrastive
    return total, {
        "activity": float(activity.detach()),
        "count": float(count.detach()),
        "contrastive": float(contrastive.detach()),
        "total": float(total.detach()),
    }


def run_epoch(
    model: LocalModel,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    boundary_multiplier: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    example_count = 0
    grad_context = contextlib.nullcontext() if training else torch.no_grad()
    with grad_context:
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                loss, metrics = local_objective(model, batch, boundary_multiplier)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            batch_size = int(batch["audio"].shape[0])
            example_count += batch_size
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value * batch_size
    if example_count == 0:
        raise TrainingError("empty data loader")
    return {key: value / example_count for key, value in totals.items()}


def train_local(arguments: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise TrainingError("CUDA is required for WavLM EEND training")
    output = arguments.output.resolve()
    if output.exists():
        raise TrainingError(f"output already exists: {output}")
    output.mkdir(parents=True)
    recipe_path = arguments.recipe.resolve()
    recipe = json.loads(recipe_path.read_text())
    if recipe.get("architectureId") != "mask_global_memory_eend_vc_v1":
        raise TrainingError("wrong architecture recipe")
    seed = int(recipe["training"]["seed"])
    seed_everything(seed)
    train_dataset = LocalWindowDataset(arguments.train_manifest.resolve())
    development_dataset = LocalWindowDataset(arguments.development_manifest.resolve())
    generator = torch.Generator().manual_seed(seed)
    batch_size = int(recipe["training"]["localBatchSize"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=arguments.workers,
        pin_memory=True,
        collate_fn=local_collate,
        persistent_workers=arguments.workers > 0,
    )
    development_loader = DataLoader(
        development_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=arguments.workers,
        pin_memory=True,
        collate_fn=local_collate,
        persistent_workers=arguments.workers > 0,
    )
    device = torch.device("cuda")
    model = LocalModel(arguments.wavlm_model_id, arguments.wavlm_revision).to(device)
    wavlm_parameters = list(model.frame_encoder.backbone.parameters())
    wavlm_ids = {id(parameter) for parameter in wavlm_parameters}
    task_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in wavlm_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": wavlm_parameters, "lr": arguments.wavlm_learning_rate},
            {"params": task_parameters, "lr": arguments.task_learning_rate},
        ],
        weight_decay=arguments.weight_decay,
    )
    vocabulary_path = output / "speaker_vocabulary.json"
    vocabulary_path.write_text(
        json.dumps(
            {"schemaVersion": 1, "speakers": train_dataset.speaker_vocabulary},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    journal = output / "METRICS.jsonl"
    best_loss = float("inf")
    maximum_epochs = int(recipe["training"]["localMaximumEpochs"])
    boundary_multiplier = float(
        recipe["localModel"]["losses"]["boundaryTransitionMultiplier"]
    )
    for epoch in range(1, maximum_epochs + 1):
        training = run_epoch(
            model, train_loader, device, optimizer, boundary_multiplier
        )
        development = run_epoch(
            model, development_loader, device, None, boundary_multiplier
        )
        record = {"epoch": epoch, "train": training, "development": development}
        with journal.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        checkpoint = {
            "schemaVersion": 1,
            "architectureId": recipe["architectureId"],
            "wavlmModelId": arguments.wavlm_model_id,
            "wavlmRevision": arguments.wavlm_revision,
            "recipeSHA256": sha256(recipe_path),
            "epoch": epoch,
            "developmentLoss": development["total"],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "speakerVocabulary": train_dataset.speaker_vocabulary,
        }
        atomic_torch_save(checkpoint, output / "last.pt")
        if development["total"] < best_loss:
            best_loss = development["total"]
            atomic_torch_save(checkpoint, output / "best.pt")
        print(json.dumps(record, sort_keys=True), flush=True)
    evidence = {
        "schemaVersion": 1,
        "architectureId": recipe["architectureId"],
        "wavlmModelId": arguments.wavlm_model_id,
        "wavlmRevision": arguments.wavlm_revision,
        "recipeSHA256": sha256(recipe_path),
        "bestCheckpointSHA256": sha256(output / "best.pt"),
        "bestDevelopmentLoss": best_loss,
        "speakerVocabularySHA256": sha256(vocabulary_path),
    }
    (output / "COMPLETE.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--recipe", type=Path, required=True)
    subparsers = result.add_subparsers(dest="command", required=True)
    local = subparsers.add_parser("train-local")
    local.add_argument("--train-manifest", type=Path, required=True)
    local.add_argument("--development-manifest", type=Path, required=True)
    local.add_argument("--output", type=Path, required=True)
    local.add_argument("--wavlm-model-id", required=True)
    local.add_argument("--wavlm-revision", required=True)
    local.add_argument("--workers", type=int, default=4)
    local.add_argument("--wavlm-learning-rate", type=float, default=1e-5)
    local.add_argument("--task-learning-rate", type=float, default=3e-4)
    local.add_argument("--weight-decay", type=float, default=1e-2)
    local.set_defaults(function=train_local)
    return result


def main() -> None:
    arguments = parser().parse_args()
    arguments.function(arguments)


if __name__ == "__main__":
    try:
        main()
    except (TrainingError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
