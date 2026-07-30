#!/usr/bin/env python3
"""Train recording-global speaker memory and full-K categorical resegmentation."""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


EXPERIMENT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(EXPERIMENT))

from model.architecture import FullSpeakerResegmenter, GlobalSpeakerMemory
from model.losses import (
    association_identity_loss,
    categorical_activity_loss,
    cross_window_consistency_loss,
    exemplar_compactness_loss,
    mapped_powerset_targets,
    observation_rejection_loss,
    same_window_cannot_link_loss,
)


SPEAKER_CAPACITY = 10
RESEGMENTATION_FRAMES = 3200
RESEGMENTATION_HOP_FRAMES = 2400
RESEGMENTATION_GRADIENT_WINDOWS = 4
MINIMUM_GPU_MEMORY_BYTES = 45 * 1024**3


class TrainingError(RuntimeError):
    pass


def recurrent_window_starts(frame_count: int) -> tuple[int, ...]:
    if frame_count < RESEGMENTATION_FRAMES:
        raise TrainingError("recurrent segment is shorter than 64 seconds")
    remainder = (frame_count - RESEGMENTATION_FRAMES) % RESEGMENTATION_HOP_FRAMES
    if remainder != 0:
        raise TrainingError("recurrent segment does not fit the frozen 64/48-second grid")
    window_count = (
        (frame_count - RESEGMENTATION_FRAMES) // RESEGMENTATION_HOP_FRAMES + 1
    )
    return tuple(
        index * RESEGMENTATION_HOP_FRAMES for index in range(window_count)
    )


def validate_recipe_contract(recipe: dict[str, object]) -> None:
    expected = {
        ("schemaVersion",): 1,
        ("architectureId",): "mask_global_memory_eend_vc_v1",
        ("sampleRateHz",): 16000,
        ("frameRateHz",): 50,
        ("maximumRecordingSpeakers",): SPEAKER_CAPACITY,
        ("maximumSimultaneousSpeakers",): 2,
        ("globalMemory", "maximumSpeakers"): SPEAKER_CAPACITY,
        ("globalMemory", "exemplarsPerSpeaker"): 4,
        ("globalMemory", "slotIterations"): 5,
        ("globalMemory", "sinkhornIterations"): 8,
        ("resegmentation", "windowSeconds"): 64.0,
        ("resegmentation", "hopSeconds"): 48.0,
        ("resegmentation", "fixedPassCount"): 2,
        ("training", "globalBatchSize"): 1,
        ("training", "truncatedBackpropagationWindows"): (
            RESEGMENTATION_GRADIENT_WINDOWS
        ),
    }
    for path, required in expected.items():
        value: object = recipe
        for key in path:
            if not isinstance(value, dict) or key not in value:
                raise TrainingError(f"recipe is missing {'.'.join(path)}")
            value = value[key]
        if value != required:
            raise TrainingError(
                f"recipe contract mismatch for {'.'.join(path)}: "
                f"expected {required!r}, found {value!r}"
            )
    training = recipe["training"]
    assert isinstance(training, dict)
    if [int(value) for value in training["lengthCurriculumSeconds"]] != [
        64,
        256,
        1024,
        1600,
    ]:
        raise TrainingError("recipe recurrent curriculum is not frozen")
    if tuple(training["profileCorruptions"]) != PROFILE_CORRUPTIONS:
        raise TrainingError("recipe profile corruptions do not match implementation")
    global_losses = recipe["globalMemory"]["losses"]
    if global_losses != {
        "globalCountCrossEntropy": 0.5,
        "observationRejectionCrossEntropy": 0.5,
        "hungarianIdentity": 1.0,
        "crossWindowConsistency": 0.5,
        "sameWindowCannotLink": 0.25,
        "exemplarCompactness": 0.1,
    }:
        raise TrainingError("recipe global loss weights do not match implementation")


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


def atomic_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


class CurriculumDataset(Dataset[dict[str, object]]):
    def __init__(self, manifest: Path, cache_directory: Path, curriculum_seconds: int) -> None:
        self.cache_directory = cache_directory.resolve()
        self.rows = [
            json.loads(line) for line in manifest.read_text().splitlines() if line.strip()
        ]
        self.rows = [
            row for row in self.rows if int(row["curriculumSeconds"]) == curriculum_seconds
        ]
        if not self.rows:
            raise TrainingError(
                f"{manifest}: no {curriculum_seconds}-second curriculum examples"
            )

    def __len__(self) -> int:
        return len(self.rows)

    @functools.lru_cache(maxsize=2)
    def load_recording(self, recording_id: str) -> dict[str, object]:
        path = self.cache_directory / f"{recording_id}.pt"
        if not path.is_file():
            raise TrainingError(f"missing feature cache: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        required = {
            "frames",
            "frameTimes",
            "localObservations",
            "observationWindowIds",
            "observationWindowStartSeconds",
            "referenceActivity",
            "referenceFrameMask",
            "referenceSpeakerCount",
            "observationReferenceSpeakers",
            "observationReferenceMask",
        }
        if payload.get("architectureId") != "mask_global_memory_eend_vc_v1":
            raise TrainingError(f"{path}: wrong architecture cache")
        if required - payload.keys():
            raise TrainingError(f"{path}: training cache is incomplete")
        frames = payload["frames"]
        frame_times = payload["frameTimes"]
        observations = payload["localObservations"]
        observation_windows = payload["observationWindowIds"]
        observation_starts = payload["observationWindowStartSeconds"]
        reference = payload["referenceActivity"]
        reference_mask = payload["referenceFrameMask"]
        if (
            not isinstance(frames, torch.Tensor)
            or frames.ndim != 2
            or frames.shape[1] != 256
            or frames.dtype != torch.float16
        ):
            raise TrainingError(f"{path}: cached frames must be float16 [frames, 256]")
        if (
            not isinstance(frame_times, torch.Tensor)
            or frame_times.shape != (frames.shape[0],)
        ):
            raise TrainingError(f"{path}: cached frame times do not align")
        if (
            not isinstance(observations, torch.Tensor)
            or observations.ndim != 2
            or observations.shape[1] != 256
            or observations.dtype != torch.float16
        ):
            raise TrainingError(
                f"{path}: local observations must be float16 [observations, 256]"
            )
        if (
            observation_windows.shape != (observations.shape[0],)
            or observation_starts.shape != (observations.shape[0],)
        ):
            raise TrainingError(f"{path}: local observation metadata does not align")
        if (
            reference.shape != (frames.shape[0], SPEAKER_CAPACITY)
            or reference.dtype != torch.uint8
            or reference_mask.shape != (frames.shape[0],)
            or reference_mask.dtype != torch.bool
        ):
            raise TrainingError(f"{path}: cached reference activity does not align")
        return payload

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        recording_id = str(row["recordingId"])
        payload = self.load_recording(recording_id)
        start = float(row["offsetSeconds"])
        end = start + float(row["durationSeconds"])
        frame_times = payload["frameTimes"]
        frame_selection = (frame_times >= start) & (frame_times < end)
        selected_indices = torch.nonzero(frame_selection, as_tuple=False).squeeze(1)
        if selected_indices.numel() == 0:
            raise TrainingError(f"{recording_id}: curriculum segment has no cached frames")
        reference_full = payload["referenceActivity"].index_select(0, selected_indices).float()
        active_full_slots = torch.nonzero(
            reference_full.any(dim=0), as_tuple=False
        ).squeeze(1)
        if active_full_slots.numel() < 1 or active_full_slots.numel() > SPEAKER_CAPACITY:
            raise TrainingError(f"{recording_id}: invalid curriculum reference count")
        reference = torch.zeros(reference_full.shape[0], SPEAKER_CAPACITY)
        reference[:, : active_full_slots.numel()] = reference_full.index_select(
            1, active_full_slots
        )
        full_to_segment = torch.full((SPEAKER_CAPACITY,), -1, dtype=torch.long)
        full_to_segment[active_full_slots] = torch.arange(active_full_slots.numel())

        observation_start = payload["observationWindowStartSeconds"]
        observation_selection = (observation_start < end) & (
            observation_start + 16.0 > start
        )
        observation_indices = torch.nonzero(
            observation_selection, as_tuple=False
        ).squeeze(1)
        if observation_indices.numel() == 0:
            raise TrainingError(f"{recording_id}: curriculum segment has no observations")
        observations = payload["localObservations"].index_select(0, observation_indices).float()
        window_ids = payload["observationWindowIds"].index_select(0, observation_indices)
        reference_observations = payload["observationReferenceSpeakers"].index_select(
            0, observation_indices
        )
        valid_observation = payload["observationReferenceMask"].index_select(
            0, observation_indices
        ) & (reference_observations >= 0)
        remapped_observations = torch.full_like(reference_observations, -1)
        if valid_observation.any():
            remapped = full_to_segment.index_select(
                0, reference_observations[valid_observation]
            )
            still_active = remapped >= 0
            valid_positions = torch.nonzero(valid_observation, as_tuple=False).squeeze(1)
            remapped_observations[valid_positions[still_active]] = remapped[still_active]
            valid_observation = remapped_observations >= 0

        segment_frames = payload["frames"].index_select(0, selected_indices)
        segment_frame_mask = payload["referenceFrameMask"].index_select(
            0, selected_indices
        )
        if reference.shape[0] < RESEGMENTATION_FRAMES:
            raise TrainingError(
                f"{recording_id}: curriculum segment is shorter than 64 seconds"
            )
        sequence_starts = recurrent_window_starts(reference.shape[0])
        possible_windows = len(sequence_starts)
        frames = torch.stack(
            [
                segment_frames[
                    window_start : window_start + RESEGMENTATION_FRAMES
                ]
                for window_start in sequence_starts
            ]
        )
        reference = torch.stack(
            [
                reference[window_start : window_start + RESEGMENTATION_FRAMES]
                for window_start in sequence_starts
            ]
        )
        reference_frame_mask = torch.stack(
            [
                segment_frame_mask[
                    window_start : window_start + RESEGMENTATION_FRAMES
                ]
                for window_start in sequence_starts
            ]
        )
        triangle = (
            1
            - torch.linspace(-1, 1, RESEGMENTATION_FRAMES, dtype=torch.float32).abs()
        ).clamp_min(1e-3)
        fusion_mass = torch.zeros(segment_frames.shape[0], dtype=torch.float32)
        for window_start in sequence_starts:
            fusion_mass[
                window_start : window_start + RESEGMENTATION_FRAMES
            ] += triangle
        if (fusion_mass <= 0).any():
            raise TrainingError(f"{recording_id}: recurrent windows do not cover the segment")
        profile_fusion_weights = torch.stack(
            [
                triangle
                / fusion_mass[
                    window_start : window_start + RESEGMENTATION_FRAMES
                ]
                for window_start in sequence_starts
            ]
        )
        state_frame_mask = torch.zeros(
            possible_windows, RESEGMENTATION_FRAMES, dtype=torch.bool
        )
        if possible_windows > 1:
            state_frame_mask[
                1:, : RESEGMENTATION_FRAMES - RESEGMENTATION_HOP_FRAMES
            ] = True
        return {
            "recordingId": recording_id,
            "frames": frames,
            "referenceActivity": reference,
            "referenceFrameMask": reference_frame_mask,
            "profileFusionWeights": profile_fusion_weights,
            "stateFrameMask": state_frame_mask,
            "referenceSpeakerCount": torch.tensor(active_full_slots.numel(), dtype=torch.long),
            "observations": observations,
            "observationMask": torch.ones(observations.shape[0], dtype=torch.bool),
            "observationReferenceMask": valid_observation,
            "observationReferenceSpeakers": remapped_observations,
            "windowIds": window_ids,
        }


def single_item_collate(rows: list[dict[str, object]]) -> dict[str, object]:
    if len(rows) != 1:
        raise TrainingError("global curriculum requires batch size one")
    row = rows[0]
    return {
        key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
        for key, value in row.items()
    }


class GlobalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.memory = GlobalSpeakerMemory()
        self.resegmenter = FullSpeakerResegmenter()


PROFILE_CORRUPTIONS = (
    "cross-speaker-contamination",
    "merge",
    "split",
    "short-speech",
    "same-voice-hard-negative",
    "missing",
)


def corrupt_profiles(
    profiles: torch.Tensor,
    speaker_count: torch.Tensor,
    forced_corruptions: tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Apply the frozen differentiable profile-error curriculum to active slots only."""

    if profiles.ndim != 4 or speaker_count.shape != (profiles.shape[0],):
        raise ValueError("profile corruption tensors do not align")
    unknown = set(forced_corruptions or ()) - set(PROFILE_CORRUPTIONS)
    if unknown:
        raise ValueError(f"unknown profile corruptions: {sorted(unknown)}")
    result = profiles.clone()
    for batch_index in range(profiles.shape[0]):
        count = int(speaker_count[batch_index].item())
        if count < 1 or count > profiles.shape[1]:
            raise ValueError("speaker count is outside profile capacity")
        if forced_corruptions is None:
            selected = tuple(
                name
                for name, probability in (
                    ("cross-speaker-contamination", 0.50),
                    ("merge", 0.25),
                    ("split", 0.25),
                    ("short-speech", 0.25),
                    ("same-voice-hard-negative", 0.25),
                    ("missing", 0.25),
                )
                if torch.rand((), device=profiles.device) < probability
            )
        else:
            selected = forced_corruptions

        if "cross-speaker-contamination" in selected and count >= 2:
            order = torch.randperm(count, device=profiles.device)
            amount = torch.empty((), device=profiles.device).uniform_(0.05, 0.25)
            active = result[batch_index, :count]
            result[batch_index, :count] = nn.functional.normalize(
                (1 - amount) * active + amount * active.index_select(0, order),
                dim=-1,
            )
        if "merge" in selected and count >= 2:
            pair = torch.randperm(count, device=profiles.device)[:2]
            left, right = int(pair[0]), int(pair[1])
            merged = nn.functional.normalize(
                result[batch_index, left] + result[batch_index, right], dim=-1
            )
            result[batch_index, left] = merged
        if "split" in selected and count >= 2:
            pair = torch.randperm(count, device=profiles.device)[:2]
            source, target = int(pair[0]), int(pair[1])
            result[batch_index, target] = result[batch_index, source]
        if "short-speech" in selected:
            speaker = int(torch.randint(count, (), device=profiles.device))
            exemplar = int(
                torch.randint(profiles.shape[2], (), device=profiles.device)
            )
            result[batch_index, speaker] = result[
                batch_index, speaker, exemplar
            ].unsqueeze(0).expand_as(result[batch_index, speaker])
        if "same-voice-hard-negative" in selected and count >= 2:
            means = nn.functional.normalize(
                result[batch_index, :count].mean(dim=1), dim=-1
            )
            similarity = means @ means.transpose(0, 1)
            similarity.fill_diagonal_(torch.finfo(similarity.dtype).min)
            flat = int(similarity.argmax())
            source, target = divmod(flat, count)
            amount = torch.empty((), device=profiles.device).uniform_(0.15, 0.35)
            result[batch_index, target] = nn.functional.normalize(
                (1 - amount) * result[batch_index, target]
                + amount * result[batch_index, source],
                dim=-1,
            )
        if "missing" in selected:
            speaker = int(torch.randint(count, (), device=profiles.device))
            result[batch_index, speaker] = 0

        if torch.rand((), device=profiles.device) < 0.25:
            exemplar_order = torch.randperm(
                profiles.shape[2], device=profiles.device
            )
            result[batch_index, :count] = result[
                batch_index, :count
            ].index_select(1, exemplar_order)
    return result


def objective(
    model: GlobalModel,
    batch: dict[str, object],
    training: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    memory = model.memory(
        batch["observations"],
        batch["observationMask"],
        batch["windowIds"],
        selection_count=batch["referenceSpeakerCount"],
    )
    association, identity_mapping = association_identity_loss(
        memory.assignment,
        batch["observationReferenceSpeakers"],
        batch["observationReferenceMask"],
        batch["referenceSpeakerCount"],
    )
    count = nn.functional.cross_entropy(
        memory.count_logits, batch["referenceSpeakerCount"] - 1
    )
    rejection = observation_rejection_loss(
        memory.rejection_probability,
        batch["observationMask"],
        batch["observationReferenceMask"],
    )
    cannot_link = same_window_cannot_link_loss(
        memory.assignment, batch["observationMask"], batch["windowIds"]
    )
    compactness = exemplar_compactness_loss(
        memory.profiles, batch["referenceSpeakerCount"]
    )
    profiles = (
        corrupt_profiles(memory.profiles, batch["referenceSpeakerCount"])
        if training
        else memory.profiles
    )
    decode_count = (
        batch["referenceSpeakerCount"] if training else memory.speaker_count
    )
    frames = batch["frames"]
    reference_activity = batch["referenceActivity"]
    reference_frame_mask = batch["referenceFrameMask"]
    profile_fusion_weights = batch["profileFusionWeights"]
    state_frame_mask = batch["stateFrameMask"]
    if frames.ndim == 3:
        frames = frames.unsqueeze(1)
        reference_activity = reference_activity.unsqueeze(1)
        reference_frame_mask = reference_frame_mask.unsqueeze(1)
        profile_fusion_weights = profile_fusion_weights.unsqueeze(1)
        state_frame_mask = state_frame_mask.unsqueeze(1)
    if frames.ndim != 4:
        raise TrainingError("resegmentation frames must be a window sequence")
    window_count = frames.shape[1]
    if not (
        reference_activity.shape[:3] == frames.shape[:3]
        and reference_frame_mask.shape == frames.shape[:3]
        and profile_fusion_weights.shape == frames.shape[:3]
        and state_frame_mask.shape == frames.shape[:3]
    ):
        raise TrainingError("resegmentation sequence tensors do not align")
    gradient_window_count = (
        min(RESEGMENTATION_GRADIENT_WINDOWS, window_count)
        if training
        else window_count
    )
    maximum_gradient_start = window_count - gradient_window_count
    gradient_start = (
        int(torch.randint(maximum_gradient_start + 1, (), device=profiles.device).item())
        if training and maximum_gradient_start > 0
        else 0
    )
    gradient_end = gradient_start + gradient_window_count

    first_state = None
    profile_sums: list[torch.Tensor] = []
    profile_masses: list[torch.Tensor] = []
    for window_index in range(window_count):
        gradient_window = training and gradient_start <= window_index < gradient_end
        window_context = contextlib.nullcontext() if gradient_window else torch.no_grad()
        with window_context:
            window_frames = frames[:, window_index].to(
                profiles.device, dtype=profiles.dtype, non_blocking=True
            )
            window_state_mask = state_frame_mask[:, window_index].to(
                profiles.device, non_blocking=True
            )
            state_input = (
                first_state
                if gradient_window or first_state is None
                else first_state.detach()
            )
            first = model.resegmenter(
                window_frames,
                profiles,
                decode_count,
                state=state_input,
                padding_mask=window_state_mask,
                update_profiles=False,
            )
            first_state = first.state
            pooled, mass = model.resegmenter.profile_statistics(
                window_frames,
                first.subsets.marginals,
                profile_fusion_weights[:, window_index].to(
                    profiles.device,
                    dtype=first.subsets.marginals.dtype,
                    non_blocking=True,
                ),
            )
            profile_sums.append(pooled)
            profile_masses.append(mass)
    refined_profiles = model.resegmenter.update_profiles_from_statistics(
        profiles,
        torch.stack(profile_sums).sum(dim=0),
        torch.stack(profile_masses).sum(dim=0),
    )

    second_state = None
    activity_losses: list[torch.Tensor] = []
    second_window_limit = gradient_end if training else window_count
    for window_index in range(second_window_limit):
        gradient_window = not training or gradient_start <= window_index < gradient_end
        window_context = contextlib.nullcontext() if gradient_window else torch.no_grad()
        with window_context:
            window_frames = frames[:, window_index].to(
                profiles.device, dtype=profiles.dtype, non_blocking=True
            )
            window_state_mask = state_frame_mask[:, window_index].to(
                profiles.device, non_blocking=True
            )
            state_input = (
                second_state
                if gradient_window or second_state is None
                else second_state.detach()
            )
            second = model.resegmenter(
                window_frames,
                refined_profiles,
                decode_count,
                state=state_input,
                padding_mask=window_state_mask,
                update_profiles=False,
            )
            second_state = second.state
        if not gradient_window:
            continue
        targets = mapped_powerset_targets(
            reference_activity[:, window_index].to(
                profiles.device, non_blocking=True
            ),
            batch["referenceSpeakerCount"],
            identity_mapping,
            model.resegmenter.subset_head.state_matrix,
            reference_frame_mask[:, window_index].to(
                profiles.device, non_blocking=True
            )
            & ~window_state_mask,
        )
        activity_losses.append(
            categorical_activity_loss(
                second.subsets.logits,
                targets,
                boundary_transition_multiplier=2.0,
            )
        )
    activity = torch.stack(activity_losses).mean()
    cross_window = cross_window_consistency_loss(
        memory.assignment,
        batch["observationReferenceSpeakers"],
        batch["observationReferenceMask"],
    )
    total = (
        activity
        + association
        + 0.5 * count
        + 0.5 * rejection
        + 0.5 * cross_window
        + 0.25 * cannot_link
        + 0.1 * compactness
    )
    return total, {
        "total": float(total.detach()),
        "activity": float(activity.detach()),
        "association": float(association.detach()),
        "crossWindow": float(cross_window.detach()),
        "count": float(count.detach()),
        "rejection": float(rejection.detach()),
        "cannotLink": float(cannot_link.detach()),
        "compactness": float(compactness.detach()),
        "predictedCount": float(memory.speaker_count.float().mean().detach()),
        "countAccuracy": float(
            (memory.speaker_count == batch["referenceSpeakerCount"])
            .float()
            .mean()
            .detach()
        ),
        "sequenceWindows": float(window_count),
        "gradientWindows": float(gradient_window_count),
        "sequenceHostMiB": float(
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in (
                    frames,
                    reference_activity,
                    reference_frame_mask,
                    profile_fusion_weights,
                    state_frame_mask,
                )
            )
            / 1024**2
        ),
    }


def run_epoch(
    model: GlobalModel,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    maxima: dict[str, float] = {}
    count = 0
    gradient_context = contextlib.nullcontext() if training else torch.no_grad()
    with gradient_context:
        for raw_batch in loader:
            cpu_sequence_keys = {
                "frames",
                "referenceActivity",
                "referenceFrameMask",
                "profileFusionWeights",
                "stateFrameMask",
            }
            batch = {
                key: value.to(device, non_blocking=True)
                if isinstance(value, torch.Tensor) and key not in cpu_sequence_keys
                else value
                for key, value in raw_batch.items()
            }
            if training:
                optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                loss, metrics = objective(model, batch, training)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            if device.type == "cuda":
                metrics["peakAllocatedGiB"] = (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                )
            count += 1
            for key, value in metrics.items():
                if key == "peakAllocatedGiB":
                    maxima[key] = max(maxima.get(key, 0.0), value)
                else:
                    totals[key] = totals.get(key, 0.0) + value
    if count == 0:
        raise TrainingError("empty global data loader")
    return {
        **{key: value / count for key, value in totals.items()},
        **maxima,
    }


def train(arguments: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise TrainingError("CUDA is required for global-memory training")
    output = arguments.output.resolve()
    if output.exists():
        raise TrainingError(f"output already exists: {output}")
    output.mkdir(parents=True)
    recipe_path = arguments.recipe.resolve()
    recipe = json.loads(recipe_path.read_text())
    validate_recipe_contract(recipe)
    seed = int(recipe["training"]["seed"])
    seed_everything(seed)
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    if properties.total_memory < MINIMUM_GPU_MEMORY_BYTES:
        raise TrainingError(
            "global-memory training requires at least 45 GiB of GPU memory"
        )
    if not torch.cuda.is_bf16_supported():
        raise TrainingError("global-memory training requires native bfloat16 support")
    model = GlobalModel().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=arguments.learning_rate, weight_decay=arguments.weight_decay
    )
    best_loss = float("inf")
    journal = output / "METRICS.jsonl"
    candidate_directory = output / "candidates"
    candidate_directory.mkdir()
    candidates: list[dict[str, object]] = []
    stages = [int(value) for value in recipe["training"]["lengthCurriculumSeconds"]]
    maximum_epochs = int(recipe["training"]["globalMaximumEpochsPerCurriculumStage"])
    global_epoch = 0
    for stage in stages:
        train_dataset = CurriculumDataset(
            arguments.train_manifest.resolve(), arguments.train_cache.resolve(), stage
        )
        development_dataset = CurriculumDataset(
            arguments.development_manifest.resolve(), arguments.development_cache.resolve(), stage
        )
        generator = torch.Generator().manual_seed(seed + stage)
        train_loader = DataLoader(
            train_dataset,
            batch_size=1,
            shuffle=True,
            generator=generator,
            num_workers=arguments.workers,
            collate_fn=single_item_collate,
            persistent_workers=arguments.workers > 0,
            **({"prefetch_factor": 1} if arguments.workers > 0 else {}),
        )
        development_loader = DataLoader(
            development_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=arguments.workers,
            collate_fn=single_item_collate,
            persistent_workers=arguments.workers > 0,
            **({"prefetch_factor": 1} if arguments.workers > 0 else {}),
        )
        for stage_epoch in range(1, maximum_epochs + 1):
            global_epoch += 1
            training_metrics = run_epoch(model, train_loader, device, optimizer)
            development_metrics = run_epoch(model, development_loader, device, None)
            record = {
                "globalEpoch": global_epoch,
                "curriculumSeconds": stage,
                "stageEpoch": stage_epoch,
                "train": training_metrics,
                "development": development_metrics,
            }
            with journal.open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            checkpoint = {
                "schemaVersion": 1,
                "architectureId": recipe["architectureId"],
                "recipeSHA256": sha256(recipe_path),
                "globalEpoch": global_epoch,
                "curriculumSeconds": stage,
                "developmentLoss": development_metrics["total"],
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            atomic_save(checkpoint, output / "last.pt")
            candidate_path = candidate_directory / f"epoch-{global_epoch:03d}.pt"
            candidate_checkpoint = {
                key: value for key, value in checkpoint.items() if key != "optimizer"
            }
            atomic_save(candidate_checkpoint, candidate_path)
            candidates.append(
                {
                    "globalEpoch": global_epoch,
                    "curriculumSeconds": stage,
                    "stageEpoch": stage_epoch,
                    "developmentLoss": development_metrics["total"],
                    "path": str(candidate_path.relative_to(output)),
                    "sha256": sha256(candidate_path),
                }
            )
            if development_metrics["total"] < best_loss:
                best_loss = development_metrics["total"]
                atomic_save(candidate_checkpoint, output / "best_loss.pt")
            print(json.dumps(record, sort_keys=True), flush=True)
    evidence = {
        "schemaVersion": 1,
        "architectureId": recipe["architectureId"],
        "recipeSHA256": sha256(recipe_path),
        "bestLossCheckpointSHA256": sha256(output / "best_loss.pt"),
        "bestDevelopmentLoss": best_loss,
        "curriculumSeconds": stages,
        "candidateCount": len(candidates),
    }
    (output / "CANDIDATES.json").write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "architectureId": recipe["architectureId"],
                "recipeSHA256": sha256(recipe_path),
                "selectionMetric": "minimum-development-recording-attribution-accuracy",
                "candidates": candidates,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (output / "COMPLETE.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--development-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    arguments = parser.parse_args()
    train(arguments)


if __name__ == "__main__":
    try:
        main()
    except (TrainingError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
