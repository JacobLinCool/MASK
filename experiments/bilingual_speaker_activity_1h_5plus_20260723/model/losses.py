"""Permutation-invariant objectives for the global-memory EEND-VC model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn


@dataclass(frozen=True)
class PITTargets:
    class_indices: torch.Tensor
    frame_mask: torch.Tensor
    reference_to_prediction: torch.Tensor


def pit_targets(
    predicted_marginals: torch.Tensor,
    reference_activity: torch.Tensor,
    reference_speaker_count: torch.Tensor,
    state_matrix: torch.Tensor,
    frame_mask: torch.Tensor,
) -> PITTargets:
    """Align reference identities to anonymous output slots using full-window evidence."""

    if predicted_marginals.shape != reference_activity.shape:
        raise ValueError("predicted and reference activity must share [batch, frames, slots]")
    batch, frame_count, capacity = predicted_marginals.shape
    if frame_mask.shape != (batch, frame_count):
        raise ValueError("frame mask must align with activity")
    mappings = torch.full(
        (batch, capacity), -1, dtype=torch.long, device=predicted_marginals.device
    )
    aligned = torch.zeros_like(reference_activity)
    detached = predicted_marginals.detach().clamp(1e-6, 1 - 1e-6)
    for batch_index in range(batch):
        count = int(reference_speaker_count[batch_index].item())
        if count < 0 or count > capacity:
            raise ValueError("reference speaker count is outside model capacity")
        if count == 0:
            continue
        valid = frame_mask[batch_index].to(dtype=detached.dtype).unsqueeze(1)
        prediction = detached[batch_index]
        reference = reference_activity[batch_index, :, :count]
        binary_cross_entropy = -(
            reference.unsqueeze(2) * prediction.unsqueeze(1).log()
            + (1 - reference.unsqueeze(2)) * (1 - prediction.unsqueeze(1)).log()
        )
        cost = (binary_cross_entropy * valid.unsqueeze(1)).sum(dim=0)
        reference_indices, prediction_indices = linear_sum_assignment(cost.cpu().numpy())
        reference_indices_tensor = torch.as_tensor(
            reference_indices, dtype=torch.long, device=aligned.device
        )
        prediction_indices_tensor = torch.as_tensor(
            prediction_indices, dtype=torch.long, device=aligned.device
        )
        mappings[batch_index, reference_indices_tensor] = prediction_indices_tensor
        aligned[batch_index, :, prediction_indices_tensor] = reference_activity[
            batch_index, :, reference_indices_tensor
        ]

    states = state_matrix.to(device=aligned.device, dtype=aligned.dtype)
    exact = torch.eq(aligned.unsqueeze(2), states.view(1, 1, states.shape[0], capacity)).all(
        dim=-1
    )
    representable = exact.any(dim=-1)
    class_indices = exact.to(dtype=torch.long).argmax(dim=-1)
    return PITTargets(class_indices, frame_mask & representable, mappings)


def categorical_activity_loss(
    logits: torch.Tensor,
    targets: PITTargets,
    boundary_transition_multiplier: float = 2.0,
) -> torch.Tensor:
    if boundary_transition_multiplier < 1:
        raise ValueError("boundary multiplier must be at least one")
    per_frame = nn.functional.cross_entropy(
        logits.transpose(1, 2), targets.class_indices, reduction="none"
    )
    boundary = torch.zeros_like(targets.frame_mask)
    boundary[:, 1:] = targets.class_indices[:, 1:] != targets.class_indices[:, :-1]
    weight = torch.where(
        boundary,
        torch.full_like(per_frame, boundary_transition_multiplier),
        torch.ones_like(per_frame),
    )
    weight = weight * targets.frame_mask.to(dtype=per_frame.dtype)
    return (per_frame * weight).sum() / weight.sum().clamp_min(1.0)


def mapped_powerset_targets(
    reference_activity: torch.Tensor,
    reference_speaker_count: torch.Tensor,
    reference_to_prediction: torch.Tensor,
    state_matrix: torch.Tensor,
    frame_mask: torch.Tensor,
) -> PITTargets:
    """Build activity targets in the identity order fixed by global association.

    Unlike a second independent PIT operation, this preserves the contract that the
    selected global-memory slot and the full-K resegmentation output denote the same
    recording-global speaker.
    """

    batch, frame_count, capacity = reference_activity.shape
    if reference_to_prediction.shape != (batch, capacity):
        raise ValueError("global identity mapping does not match activity capacity")
    if frame_mask.shape != (batch, frame_count):
        raise ValueError("frame mask must align with reference activity")
    aligned = torch.zeros_like(reference_activity)
    for batch_index in range(batch):
        count = int(reference_speaker_count[batch_index].item())
        if count < 1 or count > capacity:
            raise ValueError("reference speaker count is outside activity capacity")
        predicted_slots = reference_to_prediction[batch_index, :count]
        if (predicted_slots < 0).any() or (predicted_slots >= capacity).any():
            raise ValueError("global identity mapping is incomplete")
        if torch.unique(predicted_slots).numel() != count:
            raise ValueError("global identity mapping is not one-to-one")
        aligned[batch_index, :, predicted_slots] = reference_activity[
            batch_index, :, :count
        ]

    states = state_matrix.to(device=aligned.device, dtype=aligned.dtype)
    exact = torch.eq(
        aligned.unsqueeze(2), states.view(1, 1, states.shape[0], capacity)
    ).all(dim=-1)
    representable = exact.any(dim=-1)
    class_indices = exact.to(dtype=torch.long).argmax(dim=-1)
    return PITTargets(class_indices, frame_mask & representable, reference_to_prediction)


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Speaker embedding loss; anchors without a positive peer do not contribute."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    embeddings = nn.functional.normalize(embeddings[valid_mask], dim=-1)
    labels = labels[valid_mask]
    if embeddings.shape[0] < 2:
        return embeddings.sum() * 0
    similarity = embeddings @ embeddings.transpose(0, 1) / temperature
    identity = torch.eye(embeddings.shape[0], dtype=torch.bool, device=embeddings.device)
    positive = labels.unsqueeze(0) == labels.unsqueeze(1)
    positive = positive & ~identity
    valid_anchor = positive.any(dim=1)
    similarity = similarity.masked_fill(identity, torch.finfo(similarity.dtype).min)
    log_probability = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    positive_count = positive.sum(dim=1).clamp_min(1)
    positive_log_probability = log_probability.masked_fill(~positive, 0)
    anchor_loss = -positive_log_probability.sum(dim=1) / positive_count
    if not valid_anchor.any():
        return embeddings.sum() * 0
    return anchor_loss[valid_anchor].mean()


def association_identity_loss(
    assignment: torch.Tensor,
    reference_speaker: torch.Tensor,
    observation_mask: torch.Tensor,
    reference_speaker_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hungarian-supervised recording-global observation-to-speaker association."""

    batch, observation_count, capacity = assignment.shape
    mappings = torch.full(
        (batch, capacity), -1, dtype=torch.long, device=assignment.device
    )
    losses: list[torch.Tensor] = []
    for batch_index in range(batch):
        valid = observation_mask[batch_index]
        count = int(reference_speaker_count[batch_index].item())
        if count < 1 or count > capacity:
            raise ValueError("global reference count is outside capacity")
        labels = reference_speaker[batch_index, valid]
        probabilities = assignment[batch_index, valid].clamp_min(1e-8)
        if labels.numel() == 0:
            continue
        if (labels < 0).any() or (labels >= count).any():
            raise ValueError("valid observation has an invalid reference speaker")
        cost = torch.zeros(count, capacity, device=assignment.device)
        for speaker in range(count):
            members = labels == speaker
            cost[speaker] = -probabilities[members].log().sum(dim=0)
        reference_indices, prediction_indices = linear_sum_assignment(
            cost.detach().cpu().numpy()
        )
        reference_indices_tensor = torch.as_tensor(
            reference_indices, dtype=torch.long, device=assignment.device
        )
        prediction_indices_tensor = torch.as_tensor(
            prediction_indices, dtype=torch.long, device=assignment.device
        )
        mappings[batch_index, reference_indices_tensor] = prediction_indices_tensor
        selected = mappings[batch_index].index_select(0, labels)
        losses.append(-probabilities.gather(1, selected.unsqueeze(1)).clamp_min(1e-8).log().mean())
    if not losses:
        return assignment.sum() * 0, mappings
    return torch.stack(losses).mean(), mappings


def observation_rejection_loss(
    rejection_probability: torch.Tensor,
    observation_mask: torch.Tensor,
    reference_speaker_mask: torch.Tensor,
) -> torch.Tensor:
    """Supervise the categorical null state for spurious local observations."""

    if (
        rejection_probability.shape != observation_mask.shape
        or reference_speaker_mask.shape != observation_mask.shape
    ):
        raise ValueError("observation rejection tensors do not align")
    if not observation_mask.any():
        raise ValueError("observation rejection requires at least one observation")
    target = (~reference_speaker_mask).to(dtype=torch.float32)
    probability = rejection_probability.float().clamp(1e-6, 1 - 1e-6)
    loss = -target * probability.log() - (1 - target) * (1 - probability).log()
    weights = observation_mask.to(dtype=loss.dtype)
    return (loss * weights).sum() / weights.sum()


def cross_window_consistency_loss(
    assignment: torch.Tensor,
    reference_speaker: torch.Tensor,
    observation_mask: torch.Tensor,
) -> torch.Tensor:
    """Keep every reference identity at one recording-global slot distribution."""

    losses: list[torch.Tensor] = []
    for batch_index in range(assignment.shape[0]):
        valid = observation_mask[batch_index]
        labels = reference_speaker[batch_index, valid]
        probabilities = assignment[batch_index, valid]
        for speaker in torch.unique(labels):
            members = probabilities[labels == speaker]
            if members.shape[0] < 2:
                continue
            centroid = members.mean(dim=0, keepdim=True).detach()
            losses.append((members - centroid).square().sum(dim=-1).mean())
    if not losses:
        return assignment.sum() * 0
    return torch.stack(losses).mean()


def same_window_cannot_link_loss(
    assignment: torch.Tensor,
    observation_mask: torch.Tensor,
    window_ids: torch.Tensor,
) -> torch.Tensor:
    """Expected slot collision between distinct observations from one local window."""

    collisions: list[torch.Tensor] = []
    for batch_index in range(assignment.shape[0]):
        valid_windows = torch.unique(window_ids[batch_index, observation_mask[batch_index]])
        for window_id in valid_windows:
            members = observation_mask[batch_index] & (window_ids[batch_index] == window_id)
            group = assignment[batch_index, members]
            if group.shape[0] < 2:
                continue
            collision = group @ group.transpose(0, 1)
            pair_mask = torch.triu(
                torch.ones_like(collision, dtype=torch.bool), diagonal=1
            )
            collisions.append(collision[pair_mask].mean())
    if not collisions:
        return assignment.sum() * 0
    return torch.stack(collisions).mean()


def exemplar_compactness_loss(
    profiles: torch.Tensor, speaker_count: torch.Tensor
) -> torch.Tensor:
    centroid = nn.functional.normalize(profiles.mean(dim=2), dim=-1)
    similarity = torch.einsum("bkmd,bkd->bkm", profiles, centroid)
    active = (
        torch.arange(profiles.shape[1], device=profiles.device).unsqueeze(0)
        < speaker_count.unsqueeze(1)
    )
    return ((1 - similarity) * active.unsqueeze(-1)).sum() / (
        active.sum() * profiles.shape[2]
    ).clamp_min(1)
