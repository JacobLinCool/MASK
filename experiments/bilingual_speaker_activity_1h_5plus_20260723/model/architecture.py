"""Local EEND-VC, recording-global memory, and full-speaker resegmentation.

The only activity decision in this architecture is categorical argmax over a coherent
active-speaker subset. There is no sigmoid boundary, clustering similarity threshold,
minimum cluster duration, or transcript-derived speaker information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from scipy.optimize import linear_sum_assignment

from .conformer import ConformerEncoder
from .powerset import ActiveSubsetSpace


@dataclass(frozen=True)
class SubsetOutput:
    logits: torch.Tensor
    probabilities: torch.Tensor
    marginals: torch.Tensor
    decoded_classes: torch.Tensor


@dataclass(frozen=True)
class LocalOutput:
    frames: torch.Tensor
    subsets: SubsetOutput
    profiles: torch.Tensor
    local_count_logits: torch.Tensor
    local_count: torch.Tensor


@dataclass(frozen=True)
class GlobalMemoryOutput:
    profiles: torch.Tensor
    slots: torch.Tensor
    assignment: torch.Tensor
    count_logits: torch.Tensor
    speaker_count: torch.Tensor
    selected_count: torch.Tensor
    slot_mass: torch.Tensor
    rejection_probability: torch.Tensor


@dataclass(frozen=True)
class ResegmentationOutput:
    subsets: SubsetOutput
    state: torch.Tensor
    profiles: torch.Tensor


class WavLMFrameEncoder(nn.Module):
    """Fine-tunable WavLM layer mixture followed by a local Conformer."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        model_dimension: int = 256,
        conformer_layers: int = 6,
        attention_heads: int = 8,
        feed_forward_dimension: int = 1024,
        convolution_kernel_size: int = 31,
        dropout: float = 0.1,
        expected_hidden_size: int = 768,
        expected_hidden_state_count: int = 13,
    ) -> None:
        super().__init__()
        if not revision:
            raise ValueError("WavLM must be loaded from a resolved immutable revision")
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(model_id, revision=revision)
        hidden_size = int(self.backbone.config.hidden_size)
        hidden_layers = int(self.backbone.config.num_hidden_layers) + 1
        if hidden_size != expected_hidden_size or hidden_layers != expected_hidden_state_count:
            raise ValueError(
                "unexpected WavLM structure: "
                f"hidden_size={hidden_size}, hidden_states={hidden_layers}"
            )
        self.layer_weights = nn.Parameter(torch.zeros(hidden_layers))
        self.projection = nn.Linear(hidden_size, model_dimension)
        self.normalization = nn.LayerNorm(model_dimension)
        self.encoder = ConformerEncoder(
            dimension=model_dimension,
            hidden_dimension=feed_forward_dimension,
            attention_heads=attention_heads,
            layer_count=conformer_layers,
            convolution_kernel_size=convolution_kernel_size,
            dropout=dropout,
        )
        self.conv_kernel = tuple(int(value) for value in self.backbone.config.conv_kernel)
        self.conv_stride = tuple(int(value) for value in self.backbone.config.conv_stride)

    def feature_lengths(self, sample_lengths: torch.Tensor) -> torch.Tensor:
        lengths = sample_lengths
        for kernel, stride in zip(self.conv_kernel, self.conv_stride, strict=True):
            lengths = torch.div(lengths - kernel, stride, rounding_mode="floor") + 1
        return lengths.clamp_min(0)

    def forward(
        self, audio: torch.Tensor, sample_lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if audio.ndim != 2:
            raise ValueError("audio must have shape [batch, samples]")
        outputs = self.backbone(audio, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None or len(hidden_states) != self.layer_weights.numel():
            raise RuntimeError("WavLM did not return the frozen hidden-state contract")
        stacked = torch.stack(hidden_states, dim=-1)
        weights = self.layer_weights.softmax(dim=0)
        frames = torch.einsum("btdl,l->btd", stacked, weights)
        frames = self.normalization(self.projection(frames))

        padding_mask = None
        if sample_lengths is not None:
            lengths = self.feature_lengths(sample_lengths)
            indices = torch.arange(frames.shape[1], device=frames.device)
            padding_mask = indices.unsqueeze(0) >= lengths.unsqueeze(1)
        frames = self.encoder(frames, padding_mask)
        return frames, padding_mask


class CategoricalSubsetHead(nn.Module):
    """One normalized distribution over silence, singleton, and overlap states."""

    def __init__(self, dimension: int, speaker_capacity: int, maximum_overlap: int = 2) -> None:
        super().__init__()
        if maximum_overlap != 2:
            raise ValueError("this implementation currently requires maximum_overlap=2")
        self.space = ActiveSubsetSpace(speaker_capacity, maximum_overlap)
        self.speaker_capacity = speaker_capacity
        self.none = nn.Linear(dimension, 1)
        self.singleton = nn.Linear(dimension, 1)
        self.pair_projection = nn.Linear(dimension, dimension, bias=False)
        self.pair_output = nn.Linear(dimension, 1)
        pair_indices = [state for state in self.space.states if len(state) == 2]
        self.register_buffer(
            "pair_indices", torch.tensor(pair_indices, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "state_matrix",
            torch.tensor(self.space.state_matrix(), dtype=torch.float32),
            persistent=True,
        )
        required_count = [0 if not state else max(state) + 1 for state in self.space.states]
        self.register_buffer(
            "required_speaker_count",
            torch.tensor(required_count, dtype=torch.long),
            persistent=True,
        )

    def forward(
        self,
        frame_context: torch.Tensor,
        speaker_tokens: torch.Tensor,
        speaker_count: torch.Tensor | None = None,
    ) -> SubsetOutput:
        if speaker_tokens.ndim != 4:
            raise ValueError("speaker_tokens must have shape [batch, frames, speakers, dimension]")
        if speaker_tokens.shape[2] != self.speaker_capacity:
            raise ValueError("speaker token count does not match head capacity")
        none = self.none(frame_context)
        singleton = self.singleton(speaker_tokens).squeeze(-1)
        projected = self.pair_projection(speaker_tokens)
        left = projected.index_select(2, self.pair_indices[:, 0])
        right = projected.index_select(2, self.pair_indices[:, 1])
        pair = self.pair_output(torch.nn.functional.gelu(left + right)).squeeze(-1)
        logits = torch.cat((none, singleton, pair), dim=-1)

        if speaker_count is not None:
            if speaker_count.shape != (speaker_tokens.shape[0],):
                raise ValueError("speaker_count must have shape [batch]")
            valid = self.required_speaker_count.unsqueeze(0) <= speaker_count.unsqueeze(1)
            logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)

        probabilities = logits.softmax(dim=-1)
        state_matrix = self.state_matrix.to(dtype=probabilities.dtype)
        marginals = torch.einsum("bts,sk->btk", probabilities, state_matrix)
        return SubsetOutput(
            logits=logits,
            probabilities=probabilities,
            marginals=marginals,
            decoded_classes=logits.argmax(dim=-1),
        )


class SpeakerAxisEncoder(nn.Module):
    """Permutation-equivariant interaction across the complete speaker set."""

    def __init__(
        self,
        dimension: int,
        attention_heads: int,
        layer_count: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=attention_heads,
            dim_feedforward=dimension * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layer_count)
        self.output_norm = nn.LayerNorm(dimension)

    def forward(
        self, tokens: torch.Tensor, speaker_count: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch, frames, speakers, dimension = tokens.shape
        flattened = tokens.reshape(batch * frames, speakers, dimension)
        padding_mask = None
        if speaker_count is not None:
            indices = torch.arange(speakers, device=tokens.device)
            mask = indices.unsqueeze(0) >= speaker_count.unsqueeze(1)
            padding_mask = mask.repeat_interleave(frames, dim=0)
        encoded = self.encoder(flattened, src_key_padding_mask=padding_mask)
        return self.output_norm(encoded).reshape(batch, frames, speakers, dimension)


class LocalPowersetEEND(nn.Module):
    """Anonymous local speaker proposals with categorical count and activity."""

    def __init__(
        self,
        dimension: int = 256,
        speaker_capacity: int = 10,
        attention_heads: int = 8,
        speaker_axis_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dimension = dimension
        self.speaker_capacity = speaker_capacity
        self.slot_queries = nn.Parameter(torch.randn(speaker_capacity, dimension) / math.sqrt(dimension))
        self.profile_attention = nn.MultiheadAttention(
            dimension, attention_heads, dropout=dropout, batch_first=True
        )
        self.frame_projection = nn.Linear(dimension, dimension)
        self.profile_projection = nn.Linear(dimension, dimension)
        self.speaker_encoder = SpeakerAxisEncoder(
            dimension, attention_heads, speaker_axis_layers, dropout
        )
        self.subset_head = CategoricalSubsetHead(dimension, speaker_capacity)
        self.count_hypothesis_embedding = nn.Parameter(
            torch.randn(speaker_capacity + 1, dimension) / math.sqrt(dimension)
        )
        self.count_evidence = nn.Sequential(
            nn.LayerNorm(dimension * 3 + speaker_capacity),
            nn.Linear(dimension * 3 + speaker_capacity, dimension),
            nn.GELU(),
            nn.Linear(dimension, 1),
        )
        self.profile_projection_out = nn.Sequential(
            nn.LayerNorm(dimension), nn.Linear(dimension, dimension)
        )

    def forward(
        self, frames: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> LocalOutput:
        batch, _, _ = frames.shape
        queries = self.slot_queries.unsqueeze(0).expand(batch, -1, -1)
        profiles, _ = self.profile_attention(
            queries,
            frames,
            frames,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        tokens = self.frame_projection(frames).unsqueeze(2) + self.profile_projection(
            profiles
        ).unsqueeze(1)
        tokens = self.speaker_encoder(tokens)
        subsets = self.subset_head(frames, tokens)

        valid = (
            torch.ones(frames.shape[:2], dtype=frames.dtype, device=frames.device)
            if padding_mask is None
            else (~padding_mask).to(dtype=frames.dtype)
        )
        denominator = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = torch.einsum("bt,btd->bd", valid, frames) / denominator
        masked = frames.masked_fill(~valid.bool().unsqueeze(-1), torch.finfo(frames.dtype).min)
        maximum = masked.max(dim=1).values
        activity = subsets.marginals * valid.unsqueeze(-1)
        normalized_activity_mass = (activity.sum(dim=1) / denominator).sort(
            dim=-1, descending=True
        ).values
        count_features = torch.cat(
            (
                mean.unsqueeze(1).expand(-1, self.speaker_capacity + 1, -1),
                maximum.unsqueeze(1).expand(-1, self.speaker_capacity + 1, -1),
                self.count_hypothesis_embedding.unsqueeze(0).expand(batch, -1, -1),
                normalized_activity_mass.unsqueeze(1).expand(
                    -1, self.speaker_capacity + 1, -1
                ),
            ),
            dim=-1,
        )
        count_logits = self.count_evidence(count_features).squeeze(-1)
        local_count = count_logits.argmax(dim=-1)

        mass = activity.sum(dim=1).clamp_min(torch.finfo(frames.dtype).eps)
        pooled = torch.einsum("btk,btd->bkd", activity, frames) / mass.unsqueeze(-1)
        profiles = nn.functional.normalize(
            self.profile_projection_out(pooled + profiles), dim=-1
        )
        return LocalOutput(frames, subsets, profiles, count_logits, local_count)


def grouped_sinkhorn(
    logits: torch.Tensor,
    rejection_logits: torch.Tensor,
    observation_mask: torch.Tensor,
    window_ids: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft speaker-or-null assignment with per-window speaker capacity.

    The null state absorbs false local tracks and has unlimited capacity.  Real speaker
    columns are repeatedly projected to mass at most one within each local window.
    Exact constrained assignment replaces this relaxation during evaluation.
    """

    if logits.ndim != 3:
        raise ValueError("association logits must have shape [batch, observations, slots]")
    if rejection_logits.shape != logits.shape[:2]:
        raise ValueError("rejection logits must align with association observations")
    batch_outputs: list[torch.Tensor] = []
    batch_rejections: list[torch.Tensor] = []
    for batch_index in range(logits.shape[0]):
        valid_indices = torch.nonzero(observation_mask[batch_index], as_tuple=False).squeeze(1)
        if valid_indices.numel() == 0:
            raise ValueError("every recording must contain at least one local observation")
        valid_windows = window_ids[batch_index].index_select(0, valid_indices)
        valid_logits = logits[batch_index].index_select(0, valid_indices)
        valid_rejection_logits = rejection_logits[batch_index].index_select(
            0, valid_indices
        )
        index_parts: list[torch.Tensor] = []
        value_parts: list[torch.Tensor] = []
        rejection_parts: list[torch.Tensor] = []
        for window_id in torch.unique(valid_windows, sorted=True):
            group_positions = torch.nonzero(valid_windows == window_id, as_tuple=False).squeeze(1)
            group = torch.cat(
                (
                    valid_logits.index_select(0, group_positions),
                    valid_rejection_logits.index_select(0, group_positions).unsqueeze(1),
                ),
                dim=1,
            ).softmax(dim=-1)
            for _ in range(iterations):
                group = group / group.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                speaker = group[:, :-1]
                column_mass = speaker.sum(dim=0, keepdim=True)
                speaker = speaker / column_mass.clamp_min(1.0)
                group = torch.cat((speaker, group[:, -1:]), dim=1)
            group = group / group.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            index_parts.append(valid_indices.index_select(0, group_positions))
            value_parts.append(group[:, :-1])
            rejection_parts.append(group[:, -1])
        indices = torch.cat(index_parts, dim=0)
        values = torch.cat(value_parts, dim=0)
        rejections = torch.cat(rejection_parts, dim=0)
        batch_outputs.append(
            torch.index_copy(torch.zeros_like(logits[batch_index]), 0, indices, values)
        )
        batch_rejections.append(
            torch.index_copy(
                torch.zeros_like(rejection_logits[batch_index]),
                0,
                indices,
                rejections,
            )
        )
    return torch.stack(batch_outputs, dim=0), torch.stack(batch_rejections, dim=0)


def exact_grouped_assignment(
    logits: torch.Tensor,
    rejection_logits: torch.Tensor,
    observation_mask: torch.Tensor,
    window_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve the exact per-window speaker-or-null assignment used at inference.

    Each real speaker column can be selected at most once in a local window.  Every
    observation also receives a private null column, so any number of spurious local
    tracks can be rejected without a score threshold.
    """

    if logits.ndim != 3 or rejection_logits.shape != logits.shape[:2]:
        raise ValueError("invalid exact-assignment tensors")
    assignments = torch.zeros_like(logits)
    rejections = torch.zeros_like(rejection_logits)
    speaker_count = logits.shape[2]
    for batch_index in range(logits.shape[0]):
        valid_windows = torch.unique(
            window_ids[batch_index, observation_mask[batch_index]], sorted=True
        )
        for window_id in valid_windows:
            members = observation_mask[batch_index] & (
                window_ids[batch_index] == window_id
            )
            indices = torch.nonzero(members, as_tuple=False).squeeze(1)
            group_logits = logits[batch_index].index_select(0, indices)
            group_rejection = rejection_logits[batch_index].index_select(0, indices)
            private_null = group_rejection.unsqueeze(1).expand(-1, indices.numel())
            score = torch.cat((group_logits, private_null), dim=1)
            rows, columns = linear_sum_assignment(
                score.detach().float().cpu().numpy(), maximize=True
            )
            row_tensor = torch.as_tensor(rows, device=logits.device, dtype=torch.long)
            column_tensor = torch.as_tensor(
                columns, device=logits.device, dtype=torch.long
            )
            observation_indices = indices.index_select(0, row_tensor)
            speaker_rows = column_tensor < speaker_count
            if speaker_rows.any():
                assignments[
                    batch_index,
                    observation_indices[speaker_rows],
                    column_tensor[speaker_rows],
                ] = 1
            if (~speaker_rows).any():
                rejections[batch_index, observation_indices[~speaker_rows]] = 1
    return assignments, rejections


class GlobalSpeakerMemory(nn.Module):
    """All-K recording-global identity hypotheses with categorical model selection.

    A fixed-capacity slot bank followed by an unrelated count classifier can split or
    merge identities without making the count decision pay for that inconsistency.
    This module instead solves a complete constrained association problem for every
    K in ``1..speaker_capacity``.  Count logits are model-evidence scores derived
    from each hypothesis' assignment geometry; categorical argmax selects one whole
    hypothesis.  No similarity threshold or post-hoc cluster cutting is involved.
    """

    def __init__(
        self,
        dimension: int = 256,
        speaker_capacity: int = 10,
        exemplars_per_speaker: int = 4,
        slot_iterations: int = 5,
        sinkhorn_iterations: int = 8,
    ) -> None:
        super().__init__()
        self.dimension = dimension
        self.speaker_capacity = speaker_capacity
        self.exemplars_per_speaker = exemplars_per_speaker
        self.slot_iterations = slot_iterations
        self.sinkhorn_iterations = sinkhorn_iterations
        self.observation_projection = nn.Sequential(
            nn.LayerNorm(dimension), nn.Linear(dimension, dimension), nn.GELU()
        )
        self.hypothesis_slots = nn.Parameter(
            torch.randn(speaker_capacity, speaker_capacity, dimension)
            / math.sqrt(dimension)
        )
        self.association_logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.slot_update = nn.GRUCell(dimension, dimension)
        self.slot_normalization = nn.LayerNorm(dimension)
        self.exemplar_offsets = nn.Parameter(
            torch.randn(exemplars_per_speaker, dimension) / math.sqrt(dimension)
        )
        self.count_hypothesis_embedding = nn.Parameter(
            torch.randn(speaker_capacity, dimension) / math.sqrt(dimension)
        )
        self.rejection_evidence = nn.Sequential(
            nn.LayerNorm(dimension * 2),
            nn.Linear(dimension * 2, dimension),
            nn.GELU(),
            nn.Linear(dimension, 1),
        )
        self.count_evidence = nn.Sequential(
            nn.LayerNorm(dimension * 4 + 5),
            nn.Linear(dimension * 4 + 5, dimension),
            nn.GELU(),
            nn.Linear(dimension, 1),
        )

    def forward(
        self,
        observations: torch.Tensor,
        observation_mask: torch.Tensor,
        window_ids: torch.Tensor,
        selection_count: torch.Tensor | None = None,
    ) -> GlobalMemoryOutput:
        if observations.ndim != 3 or observation_mask.shape != observations.shape[:2]:
            raise ValueError("invalid observation tensor or mask")
        if window_ids.shape != observation_mask.shape:
            raise ValueError("window_ids must align with observations")
        values = self.observation_projection(observations)
        valid = observation_mask.to(dtype=values.dtype)
        denominator = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = torch.einsum("bn,bnd->bd", valid, values) / denominator
        centered = (values - pooled.unsqueeze(1)) * valid.unsqueeze(-1)
        deviation = torch.sqrt(
            torch.einsum("bn,bnd->bd", valid, centered.square()) / denominator + 1e-6
        )
        normalized_values = nn.functional.normalize(values, dim=-1)
        hypothesis_assignments: list[torch.Tensor] = []
        hypothesis_slots: list[torch.Tensor] = []
        hypothesis_masses: list[torch.Tensor] = []
        hypothesis_rejections: list[torch.Tensor] = []
        hypothesis_ordered_logits: list[torch.Tensor] = []
        hypothesis_rejection_logits: list[torch.Tensor] = []
        count_evidence: list[torch.Tensor] = []
        valid_observation_count = valid.sum(dim=1).clamp_min(1.0)
        scale = self.association_logit_scale.exp().clamp(max=100.0)

        for hypothesis_index in range(self.speaker_capacity):
            count = hypothesis_index + 1
            slots = (
                self.hypothesis_slots[hypothesis_index, :count]
                .unsqueeze(0)
                .expand(values.shape[0], -1, -1)
                + pooled.unsqueeze(1)
            )
            assignment = torch.empty(0, device=values.device)
            rejection = torch.empty(0, device=values.device)
            hypothesis_embedding = self.count_hypothesis_embedding[
                hypothesis_index
            ].unsqueeze(0).expand(values.shape[0], -1)
            rejection_logits = self.rejection_evidence(
                torch.cat(
                    (
                        values,
                        hypothesis_embedding.unsqueeze(1).expand(
                            -1, values.shape[1], -1
                        ),
                    ),
                    dim=-1,
                )
            ).squeeze(-1)
            for _ in range(self.slot_iterations):
                logits = torch.einsum(
                    "bnd,bkd->bnk",
                    normalized_values,
                    nn.functional.normalize(slots, dim=-1),
                ) * scale
                assignment, rejection = grouped_sinkhorn(
                    logits,
                    rejection_logits,
                    observation_mask,
                    window_ids,
                    self.sinkhorn_iterations,
                )
                slot_denominator = assignment.sum(dim=1).clamp_min(1e-8)
                updates = torch.einsum("bnk,bnd->bkd", assignment, values)
                updates = updates / slot_denominator.unsqueeze(-1)
                slots = self.slot_update(
                    updates.reshape(-1, self.dimension),
                    slots.reshape(-1, self.dimension),
                ).reshape_as(slots)
                slots = self.slot_normalization(slots)

            slot_mass = assignment.sum(dim=1)
            order = slot_mass.argsort(dim=-1, descending=True)
            slots = torch.gather(
                slots, 1, order.unsqueeze(-1).expand(-1, -1, self.dimension)
            )
            slot_mass = torch.gather(slot_mass, 1, order)
            assignment = torch.gather(
                assignment,
                2,
                order.unsqueeze(1).expand(-1, assignment.shape[1], -1),
            )
            ordered_logits = torch.gather(
                logits,
                2,
                order.unsqueeze(1).expand(-1, logits.shape[1], -1),
            )

            similarities = torch.einsum(
                "bnd,bkd->bnk",
                normalized_values,
                nn.functional.normalize(slots, dim=-1),
            )
            expected_similarity = (
                (assignment * similarities).sum(dim=(1, 2))
                / valid_observation_count
            )
            assignment_entropy = -(
                assignment.clamp_min(1e-8).log() * assignment
            ).sum(dim=(1, 2)) / valid_observation_count
            mass_fraction = slot_mass / valid_observation_count.unsqueeze(1)
            mass_dispersion = mass_fraction.std(dim=1, unbiased=False)
            minimum_mass = mass_fraction.min(dim=1).values
            rejection_fraction = (
                (rejection * valid).sum(dim=1) / valid_observation_count
            )
            scalar_evidence = torch.stack(
                (
                    expected_similarity,
                    assignment_entropy,
                    mass_dispersion,
                    minimum_mass,
                    rejection_fraction,
                ),
                dim=1,
            )
            evidence_features = torch.cat(
                (
                    pooled,
                    deviation,
                    slots.mean(dim=1),
                    hypothesis_embedding,
                    scalar_evidence,
                ),
                dim=1,
            )
            count_evidence.append(self.count_evidence(evidence_features))

            assignment_padding = self.speaker_capacity - count
            hypothesis_assignments.append(
                nn.functional.pad(assignment, (0, assignment_padding))
            )
            hypothesis_slots.append(
                nn.functional.pad(slots, (0, 0, 0, assignment_padding))
            )
            hypothesis_masses.append(
                nn.functional.pad(slot_mass, (0, assignment_padding))
            )
            hypothesis_rejections.append(rejection)
            hypothesis_ordered_logits.append(
                nn.functional.pad(
                    ordered_logits,
                    (0, assignment_padding),
                    value=torch.finfo(ordered_logits.dtype).min,
                )
            )
            hypothesis_rejection_logits.append(rejection_logits)

        count_logits = torch.cat(count_evidence, dim=1)
        speaker_count = count_logits.argmax(dim=-1) + 1

        selected_count = speaker_count if selection_count is None else selection_count
        if selected_count.shape != (values.shape[0],):
            raise ValueError("selection_count must have shape [batch]")
        if ((selected_count < 1) | (selected_count > self.speaker_capacity)).any():
            raise ValueError("selection_count is outside speaker capacity")
        hypothesis_index = selected_count - 1
        all_assignments = torch.stack(hypothesis_assignments, dim=1)
        all_slots = torch.stack(hypothesis_slots, dim=1)
        all_masses = torch.stack(hypothesis_masses, dim=1)
        all_rejections = torch.stack(hypothesis_rejections, dim=1)
        all_ordered_logits = torch.stack(hypothesis_ordered_logits, dim=1)
        all_rejection_logits = torch.stack(hypothesis_rejection_logits, dim=1)
        batch_indices = torch.arange(values.shape[0], device=values.device)
        assignment = all_assignments[batch_indices, hypothesis_index]
        slots = all_slots[batch_indices, hypothesis_index]
        slot_mass = all_masses[batch_indices, hypothesis_index]
        rejection_probability = all_rejections[batch_indices, hypothesis_index]
        if not self.training:
            assignment, rejection_probability = exact_grouped_assignment(
                all_ordered_logits[batch_indices, hypothesis_index],
                all_rejection_logits[batch_indices, hypothesis_index],
                observation_mask,
                window_ids,
            )

        queries = slots.unsqueeze(2) + self.exemplar_offsets.view(
            1, 1, self.exemplars_per_speaker, self.dimension
        )
        exemplar_logits = torch.einsum(
            "bkmd,bnd->bkmn", nn.functional.normalize(queries, dim=-1),
            nn.functional.normalize(values, dim=-1)
        )
        association_log = assignment.transpose(1, 2).clamp_min(1e-8).log().unsqueeze(2)
        exemplar_logits = exemplar_logits + association_log
        exemplar_logits = exemplar_logits.masked_fill(
            ~observation_mask[:, None, None, :], torch.finfo(exemplar_logits.dtype).min
        )
        exemplar_weights = exemplar_logits.softmax(dim=-1)
        profiles = torch.einsum("bkmn,bnd->bkmd", exemplar_weights, values)
        profiles = nn.functional.normalize(profiles + queries, dim=-1)
        return GlobalMemoryOutput(
            profiles=profiles,
            slots=slots,
            assignment=assignment,
            count_logits=count_logits,
            speaker_count=speaker_count,
            selected_count=selected_count,
            slot_mass=slot_mass,
            rejection_probability=rejection_probability,
        )


class FullSpeakerResegmenter(nn.Module):
    """Joint K-speaker decoder with fixed posterior-based profile refinement."""

    def __init__(
        self,
        dimension: int = 256,
        speaker_capacity: int = 10,
        exemplars_per_speaker: int = 4,
        attention_heads: int = 8,
        speaker_axis_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dimension = dimension
        self.speaker_capacity = speaker_capacity
        self.exemplars_per_speaker = exemplars_per_speaker
        self.frame_projection = nn.Linear(dimension, dimension)
        self.profile_projection = nn.Linear(dimension, dimension)
        self.state_projection = nn.Linear(dimension, dimension, bias=False)
        self.speaker_encoder = SpeakerAxisEncoder(
            dimension, attention_heads, speaker_axis_layers, dropout
        )
        self.subset_head = CategoricalSubsetHead(dimension, speaker_capacity)
        self.state_update = nn.GRUCell(dimension, dimension)
        self.exemplar_assignment = nn.Linear(dimension, exemplars_per_speaker)
        self.profile_normalization = nn.LayerNorm(dimension)

    def forward(
        self,
        frames: torch.Tensor,
        profiles: torch.Tensor,
        speaker_count: torch.Tensor,
        state: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        update_profiles: bool = True,
    ) -> ResegmentationOutput:
        batch, frame_count, dimension = frames.shape
        if profiles.shape != (
            batch,
            self.speaker_capacity,
            self.exemplars_per_speaker,
            dimension,
        ):
            raise ValueError("profiles do not match resegmentation capacity")
        if state is None:
            state = torch.zeros(
                batch, self.speaker_capacity, dimension, device=frames.device, dtype=frames.dtype
            )
        similarities = torch.einsum(
            "btd,bkmd->btkm", nn.functional.normalize(frames, dim=-1), profiles
        )
        exemplar_weights = similarities.softmax(dim=-1)
        profile_context = torch.einsum("btkm,bkmd->btkd", exemplar_weights, profiles)
        tokens = (
            self.frame_projection(frames).unsqueeze(2)
            + self.profile_projection(profile_context)
            + self.state_projection(state).unsqueeze(1)
        )
        tokens = self.speaker_encoder(tokens, speaker_count)
        subsets = self.subset_head(frames, tokens, speaker_count)

        valid_frames = (
            torch.ones((batch, frame_count), device=frames.device, dtype=frames.dtype)
            if padding_mask is None
            else (~padding_mask).to(dtype=frames.dtype)
        )
        activity = subsets.marginals * valid_frames.unsqueeze(-1)
        activity_mass = activity.sum(dim=1).clamp_min(1e-8)
        state_input = torch.einsum("btk,btkd->bkd", activity, tokens)
        state_input = state_input / activity_mass.unsqueeze(-1)
        new_state = self.state_update(
            state_input.reshape(-1, dimension), state.reshape(-1, dimension)
        ).reshape_as(state)

        new_profiles = profiles
        if update_profiles:
            new_profiles = self.update_profiles(frames, activity, profiles)
        return ResegmentationOutput(subsets, new_state, new_profiles)

    def update_profiles(
        self,
        frames: torch.Tensor,
        activity: torch.Tensor,
        profiles: torch.Tensor,
    ) -> torch.Tensor:
        pooled, mass = self.profile_statistics(frames, activity)
        return self.update_profiles_from_statistics(profiles, pooled, mass)

    def profile_statistics(
        self,
        frames: torch.Tensor,
        activity: torch.Tensor,
        frame_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if activity.shape != frames.shape[:2] + (self.speaker_capacity,):
            raise ValueError("activity does not align with frames and speaker capacity")
        if frame_weights is not None and frame_weights.shape != frames.shape[:2]:
            raise ValueError("frame weights must align with profile-update frames")
        exemplar_logits = self.exemplar_assignment(frames)
        exemplar_weights = exemplar_logits.softmax(dim=-1)
        weights = torch.einsum("btk,btm->bktm", activity, exemplar_weights)
        if frame_weights is not None:
            weights = weights * frame_weights[:, None, :, None]
        mass = weights.sum(dim=2)
        pooled = torch.einsum("bktm,btd->bkmd", weights, frames)
        return pooled, mass

    def update_profiles_from_statistics(
        self,
        profiles: torch.Tensor,
        pooled_sum: torch.Tensor,
        mass: torch.Tensor,
    ) -> torch.Tensor:
        if pooled_sum.shape != profiles.shape or mass.shape != profiles.shape[:-1]:
            raise ValueError("profile statistics do not match profile tensors")
        pooled = pooled_sum / mass.clamp_min(1e-8).unsqueeze(-1)
        has_evidence = mass > torch.finfo(mass.dtype).eps
        updated = self.profile_normalization(profiles + pooled)
        updated = torch.where(has_evidence.unsqueeze(-1), updated, profiles)
        return nn.functional.normalize(updated, dim=-1)

    def fixed_two_pass(
        self,
        frames: torch.Tensor,
        profiles: torch.Tensor,
        speaker_count: torch.Tensor,
        state: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[ResegmentationOutput, ResegmentationOutput]:
        first = self(
            frames, profiles, speaker_count, state, padding_mask, update_profiles=True
        )
        second = self(
            frames,
            first.profiles,
            speaker_count,
            state,
            padding_mask,
            update_profiles=False,
        )
        return first, second


class GlobalMemoryEENDVC(nn.Module):
    """Complete trainable model; long-recording orchestration lives in the runner."""

    def __init__(
        self,
        wavlm_model_id: str,
        wavlm_revision: str,
        dimension: int = 256,
        speaker_capacity: int = 10,
        exemplars_per_speaker: int = 4,
    ) -> None:
        super().__init__()
        self.frame_encoder = WavLMFrameEncoder(
            wavlm_model_id, wavlm_revision, model_dimension=dimension
        )
        self.local = LocalPowersetEEND(
            dimension=dimension, speaker_capacity=speaker_capacity
        )
        self.global_memory = GlobalSpeakerMemory(
            dimension=dimension,
            speaker_capacity=speaker_capacity,
            exemplars_per_speaker=exemplars_per_speaker,
        )
        self.resegmenter = FullSpeakerResegmenter(
            dimension=dimension,
            speaker_capacity=speaker_capacity,
            exemplars_per_speaker=exemplars_per_speaker,
        )

    def encode_audio(
        self, audio: torch.Tensor, sample_lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.frame_encoder(audio, sample_lengths)

    def local_audio(
        self, audio: torch.Tensor, sample_lengths: torch.Tensor | None = None
    ) -> LocalOutput:
        frames, padding_mask = self.encode_audio(audio, sample_lengths)
        return self.local(frames, padding_mask)
