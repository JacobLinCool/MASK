"""Threshold-free categorical active-speaker subset representation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence


class PowersetError(ValueError):
    pass


@dataclass(frozen=True)
class ActiveSubsetSpace:
    """Enumerate silence, singleton, and bounded-overlap speaker states.

    State zero is always silence. Remaining states are ordered first by cardinality and
    then lexicographically. The ordering is part of the checkpoint/export contract.
    """

    speaker_capacity: int
    maximum_overlap: int = 2

    def __post_init__(self) -> None:
        if self.speaker_capacity < 1:
            raise PowersetError("speaker_capacity must be positive")
        if self.maximum_overlap < 1 or self.maximum_overlap > self.speaker_capacity:
            raise PowersetError("maximum_overlap must be within speaker capacity")

    @property
    def states(self) -> tuple[tuple[int, ...], ...]:
        result: list[tuple[int, ...]] = [()]
        speakers = range(self.speaker_capacity)
        for cardinality in range(1, self.maximum_overlap + 1):
            result.extend(combinations(speakers, cardinality))
        return tuple(result)

    @property
    def class_count(self) -> int:
        return len(self.states)

    def encode(self, active_speakers: Iterable[int]) -> int:
        state = tuple(sorted(set(active_speakers)))
        if len(state) > self.maximum_overlap:
            raise PowersetError(
                f"active subset has {len(state)} speakers; capacity is {self.maximum_overlap}"
            )
        if state and (state[0] < 0 or state[-1] >= self.speaker_capacity):
            raise PowersetError("active speaker index is outside capacity")
        try:
            return self.states.index(state)
        except ValueError as error:
            raise PowersetError(f"invalid active subset: {state}") from error

    def decode(self, class_index: int) -> tuple[int, ...]:
        try:
            return self.states[class_index]
        except IndexError as error:
            raise PowersetError(f"class index outside space: {class_index}") from error

    def state_matrix(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(1 if speaker in state else 0 for speaker in range(self.speaker_capacity))
            for state in self.states
        )

    def valid_class_mask(self, speaker_count: int) -> tuple[bool, ...]:
        if speaker_count < 1 or speaker_count > self.speaker_capacity:
            raise PowersetError("speaker_count must be within speaker capacity")
        return tuple(all(speaker < speaker_count for speaker in state) for state in self.states)

    def encode_activity_rows(self, rows: Sequence[Sequence[int]]) -> tuple[int, ...]:
        if any(len(row) != self.speaker_capacity for row in rows):
            raise PowersetError("activity row width does not match speaker capacity")
        return tuple(self.encode(index for index, active in enumerate(row) if active) for row in rows)
