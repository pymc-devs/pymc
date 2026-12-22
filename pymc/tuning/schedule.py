#   Copyright 2024 - present The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

"""Phases, schedules and stop conditions.

A phase is a stretch of iterations during which a set of adapters runs, until its stop
condition holds. A schedule is a sequence of phases.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from pymc.registry import recordable, register
from pymc.tuning.adaptation import Adapter, OnBlock

if TYPE_CHECKING:
    from xarray import DataTree

    from pymc.step_methods.base import Step

__all__ = [
    "AdapterSlot",
    "AllOf",
    "AnyOf",
    "Iterations",
    "Phase",
    "PhaseProgress",
    "ResolvedPhase",
    "ResolvedSchedule",
    "RunView",
    "Schedule",
    "StopCondition",
    "default_schedule",
    "resolve_blocks",
]


@recordable
@dataclass(frozen=True)
class PhaseProgress:
    """One chain's position in the schedule."""

    phase_idx: int
    iteration: int = 0  # iterations done in this phase
    elapsed: float = 0.0  # seconds spent in this phase, across resumes

    def advance(self, seconds: float) -> PhaseProgress:
        """The progress after one more iteration, which took ``seconds``.

        The loop measures the time, so a resumed chain keeps adding to the stored ``elapsed``.
        """
        return PhaseProgress(self.phase_idx, self.iteration + 1, self.elapsed + seconds)


# TODO: Implement this when writing run-scoped stop conditions
class RunView(Protocol):
    """A read-only view of the draws stored so far, for run-scoped stop conditions."""

    def to_datatree(self) -> DataTree: ...


class StopCondition(ABC):
    """When a phase ends.

    Chain-scoped conditions only need the chain's :class:`PhaseProgress`. Run-scoped ones also
    need the draws of every chain, through a :class:`RunView`; inside the loop, ``run`` is
    ``None`` and a run-scoped condition counts as not done.

    ``a | b`` ends the phase when either part holds, ``a & b`` when both do. Subclasses get the
    operators from here, as an ``InitStrategy`` gets ``>>``.
    """

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        register(cls)

    @property
    @abstractmethod
    def scope(self) -> Literal["chain", "run"]: ...

    @abstractmethod
    def done(self, progress: PhaseProgress, run: RunView | None) -> bool: ...

    @abstractmethod
    def max_iterations(self) -> int | None:
        """The bound it sets on a phase, if any."""

    def __or__(self, other: StopCondition) -> AnyOf:
        return AnyOf((self, other))

    def __and__(self, other: StopCondition) -> AllOf:
        return AllOf((self, other))


@dataclass(frozen=True)
class _Combination(StopCondition):
    conditions: tuple[StopCondition, ...]

    def __post_init__(self) -> None:
        flat: list[StopCondition] = []
        for part in self.conditions:  # (a | b) | c is a | b | c
            if isinstance(part, _Combination) and type(part) is type(self):
                flat.extend(part.conditions)
            else:
                flat.append(part)
        if not flat:
            raise ValueError(f"{type(self).__name__} needs at least one condition")
        object.__setattr__(self, "conditions", tuple(flat))

    @property
    def scope(self) -> Literal["chain", "run"]:
        return "run" if any(c.scope == "run" for c in self.conditions) else "chain"


@dataclass(frozen=True)
class AnyOf(_Combination):
    """Ends a phase when any of its conditions holds: ``a | b``.

    It is bounded if any part is, by the smallest bound, and run-scoped if any part is.
    """

    def done(self, progress: PhaseProgress, run: RunView | None) -> bool:
        return any(c.done(progress, run) for c in self.conditions)

    def max_iterations(self) -> int | None:
        bounds = [bound for c in self.conditions if (bound := c.max_iterations()) is not None]
        return min(bounds) if bounds else None


@dataclass(frozen=True)
class AllOf(_Combination):
    """Ends a phase when all its conditions hold: ``a & b``.

    It is bounded only if every part is, by the largest bound, and run-scoped if any part is.
    """

    def done(self, progress: PhaseProgress, run: RunView | None) -> bool:
        return all(c.done(progress, run) for c in self.conditions)

    def max_iterations(self) -> int | None:
        bounds = []
        for c in self.conditions:
            bound = c.max_iterations()
            if bound is None:
                return None
            bounds.append(bound)
        return max(bounds)


@dataclass(frozen=True)
class Iterations(StopCondition):
    """Ends a phase after ``n`` iterations."""

    n: int

    @property
    def scope(self) -> Literal["chain"]:
        return "chain"

    def done(self, progress: PhaseProgress, run: RunView | None) -> bool:
        return progress.iteration >= self.n

    def max_iterations(self) -> int:
        return self.n


_NO_ITERATIONS = Iterations(0)


@recordable
@dataclass(frozen=True)
class Phase:
    """A stretch of iterations with a fixed set of adapters."""

    name: str
    adapters: tuple[Adapter | OnBlock, ...] = ()  # empty → hyperparameters fixed
    until: StopCondition = _NO_ITERATIONS  # Iterations(0)
    warmup: bool = True  # draws flagged as warmup in storage
    record: bool = True  # store this phase's draws at all
    allow_invalid_adaptation: bool = False  # explicit opt-out; recorded in the output


Schedule: TypeAlias = Sequence[Phase]


@recordable
@dataclass(frozen=True)
class AdapterSlot:
    """An adapter of a resolved phase, with the position of the block it tunes."""

    block: int | None  # the position of the adapter's block in a compound step; None otherwise
    adapter: Adapter

    @property
    def key(self) -> tuple[int | None, str]:
        """The hyperparameter it tunes: block and field name."""
        return (self.block, self.adapter.param.name)


@recordable
@dataclass(frozen=True)
class ResolvedPhase:
    """A phase whose adapters are resolved to slots."""

    phase: Phase  # as written: name, until, warmup, record
    slots: tuple[AdapterSlot, ...]  # one per entry of phase.adapters, in order


ResolvedSchedule: TypeAlias = Sequence[ResolvedPhase]


def default_schedule(step: Step, tune: int | None, draws: int) -> tuple[Phase, ...]:
    """A tuning phase with the step's default adapters, then a sampling phase.

    ``tune=None`` takes the step's ``default_tune``.
    """
    tune = step.default_tune if tune is None else tune
    return (
        Phase("tune", tuple(step.default_adapters()), Iterations(tune)),
        Phase("sample", (), Iterations(draws), warmup=False),
    )


def resolve_blocks(schedule: Schedule, step: Step) -> tuple[ResolvedPhase, ...]:
    """Resolve each adapter to a slot holding its block's position.

    Without a compound step there are no blocks, so every slot's block is ``None``.
    ``check_schedule`` has already rejected adapters put on blocks.
    """
    resolved = []
    for phase in schedule:
        slots = []
        for entry in phase.adapters:
            if isinstance(entry, OnBlock):
                raise ValueError(f"{type(step).__qualname__} has no blocks to put adapters on")
            slots.append(AdapterSlot(None, entry))
        resolved.append(ResolvedPhase(phase, tuple(slots)))
    return tuple(resolved)
