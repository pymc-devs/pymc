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

"""The canonical loop: one chain of a step, through the phases of a schedule.

``run_chain`` is a generator. Each ``next()`` runs one iteration and returns its
:class:`ControlPoint`; between two calls the chain waits, and the sampler acts on it only
there: it can stop calling (pause), checkpoint the point, close the generator (stop or cancel),
or send ``"end_phase"``.
"""

from __future__ import annotations

import dataclasses
import time

from collections.abc import Generator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, TypeVar, cast

from pymc.comm.identity import IDENTITY
from pymc.registry import recordable
from pymc.sampling.checkpoint import ChainCheckpoint
from pymc.step_methods.base import StepState
from pymc.tuning.schedule import AdapterSlot, Phase, PhaseProgress, ResolvedPhase

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pymc.bundles.base import BundleT, CompiledBundle
    from pymc.comm.base import Comm
    from pymc.initial_point.base import InitResult
    from pymc.step_methods.base import SignalsT, StateT, Stats, Step

__all__ = [
    "ControlPoint",
    "Recorder",
    "at",
    "current",
    "run_chain",
    "step_once",
    "with_params",
]


@recordable
@dataclass(frozen=True, kw_only=True)
class ControlPoint(ChainCheckpoint):
    """A step sampler's checkpoint: everything a chain needs to go on."""

    state: StepState  # the next iteration consumes it: snapshot it to keep it
    adapter_states: tuple[Any, ...] | None = None  # one per slot of the phase; None between phases

    @classmethod
    def fresh(cls, state: StepState) -> Self:
        """A chain that hasn't started yet."""
        return cls(progress=PhaseProgress(phase_idx=0), state=state, adapter_states=None)


class Recorder(Protocol):
    """What the loop sends its draws and checkpoints to: a ChainRecorder."""

    def record(self, phase: Phase, point: ControlPoint, stats: Stats) -> None: ...

    def checkpoint(self, payload: ControlPoint) -> None: ...


T = TypeVar("T")


def step_once(
    step: Step[StateT, BundleT, Any, SignalsT], state: StateT, bundle: BundleT, comm: Comm
) -> tuple[StateT, Stats, SignalsT]:
    """One transition; population steps (M6) will also receive ``comm``."""
    return step.transition(state, bundle)


def at(x: T | Sequence[T], block: int | None) -> T:
    """A block's entry in a compound's state or signals; the value itself outside a compound."""
    # Whether x holds one entry per block is known from block alone, which type checkers can't see
    if block is None:
        return cast("T", x)
    return cast("Sequence[T]", x)[block]


def current(state: StepState, slot: AdapterSlot) -> Any:
    """The current value of the hyperparameter a slot tunes."""
    return slot.adapter.param.get(at(state, slot.block).params)


def with_params(state: StepState, values: Mapping[tuple[int | None, str], Any]) -> StepState:
    """The state with those hyperparameters replaced; the state itself when there are none."""
    if not values:
        return state
    changes: dict[str, Any] = {}
    for (block, name), value in values.items():
        if block is not None:
            raise NotImplementedError("Hyperparameters of a block need a compound state (M2)")
        changes[name] = value
    return state.replace(params=dataclasses.replace(state.params, **changes))


def run_chain(
    step: Step,
    bundle: CompiledBundle,
    schedule: Sequence[ResolvedPhase],
    init_result: InitResult,
    recorder: Recorder,
    start: ControlPoint,
    comm: Comm = IDENTITY,
) -> Generator[ControlPoint, Literal["end_phase"] | None, None]:
    """Run one chain from ``start`` to the end of the schedule; see the module docstring.

    Each phase's adapters start from the current values of their hyperparameters; those that no
    earlier phase tuned also receive ``init_result``. At each phase end, the adapters' final
    values replace the hyperparameters and the loop saves a checkpoint; at the chain's end it
    saves the finalized state. A progress's ``elapsed`` counts the time spent in this function.

    ``step.init`` completes the starting state, and the loop then sets its ``bundle_fingerprint``
    to the bundle's. The next states carry it along, so each recorded point and checkpoint says
    which bundle its derived fields, such as ``logp``, were computed with.

    Raises
    ------
    ValueError
        At the first ``next()``, if the starting state carries another bundle's fingerprint: it
        comes from a chain that ran with another model or other data. ``step.init`` keeps the
        derived fields that are already set, so the chain would go on from the other model's
        ``logp``. A state without a fingerprint, such as a new one, is accepted.
    """
    if start.boundary == "end":
        return  # resuming a chain that had already ended
    if start.state.bundle_fingerprint not in (None, bundle.fingerprint):
        raise ValueError(
            "The model isn't the one the chain's starting state was computed with: its bundle's "
            "fingerprint differs"
        )
    state = step.init(start.state, bundle).replace(bundle_fingerprint=bundle.fingerprint)
    progress = start.progress
    tuned: set[tuple[int | None, str]] = set()  # hyperparameters an earlier phase tuned
    for phase_idx, resolved in enumerate(schedule):
        first = {slot.key for slot in resolved.slots} - tuned
        tuned |= first
        if phase_idx < start.progress.phase_idx or (
            phase_idx == start.progress.phase_idx and start.boundary == "phase_end"
        ):
            continue  # resuming: this phase had already ended
        if phase_idx == start.progress.phase_idx and start.adapter_states is not None:
            progress, adapter_states = start.progress, start.adapter_states  # resuming mid-phase
        else:
            progress = PhaseProgress(phase_idx)
            adapter_states = tuple(
                slot.adapter.init(current(state, slot), init_result if slot.key in first else None)
                for slot in resolved.slots
            )
        phase = resolved.phase
        command: Literal["end_phase"] | None = None
        while not (
            command == "end_phase" or phase.until.done(progress, None) or step.is_finished(state)
        ):
            started = time.perf_counter()
            state, stats, signals = step_once(step, state, bundle, comm)
            adapter_states = tuple(
                slot.adapter.update(a, slot.adapter.read(at(signals, slot.block)), comm)
                for slot, a in zip(resolved.slots, adapter_states)
            )
            state = with_params(
                state,
                {
                    slot.key: slot.adapter.propose(a)
                    for slot, a in zip(resolved.slots, adapter_states)
                },
            )
            progress = progress.advance(time.perf_counter() - started)
            point = ControlPoint(progress=progress, state=state, adapter_states=adapter_states)
            recorder.record(phase, point, stats)
            command = yield point
        # The phase ends: fix the tuned values, and save them in a checkpoint
        state = with_params(
            state,
            {slot.key: slot.adapter.final(a) for slot, a in zip(resolved.slots, adapter_states)},
        )
        recorder.checkpoint(
            ControlPoint(progress=progress, state=state, adapter_states=None, boundary="phase_end")
        )
    # The chain ends: save its final state in a last checkpoint
    recorder.checkpoint(
        ControlPoint(
            progress=progress,
            state=step.finalize(state, bundle),
            adapter_states=None,
            boundary="end",
        )
    )
