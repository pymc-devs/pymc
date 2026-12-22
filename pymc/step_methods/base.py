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

"""The step contract: a stateless Markov transition, its state, and what it declares.

A :class:`Step` holds configuration only. Everything that changes from one iteration to the
next lives in its :class:`StepState`, and the compiled callables it needs live in its bundle,
so that ``transition(state, bundle)`` is a pure function, apart from advancing the state's RNG.

These are new contracts, separate from the legacy step methods (``BlockedStep`` and its
subclasses), which keep working unchanged.
"""

from __future__ import annotations

import copy
import dataclasses

from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Self, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt

from pymc.blocking import RaveledVars
from pymc.bundles.base import BundleT, ModelSpace
from pymc.initial_point.base import InitResult, InitStrategy
from pymc.registry import recordable, register
from pymc.step_methods.legacy.compound import Competence
from pymc.step_methods.params import Param, Signal
from pymc.tuning.adaptation import Adapter, OnBlock

if TYPE_CHECKING:
    from pytensor.graph.basic import Variable

__all__ = [
    "ParamsT",
    "Requirements",
    "SignalsT",
    "SpaceMismatchError",
    "Stat",
    "StateT",
    "Stats",
    "Step",
    "StepState",
    "check_space",
]


Stats: TypeAlias = Mapping[str, Any]  # one iteration's statistics, by name


@recordable  # run records hold the stats
@dataclass(frozen=True)
class Stat:
    """A statistic a step (or a sampler's own loop) returns for every iteration."""

    dtype: np.dtype  # anything np.dtype accepts; stored as an np.dtype
    shape: tuple[int | None, ...] = ()
    arviz_name: str | None = None  # e.g. "diverging", "tree_depth", "energy"
    monitor: Literal["last", "sum", "mean"] | None = None  # shown in progress; how to summarize it
    warning: bool = False  # e.g. divergence details, routed to the monitor's warnings

    def __init__(
        self,
        dtype: npt.DTypeLike,
        shape: tuple[int | None, ...] = (),
        arviz_name: str | None = None,
        monitor: Literal["last", "sum", "mean"] | None = None,
        warning: bool = False,
    ):
        object.__setattr__(self, "dtype", np.dtype(dtype))
        object.__setattr__(self, "shape", tuple(shape))
        object.__setattr__(self, "arviz_name", arviz_name)
        object.__setattr__(self, "monitor", monitor)
        object.__setattr__(self, "warning", warning)


@dataclass(frozen=True)
class Requirements:
    """The space a step needs its bundle to work in."""

    space: Literal["unconstrained", "any"] = "any"
    gradient: bool = False
    values: Literal["continuous", "discrete", "any"] = "any"


class SpaceMismatchError(ValueError):
    """A bundle's space doesn't meet a step's requirements."""


def check_space(requirements: Requirements, space: ModelSpace) -> None:
    """Raise if ``space`` doesn't meet ``requirements``, naming the variables at fault."""
    problems = []
    discrete = [var.name for var in space.vars if var.discrete]
    continuous = [var.name for var in space.vars if not var.discrete]
    if requirements.space == "unconstrained" and (
        constrained := [var.name for var in space.vars if var.constrained]
    ):
        problems.append(f"it needs an unconstrained space, but {constrained} are bounded")
    if requirements.values == "continuous" and discrete:
        problems.append(f"it samples continuous variables only, but {discrete} are discrete")
    if requirements.values == "discrete" and continuous:
        problems.append(f"it samples discrete variables only, but {continuous} are continuous")
    if requirements.gradient and discrete:
        problems.append(f"it needs a gradient, which the discrete variables {discrete} don't have")
    if problems:
        raise SpaceMismatchError("The step can't sample this block: " + "; ".join(problems))


ParamsT = TypeVar("ParamsT", bound=Param)
SignalsT = TypeVar("SignalsT", bound=Signal)


@dataclass(frozen=True)
class StepState(Generic[ParamsT]):
    """Everything that changes between iterations of a step.

    Authors subclass it and add fields, such as values derived from the position (the log
    density, its gradient), which :meth:`new` leaves empty and ``Step.init`` computes.

    Steps don't set ``bundle_fingerprint``: the chain loop does, once ``Step.init`` has computed
    the derived fields. A chain that goes on from a checkpoint compares it with its bundle's
    fingerprint, to detect that the model or its data changed. ``Step.transition`` must carry it
    along, so build each new state from the previous one, with ``state.replace(...)``; a state
    built from scratch loses it.
    """

    position: np.ndarray  # this step's block, raveled, in the bundle's space
    params: ParamsT  # tunable parameters; adapters write here
    rng: np.random.Generator  # one independent stream per chain
    iteration: int = 0
    cond: RaveledVars | None = None  # other blocks' values, inside a compound
    bundle_fingerprint: str | None = None  # the derived fields' bundle; the loop sets it

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        register(cls)  # states are recorded in checkpoints

    @classmethod
    def new(cls, position: np.ndarray, params: ParamsT, rng: np.random.Generator) -> Self:
        """A state that ``Step.init`` hasn't completed yet."""
        return cls(position=position, params=params, rng=rng)

    def replace(self, **changes: Any) -> Self:
        return dataclasses.replace(self, **changes)

    def snapshot(self) -> Self:
        """An independent copy, including the RNG's bit-generator state.

        ``init`` and ``transition`` consume the state they are given, so whatever keeps a state
        (a checkpoint, a consistent cut, the conformance kit's purity check) snapshots it first.
        A state with a field that can't be deep-copied overrides it.
        """
        return copy.deepcopy(self)


StateT = TypeVar("StateT", bound=StepState)


class Step(ABC, Generic[StateT, BundleT, ParamsT, SignalsT]):
    """One transition of a Markov chain: configuration plus pure functions.

    The step never knows whether it is tuning, never touches storage, monitors, processes or
    other chains, and keeps nothing computed during sampling.
    """

    # The classes the step works with. Not ClassVars: a ClassVar can't hold a type variable.
    State: type[StateT]
    Bundle: type[BundleT]
    Params: type[ParamsT]  # what adapters may tune
    Signals: type[SignalsT]  # what each iteration offers to adapters
    # Not ClassVars: a step that wraps another, such as LegacyStep, sets them per instance
    stats: Mapping[str, Stat]  # every statistic transition() returns
    requirements: Requirements
    adaptation_settings: ClassVar[tuple[str, ...]] = ()  # settings that only configure adapters
    default_tune: int = 1000  # tuning iterations when tune=None
    extendable: ClassVar[bool] = True  # a finished run can go on; False if finalize changes state

    def __init__(self, vars: Sequence[Variable] | None = None):
        # Subclasses take their configuration as typed constructor arguments
        self.vars = None if vars is None else tuple(vars)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        register(cls)  # steps are recorded by their constructor arguments

    # Setup

    @classmethod
    def competence(cls, var: Variable, has_grad: bool) -> Competence:
        """How well the step suits ``var``, for automatic step assignment."""
        return Competence.INCOMPATIBLE

    @abstractmethod
    def default_params(self, bundle: BundleT, init_result: InitResult) -> ParamsT:
        """The tunable parameters' starting values."""

    @abstractmethod
    def default_init(self) -> InitStrategy:
        """The initialization used when the user passes none."""

    @abstractmethod
    def default_adapters(self) -> tuple[Adapter | OnBlock, ...]:
        """PyMC's adapters bound to this step's own fields, for the default schedule."""

    # Sampling: pure functions of (state, bundle); they consume the state they are given

    @abstractmethod
    def init(self, state: StateT, bundle: BundleT) -> StateT:
        """Complete a state: compute the fields derived from its position. Idempotent."""

    def structure(self, state: StateT) -> Hashable | None:
        """The model's current structure, for models that change during a run."""
        return None

    @abstractmethod
    def transition(self, state: StateT, bundle: BundleT) -> tuple[StateT, Stats, SignalsT]:
        """One iteration: the new state, its statistics and its signals."""

    def is_finished(self, state: StateT) -> bool:
        """Whether the algorithm has terminated on its own."""
        return False

    def finalize(self, state: StateT, bundle: BundleT) -> StateT:
        """The state saved at the chain's end."""
        return state
