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

"""Adapters: one per tuned hyperparameter.

After every iteration of its phase, an adapter reads what the step reported (its signals),
updates its estimate and proposes a new value for the hyperparameter it is bound to. Adapters
are pure: their evolving state is an ``AdaptStateT`` that the loop carries and checkpoints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeVar, dataclass_transform

from pymc.initial_point.base import InitResult
from pymc.registry import recordable, register
from pymc.step_methods.params import ParamRef, Signal

if TYPE_CHECKING:
    from pymc.comm.base import Comm

    # The one cycle between the contracts: a step names its default adapters
    # (Step.default_adapters), and an adapter can be put on a step (Adapter.on, OnBlock.block).
    # step_methods.base imports this module, so this side imports Step for type checkers only.
    from pymc.step_methods.base import Step

__all__ = [
    "AdaptStateT",
    "Adapter",
    "InputsT",
    "OnBlock",
    "ValueT",
]


ValueT = TypeVar("ValueT")  # the type of the hyperparameter it tunes
InputsT = TypeVar("InputsT")  # what it reads from the signals: a value, or a named tuple of them
AdaptStateT = TypeVar("AdaptStateT")  # its evolving state


@dataclass_transform(frozen_default=True, kw_only_default=True)
@dataclass(frozen=True)
class Adapter(ABC, Generic[ValueT, InputsT, AdaptStateT]):
    """Tunes one hyperparameter from a step's signals.

    An adapter is bound when it is constructed: ``param`` is the hyperparameter it tunes, and
    each of its inputs is a ``SignalRef`` field naming the signal that feeds it. It holds
    configuration only, so one adapter can appear in several phases.

    Subclasses are frozen dataclasses whose own fields are keyword-only, so ``param`` stays the
    only positional argument. Don't decorate them with ``@dataclass``: that raises ``TypeError``.
    """

    validity: ClassVar[Literal["warmup_only", "diminishing"]] = "warmup_only"

    param: ParamRef[Any, ValueT]  # the hyperparameter it tunes; ValueT is that field's type

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        dataclass(frozen=True, kw_only=True)(cls)
        register(cls)

    @property
    def needs_approximation(self) -> bool:
        """Whether it needs ``init_result.approximation`` from initialization."""
        return False

    @abstractmethod
    def read(self, signals: Signal) -> InputsT:
        """Pick its inputs out of the step's signals."""

    @abstractmethod
    def init(self, current: ValueT, init_result: InitResult | None) -> AdaptStateT:
        """Start from the hyperparameter's current value and, in its first phase, the init result."""

    @abstractmethod
    def update(self, a: AdaptStateT, inputs: InputsT, comm: Comm) -> AdaptStateT:
        """Update the estimate after one iteration; ``comm`` pools across chains."""

    @abstractmethod
    def propose(self, a: AdaptStateT) -> ValueT:
        """The value the step uses in the next iteration."""

    @abstractmethod
    def final(self, a: AdaptStateT) -> ValueT:
        """The value the hyperparameter keeps after the phase."""

    def on(self, block: Step) -> OnBlock:
        """Put the adapter on one block of a compound step."""
        return OnBlock(block, self)


@recordable
@dataclass(frozen=True)
class OnBlock:
    """An adapter put on one block of a compound step."""

    block: Step  # one block of a compound step
    adapter: Adapter

    def __post_init__(self) -> None:
        from pymc.tuning.validation import check_binding

        # Checked here rather than with the schedule, so the error points at the line that binds
        check_binding(self.adapter, type(self.block))
