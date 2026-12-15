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
import dataclasses

from dataclasses import dataclass

import pytest

from pymc.step_methods.params import Param, ParamField, Signal, SignalField, SignalRef
from pymc.tuning.adaptation import Adapter, OnBlock
from pymc.tuning.schedule import (
    AdapterSlot,
    AllOf,
    AnyOf,
    Iterations,
    Phase,
    PhaseProgress,
    StopCondition,
)


class ScaleParams(Param):
    scale: ParamField[float]


class AcceptSignals(Signal):
    accept: SignalField[float]


class KeepScale(Adapter[float, float, float]):
    accept: SignalRef[AcceptSignals, float]

    def read(self, signals):
        return self.accept.get(signals)

    def init(self, current, init_result):
        return current

    def update(self, a, inputs, comm):
        return a

    def propose(self, a):
        return a

    def final(self, a):
        return a


class ScaleBlock:
    """What OnBlock checks a binding against: a step's Params and Signals."""

    Params = ScaleParams
    Signals = AcceptSignals


def test_iterations():
    until = Iterations(3)
    assert until.scope == "chain"
    assert until.max_iterations() == 3
    assert not until.done(PhaseProgress(phase_idx=0, iteration=2), run=None)
    assert until.done(PhaseProgress(phase_idx=0, iteration=3), run=None)


@dataclass(frozen=True)
class EnoughDraws(StopCondition):
    """A run-scoped condition with no bound, like EssAtLeast."""

    scope = "run"

    def done(self, progress, run):
        return run is not None

    def max_iterations(self):
        return None


def at(iteration):
    return PhaseProgress(phase_idx=0, iteration=iteration)


def test_progress_advance_is_pure():
    progress = PhaseProgress(1, 2, 0.5)
    assert progress.advance(0.25) == PhaseProgress(1, 3, 0.75)
    assert progress == PhaseProgress(1, 2, 0.5)


def test_or_ends_at_the_first_condition_and_takes_the_smallest_bound():
    until = Iterations(5000) | EnoughDraws()
    assert isinstance(until, AnyOf)
    assert until.scope == "run"
    assert until.max_iterations() == 5000
    assert not until.done(at(10), run=None)  # inside the loop, the run-scoped part is not done
    assert until.done(at(5000), run=None)
    assert until.done(at(10), run=object())
    assert (Iterations(3) | Iterations(2)).max_iterations() == 2


def test_and_ends_when_every_condition_holds_and_takes_the_largest_bound():
    assert (Iterations(5000) & EnoughDraws()).max_iterations() is None
    until = Iterations(3) & Iterations(2)
    assert isinstance(until, AllOf)
    assert until.scope == "chain"
    assert until.max_iterations() == 3
    assert not until.done(at(2), run=None)
    assert until.done(at(3), run=None)


def test_combinations_flatten():
    a, b, c = Iterations(1), Iterations(2), EnoughDraws()
    assert a | b | c == AnyOf((a, b, c)) == a | (b | c)
    assert (a & b & c).conditions == (a, b, c)
    assert (a | b & c).conditions == (a, AllOf((b, c)))


def test_a_combination_needs_a_condition():
    with pytest.raises(ValueError, match="at least one"):
        AnyOf(())


def test_phase_defaults():
    phase = Phase("tune")
    assert phase.adapters == ()
    assert phase.until == Iterations(0)
    assert (phase.warmup, phase.record, phase.allow_invalid_adaptation) == (True, True, False)


def test_adapter_binding_and_slot_key():
    adapter = KeepScale(ScaleParams.scale, accept=AcceptSignals.accept)
    assert adapter.validity == "warmup_only"
    assert not adapter.needs_approximation
    assert adapter.read(AcceptSignals(accept=0.3)) == 0.3

    block = ScaleBlock()
    assert adapter.on(block) == OnBlock(block, adapter)
    assert AdapterSlot(block=None, adapter=adapter).key == (None, "scale")
    assert AdapterSlot(block=1, adapter=adapter).key == (1, "scale")


def test_adapter_subclasses_are_frozen_keyword_only_dataclasses():
    adapter = KeepScale(ScaleParams.scale, accept=AcceptSignals.accept)
    assert dataclasses.replace(adapter, accept=AcceptSignals.accept) == adapter
    with pytest.raises(dataclasses.FrozenInstanceError):
        adapter.accept = AcceptSignals.accept
    with pytest.raises(TypeError, match="positional"):
        KeepScale(ScaleParams.scale, AcceptSignals.accept)

    class Tighter(KeepScale):  # a subclass of a subclass works the same way
        margin: float = 0.1

    assert Tighter(ScaleParams.scale, accept=AcceptSignals.accept, margin=0.2).margin == 0.2


def test_decorating_an_adapter_raises():
    with pytest.raises(TypeError, match="__setattr__"):

        @dataclass(frozen=True)
        class Decorated(KeepScale):
            pass


def test_adapter_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        Adapter(ScaleParams.scale)
