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
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import pytest

from pymc.initial_point.base import InitStrategy
from pymc.sampling.run import make_request
from pymc.sampling.spec import SamplerCapabilities
from pymc.step_methods.base import Step
from pymc.step_methods.params import Param, ParamField, Signal, SignalField, SignalRef
from pymc.tuning.adaptation import Adapter
from pymc.tuning.schedule import (
    AdapterSlot,
    Iterations,
    Phase,
    PhaseProgress,
    ResolvedPhase,
    StopCondition,
    default_schedule,
    resolve_blocks,
)
from pymc.tuning.validation import (
    ScheduleError,
    check_binding,
    check_schedule,
    reject_schedule_conflicts,
)

CAPABILITIES = SamplerCapabilities(
    controls=frozenset(), progress="per_draw", streaming_output=True, live_stats=True
)


class ScaleParams(Param):
    scale: ParamField[float]
    cov: ParamField[np.ndarray]


class MoreParams(ScaleParams):
    extra: ParamField[float]


class OtherParams(Param):
    scale: ParamField[float]


class AcceptSignals(Signal):
    accept: SignalField[float]
    accepted: SignalField[np.ndarray]


class ScaleStep(Step):
    State = None
    Bundle = None
    Params = MoreParams
    Signals = AcceptSignals
    stats = {}
    requirements = None
    adaptation_settings = ("target",)
    default_tune = 7

    def __init__(self, vars=None, *, target=0.5):
        super().__init__(vars)
        self.target = target

    def default_params(self, bundle, init_result): ...
    def default_init(self): ...
    def init(self, state, bundle): ...
    def transition(self, state, bundle): ...

    def default_adapters(self):
        return (Scale(ScaleParams.scale, accept=AcceptSignals.accept),)


class _Base(Adapter):
    def read(self, signals):
        return None

    def init(self, current, init_result):
        return current

    def update(self, a, inputs, comm):
        return a

    def propose(self, a):
        return a

    def final(self, a):
        return a


class Scale(_Base, Adapter[float, float, float]):
    accept: SignalRef[Any, float]


class Cov(_Base, Adapter[np.ndarray, np.ndarray, Any]):
    draws: SignalRef[Any, np.ndarray]


T = TypeVar("T")


class Generic(_Base, Adapter[T, float, float]):
    accept: SignalRef[Any, float]


class FloatGeneric(Generic[float]):
    pass


class Diminishing(Scale):
    validity = "diminishing"


class NeedsApprox(Scale):
    @property
    def needs_approximation(self):
        return True


def test_check_binding():
    check_binding(Scale(ScaleParams.scale, accept=AcceptSignals.accept), ScaleStep)
    # References through the step's own Params class, or a class it inherits from
    check_binding(Scale(MoreParams.extra, accept=AcceptSignals.accept), ScaleStep)
    check_binding(
        Scale(MoreParams.ref_to("scale"), accept=AcceptSignals.ref_to("accept")), ScaleStep
    )
    check_binding(FloatGeneric(ScaleParams.scale, accept=AcceptSignals.accept), ScaleStep)
    check_binding(Cov(ScaleParams.cov, draws=AcceptSignals.accepted), ScaleStep)


@pytest.mark.parametrize(
    "adapter, match",
    [
        (
            Scale(OtherParams.scale, accept=AcceptSignals.accept),
            "isn't a field of the step's Params",
        ),
        (Scale(ScaleParams.cov, accept=AcceptSignals.accept), "param needs a field of type"),
        (FloatGeneric(ScaleParams.cov, accept=AcceptSignals.accept), "param needs a field of type"),
        (Cov(ScaleParams.scale, draws=AcceptSignals.accepted), "param needs a field of type"),
        (Scale(ScaleParams.scale, accept=AcceptSignals.accepted), "accept needs a field of type"),
        (Cov(ScaleParams.cov, draws=AcceptSignals.accept), "draws needs a field of type"),
    ],
)
def test_check_binding_rejects(adapter, match):
    with pytest.raises(ScheduleError, match=match):
        check_binding(adapter, ScaleStep)


def test_on_block_checks_the_binding():
    step = ScaleStep()
    adapter = Scale(ScaleParams.scale, accept=AcceptSignals.accept)
    assert adapter.on(step).block is step
    with pytest.raises(ScheduleError, match="isn't a field"):
        Scale(OtherParams.scale, accept=AcceptSignals.accept).on(step)


@dataclass(frozen=True)
class Ess(StopCondition):
    scope = "run"

    def done(self, progress, run):
        return False

    def max_iterations(self):
        return 10


@dataclass(frozen=True)
class Forever(StopCondition):
    scope = "chain"

    def done(self, progress, run):
        return False

    def max_iterations(self):
        return None


class Approximate(InitStrategy):
    provides_approximation = True  # type: ignore[assignment]

    def __call__(self, bundles, upstream, seed): ...


scale = Scale(ScaleParams.scale, accept=AcceptSignals.accept)


def check(*phases, init=None):
    check_schedule(phases, ScaleStep(), init, CAPABILITIES)


def test_check_schedule_accepts():
    check(Phase("tune", (scale,), Iterations(5)), Phase("sample", (), Iterations(5), warmup=False))
    check(
        Phase(
            "sample",
            (Diminishing(ScaleParams.scale, accept=AcceptSignals.accept),),
            Iterations(5),
            warmup=False,
        )
    )
    check(Phase("sample", (scale,), Iterations(5), warmup=False, allow_invalid_adaptation=True))
    approx = NeedsApprox(ScaleParams.scale, accept=AcceptSignals.accept)
    check(
        Phase("a", (approx,), Iterations(5)),
        Phase("b", (scale,), Iterations(5)),
        init=Approximate(),
    )


@pytest.mark.parametrize(
    "phases, init, match",
    [
        ((Phase("t", (scale.on(ScaleStep()),), Iterations(5)),), None, "has no blocks"),  # 3
        ((Phase("t", (scale, scale), Iterations(5)),), None, "two adapters for 'scale'"),  # 4
        (
            (Phase("s", (scale,), Iterations(5), warmup=False),),
            None,
            "valid only during warmup",
        ),  # 5
        ((Phase("t", (), Iterations(5) | Ess()),), None, "run-scoped"),  # 6
        (
            (
                Phase("a", (scale,), Iterations(5)),
                Phase(
                    "b",
                    (NeedsApprox(ScaleParams.scale, accept=AcceptSignals.accept),),
                    Iterations(5),
                ),
            ),
            Approximate(),
            "first phase that tunes",
        ),  # 7
        (
            (
                Phase(
                    "a",
                    (NeedsApprox(ScaleParams.scale, accept=AcceptSignals.accept),),
                    Iterations(5),
                ),
            ),
            None,
            "approximation",
        ),  # 7
        ((Phase("t", (), Forever()),), None, "unbounded"),  # 8
        (
            (Phase("t", (Scale(OtherParams.scale, accept=AcceptSignals.accept),), Iterations(5)),),
            None,
            "isn't a field",
        ),  # 1
    ],
)
def test_check_schedule_rejects(phases, init, match):
    with pytest.raises(ScheduleError, match=match):
        check(*phases, init=init)


def test_reject_schedule_conflicts():
    reject_schedule_conflicts(make_request(), ScaleStep())
    with pytest.raises(ScheduleError, match="draws, tune"):
        reject_schedule_conflicts(make_request(tune=5, draws=4), ScaleStep())
    with pytest.raises(ScheduleError, match=r"ScaleStep\(target=...\)"):
        reject_schedule_conflicts(make_request(), ScaleStep(target=0.9))


def test_default_schedule_and_resolve_blocks():
    step = ScaleStep()
    tune, sample = default_schedule(step, tune=None, draws=3)
    assert tune == Phase("tune", step.default_adapters(), Iterations(7))
    assert sample == Phase("sample", (), Iterations(3), warmup=False)
    assert default_schedule(step, tune=0, draws=3)[0].until == Iterations(0)
    resolved = resolve_blocks((tune, sample), step)
    assert resolved == (
        ResolvedPhase(tune, (AdapterSlot(None, step.default_adapters()[0]),)),
        ResolvedPhase(sample, ()),
    )
    assert resolved[0].slots[0].key == (None, "scale")
    assert PhaseProgress(0).iteration == 0
