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
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from pymc.bundles.model import GradBundle
from pymc.initial_point.root import SupportPoint
from pymc.step_methods.base import Competence, Requirements, Stat, Step, StepState
from pymc.step_methods.params import Param, ParamField, Signal, SignalField
from pymc.step_methods.v7.metropolis import Metropolis, MetropolisParams, MetropolisState
from pymc.testing.conformance import (
    ConformanceError,
    check_contract,
    check_invariance,
    check_purity,
    parametrize_with_checks,
)
from pymc.testing.reference_models import REFERENCE_MODELS, for_step
from pymc.tuning.adapters import AcceptanceScale


class MALAParams(Param):
    step_size: ParamField[np.ndarray]


class MALASignals(Signal):
    accept_prob: SignalField[float]


@dataclass(frozen=True)
class MALAState(StepState[MALAParams]):
    logp: float | None = None
    grad: np.ndarray | None = None


class MALA(Step[MALAState, GradBundle, MALAParams, MALASignals]):
    """The Metropolis-adjusted Langevin algorithm: a test-only step on the gradient bundle."""

    State, Bundle, Params, Signals = MALAState, GradBundle, MALAParams, MALASignals
    stats = {"accept": Stat(np.float64, monitor="mean"), "accepted": Stat(np.bool_)}
    requirements = Requirements(space="unconstrained", gradient=True, values="continuous")

    def __init__(self, vars=None, *, step_size=0.5):
        super().__init__(vars)
        self.step_size = step_size

    @classmethod
    def competence(cls, var, has_grad):
        return Competence.COMPATIBLE if has_grad else Competence.INCOMPATIBLE

    def default_params(self, bundle, init_result):
        return MALAParams(step_size=np.array(self.step_size))

    def default_init(self):
        return SupportPoint()

    def default_adapters(self):
        return (
            AcceptanceScale(
                MALAParams.step_size, accept=MALASignals.accept_prob, target_rate=0.574
            ),
        )

    def _evaluate(self, bundle, x):
        logp, grad = bundle.logp_dlogp(x)
        return float(logp), np.array(grad, dtype=float)

    def init(self, state, bundle):
        if state.logp is not None:
            return state
        logp, grad = self._evaluate(bundle, state.position)
        return state.replace(logp=logp, grad=grad)

    def transition(self, state, bundle):
        h, x, rng = state.params.step_size, state.position, state.rng
        forward = x + 0.5 * h**2 * state.grad
        y = (forward + h * rng.standard_normal(x.shape)).astype(x.dtype)
        logp, grad = self._evaluate(bundle, y)
        backward = y + 0.5 * h**2 * grad
        log_ratio = (
            logp
            - state.logp
            + (np.sum((y - forward) ** 2) - np.sum((x - backward) ** 2)) / (2 * h**2)
        )
        log_alpha = min(0.0, float(log_ratio))
        accepted = bool(np.log(rng.uniform()) < log_alpha)
        new = state.replace(position=y, logp=logp, grad=grad) if accepted else state
        accept = float(np.exp(log_alpha))
        stats = {"accept": accept, "accepted": accepted}
        return new.replace(iteration=state.iteration + 1), stats, MALASignals(accept_prob=accept)


@parametrize_with_checks([Metropolis(), MALA()])
def test_conformance(step, check):
    check(step)


# Broken steps: each must fail the check aimed at it


class HiddenCounter(Metropolis):
    """Doubles its scaling every other call, from a counter kept on the step."""

    def transition(self, state, bundle):
        self.calls = getattr(self, "calls", 0) + 1
        params = MetropolisParams(scaling=state.params.scaling * (1 + self.calls % 2))
        return super().transition(state.replace(params=params), bundle)


SHARED_RNG = np.random.default_rng(0)


class SharedRNG(Metropolis):
    """Draws from a generator outside its state."""

    def transition(self, state, bundle):
        new, stats, signals = super().transition(state.replace(rng=SHARED_RNG), bundle)
        return new.replace(rng=state.rng), stats, signals


class WrongStatDtype(Metropolis):
    stats = {**Metropolis.stats, "accepted": Stat(np.bool_)}  # transition returns a float


@dataclass(frozen=True)
class CallbackState(MetropolisState):
    callback: Callable | None = None


class UnrecordableState(Metropolis):
    State = CallbackState


class Drifting(Metropolis):
    """Moves every draw by a constant after a correct transition."""

    def transition(self, state, bundle):
        new, stats, signals = super().transition(state, bundle)
        moved = new.replace(position=new.position + 0.2)
        return moved.replace(logp=float(bundle.logp(moved.position))), stats, signals


@pytest.mark.parametrize(
    "step, check, message",
    [
        (HiddenCounter(), check_purity, "snapshot gave different transitions"),
        (SharedRNG(), check_purity, "snapshot gave different transitions"),
        (WrongStatDtype(), check_contract, "'accepted' is float64, but is declared bool"),
        (UnrecordableState(), check_contract, "can't be recorded.*callable"),
        (Drifting(), check_invariance, "no longer follow the posterior"),
    ],
    ids=lambda x: type(x).__name__ if isinstance(x, Step) else None,
)
def test_broken_steps_fail(step, check, message):
    with pytest.raises(ConformanceError, match=message):
        check(step)


def test_steps_with_vars_are_rejected():
    import pymc as pm

    with pm.Model():
        x = pm.Normal("x")
    with pytest.raises(ConformanceError, match="without vars"):
        check_purity(Metropolis([x]))


def test_reference_models_for_a_step():
    assert [m.name for m in for_step(Metropolis())] == [m.name for m in REFERENCE_MODELS]
    assert "poisson" not in [m.name for m in for_step(MALA())]


@pytest.mark.parametrize("reference", REFERENCE_MODELS, ids=lambda m: m.name)
def test_reference_draws_match_their_moments(reference):
    draws = reference.draw(np.random.default_rng(0), 200_000)
    model = reference.build()
    assert draws.shape[1] == sum(model.initial_point()[v.name].size for v in model.value_vars)
    scale = np.sqrt(np.diag(reference.cov))
    np.testing.assert_allclose(draws.mean(0), reference.mean, atol=0.02 * scale.max())
    np.testing.assert_allclose(
        np.cov(draws.T).reshape(reference.cov.shape), reference.cov, atol=0.02 * scale.max() ** 2
    )
