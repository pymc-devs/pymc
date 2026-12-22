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

import numpy as np
import pytest

from pymc.bundles.base import CompiledBundle, ModelSpace, VarSpace
from pymc.step_methods.base import (
    Requirements,
    SpaceMismatchError,
    Stat,
    Step,
    StepState,
    check_space,
)
from pymc.step_methods.compound import Competence
from pymc.step_methods.params import Param, ParamField, Signal, SignalField


# The random-walk Metropolis example of the roadmap, against the M0 contracts
class RWParams(Param):
    scale: ParamField[np.ndarray]


class RWSignals(Signal):
    accept_prob: SignalField[float]


@dataclass(frozen=True)
class RWState(StepState[RWParams]):
    logp: float | None = None


class StdNormalBundle(CompiledBundle):
    def logp(self, x, cond):
        return -0.5 * float(x @ x)

    @classmethod
    def build(cls, model, vars=None, *, transform=None, compile_kwargs=None):
        return cls()

    def postprocess(self, raw):
        raise NotImplementedError

    def output_layout(self):
        raise NotImplementedError


class RandomWalk(Step[RWState, StdNormalBundle, RWParams, RWSignals]):
    State, Bundle, Params, Signals = RWState, StdNormalBundle, RWParams, RWSignals
    stats = {
        "accepted": Stat(np.bool_),
        "accept_prob": Stat(np.float64, arviz_name="acceptance_rate", monitor="mean"),
    }
    requirements = Requirements(space="any", gradient=False, values="continuous")

    def default_params(self, bundle, init_result):
        return RWParams(scale=np.ones(init_result.positions.shape[-1]))

    def default_init(self):
        raise NotImplementedError

    def default_adapters(self):
        return ()

    def init(self, state, bundle):
        return state.replace(logp=bundle.logp(state.position, state.cond))

    def transition(self, state, bundle):
        noise = state.rng.standard_normal(state.position.shape)
        proposal = state.position + state.params.scale * noise
        logp_new = bundle.logp(proposal, state.cond)
        log_alpha = min(0.0, logp_new - state.logp)
        accepted = np.log(state.rng.uniform()) < log_alpha
        new = state.replace(position=proposal, logp=logp_new) if accepted else state
        new = new.replace(iteration=state.iteration + 1)
        accept_prob = float(np.exp(log_alpha))
        return new, {"accepted": accepted, "accept_prob": accept_prob}, RWSignals(accept_prob)


def test_random_walk_example_runs():
    step = RandomWalk()
    assert step.vars is None
    assert step.default_tune == 1000
    assert RandomWalk.competence(None, has_grad=False) == Competence.INCOMPATIBLE

    bundle = StdNormalBundle()
    state = RWState.new(np.zeros(2), RWParams(scale=np.ones(2)), np.random.default_rng(0))
    assert state.logp is None and state.iteration == 0

    state = step.init(state, bundle)
    assert state.logp == 0.0
    for _ in range(5):
        state, stats, signals = step.transition(state, bundle)
    assert state.iteration == 5
    assert set(stats) == set(RandomWalk.stats)
    assert 0.0 <= signals.accept_prob <= 1.0
    assert step.structure(state) is None
    assert not step.is_finished(state)
    assert step.finalize(state, bundle) is state


def test_step_is_abstract():
    class Incomplete(Step):
        def default_params(self, bundle, init_result): ...

    with pytest.raises(TypeError, match="abstract"):
        Incomplete()


def test_state_replace_returns_a_new_state():
    state = StepState.new(np.zeros(2), RWParams(scale=np.ones(2)), np.random.default_rng(0))
    new = state.replace(iteration=3)
    assert new.iteration == 3
    assert state.iteration == 0
    assert new.position is state.position


def test_snapshot_is_independent_of_the_state():
    # The conformance kit's purity check: a transition consumes its state, a snapshot keeps it
    step, bundle = RandomWalk(), StdNormalBundle()
    state = RWState.new(np.zeros(2), RWParams(scale=np.ones(2)), np.random.default_rng(0))
    state = step.init(state, bundle)
    kept = state.snapshot()
    assert kept.rng is not state.rng
    assert kept.position is not state.position

    moved, _, _ = step.transition(state, bundle)
    replayed, _, _ = step.transition(kept.snapshot(), bundle)
    np.testing.assert_array_equal(replayed.position, moved.position)
    assert replayed.rng.random() == moved.rng.random()


def test_stat_and_requirements_defaults():
    stat = Stat(np.bool_)
    assert stat.dtype == np.dtype(bool)
    assert (stat.shape, stat.arviz_name, stat.monitor, stat.warning) == ((), None, None, False)
    assert Requirements() == Requirements(space="any", gradient=False, values="any")


def test_check_space():
    def var(name, start, *, constrained=False, discrete=False):
        dtype = np.dtype("int64" if discrete else "float64")
        return VarSpace(name, (), dtype, start, None, constrained, discrete)

    space = ModelSpace(
        (var("x", 0), var("u", 1, constrained=True), var("k", 2, discrete=True)), True
    )
    check_space(Requirements(), space)
    with pytest.raises(SpaceMismatchError, match=r"\['u'\] are bounded"):
        check_space(Requirements(space="unconstrained"), space)
    with pytest.raises(SpaceMismatchError, match=r"\['k'\] are discrete"):
        check_space(Requirements(values="continuous"), space)
    with pytest.raises(SpaceMismatchError, match="needs a gradient"):
        check_space(Requirements(gradient=True), space)
    with pytest.raises(SpaceMismatchError, match=r"\['x', 'u'\] are continuous"):
        check_space(Requirements(values="discrete"), space)
