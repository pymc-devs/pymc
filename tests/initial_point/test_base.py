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
import numpy as np
import pytest

from pymc.initial_point.base import InitialDistribution, InitPipeline, InitStrategy, upstream_seed


class PointMass(InitialDistribution):
    def __init__(self, value, approximation=None):
        self.value = value
        self.approximation = approximation

    def draw(self, seeds):
        return np.full((len(seeds), 1), self.value)


class Stage(InitStrategy):
    """Records how it was called and adds one to its upstream's value."""

    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def __call__(self, bundles, upstream, seed):
        self.calls.append((self.name, bundles, upstream, seed))
        return PointMass(0 if upstream is None else upstream.value + 1)

    def __repr__(self):
        return self.name


class Root(Stage):
    root = True


class Fit(Stage):
    provides_approximation = True


class Jitter(Stage):
    forwards_approximation = True


def test_pipeline_is_a_stage_and_flattens():
    a, b, c = Root("a", []), Stage("b", []), Stage("c", [])
    pipeline = a >> b >> c
    assert isinstance(pipeline, InitStrategy)
    assert pipeline.stages == (a, b, c)
    assert (a >> (b >> c)).stages == (a, b, c)
    assert InitPipeline((a >> b, c)).stages == (a, b, c)


def test_pipeline_runs_its_stages_in_order():
    calls = []
    a, b, c = Root("a", calls), Stage("b", calls), Stage("c", calls)
    bundles = object()
    init_distribution = (a >> b >> c)(bundles, None, seed=42)
    assert init_distribution.value == 2
    assert [name for name, *_ in calls] == ["a", "b", "c"]
    assert all(stage_bundles is bundles for _, stage_bundles, _, _ in calls)
    assert calls[0][2] is None
    assert calls[1][2].value == 0


def test_every_stage_gets_its_own_seed_and_the_last_keeps_the_pipeline_seed():
    calls = []
    (Root("a", calls) >> Stage("b", calls) >> Stage("c", calls))(None, None, seed=42)
    seeds = [seed for *_, seed in calls]
    assert seeds == [upstream_seed(upstream_seed(42)), upstream_seed(42), 42]
    assert len(set(seeds)) == 3


def test_nesting_does_not_change_the_seeds():
    def seeds(build):
        calls = []
        a, b, c = Root("a", calls), Stage("b", calls), Stage("c", calls)
        build(a, b, c)(None, None, seed=7)
        return [seed for *_, seed in calls]

    flat = seeds(lambda a, b, c: a >> b >> c)
    assert seeds(lambda a, b, c: a >> (b >> c)) == flat
    assert seeds(lambda a, b, c: InitPipeline((a, InitPipeline((b, c))))) == flat


def test_pipeline_flags():
    root, fit, jitter, plain = Root("r", []), Fit("f", []), Jitter("j", []), Stage("s", [])
    assert (root >> fit).root
    assert not (fit >> jitter).root
    assert (root >> fit).provides_approximation
    assert (root >> fit >> jitter).provides_approximation
    assert not (root >> fit >> plain).provides_approximation
    assert not (root >> jitter).provides_approximation
    assert (jitter >> jitter).forwards_approximation
    assert not (jitter >> plain).forwards_approximation


def test_pipeline_rejects_a_root_after_the_first_stage():
    with pytest.raises(ValueError, match="Only the first stage"):
        Root("a", []) >> Root("b", [])


def test_pipeline_needs_a_stage():
    with pytest.raises(ValueError, match="at least one stage"):
        InitPipeline(())
