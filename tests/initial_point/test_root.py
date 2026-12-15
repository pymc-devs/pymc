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
from typing import ClassVar

import numpy as np
import pytensor.tensor as pt
import pytest

import pymc as pm

from pymc.bundles.model import LogpBundle, ModelBundle, ModelBundleCache
from pymc.exceptions import SamplingError
from pymc.initial_point import make_initial_point_fn
from pymc.initial_point.base import InitPipeline, InitStrategy
from pymc.initial_point.root import SupportPoint, with_root
from pymc.sampling.codec import decode_value, encode_value
from pymc.sampling.mcmc import _init_jitter


@pytest.fixture
def model():
    with pm.Model() as model:
        pm.Normal("x", shape=2)
        pm.HalfNormal("s")
    return model


def ravel(model, point):
    return np.concatenate([np.ravel(point[v.name]) for v in model.value_vars])


@pytest.mark.parametrize("jitter", [False, True])
def test_matches_init_jitter(model, jitter):
    seeds = [11, 12, 13]
    init_distribution = SupportPoint(jitter=jitter)(ModelBundleCache(model), None, seeds[0])
    positions = init_distribution.draw(seeds)
    expected = _init_jitter(model, None, seeds, jitter=jitter, jitter_max_retries=10)
    np.testing.assert_array_equal(positions, np.stack([ravel(model, p) for p in expected]))
    assert (positions[0] != positions[1]).any() == jitter
    assert init_distribution.space.ndim == 3 and init_distribution.approximation is None


def test_retries_match_init_jitter(model):
    with model:
        pm.Potential("p", pt.switch(pt.all(model["x"] < 0.5), 0.0, -np.inf))
    seeds = list(range(8))
    cache = ModelBundleCache(model)
    positions = SupportPoint(jitter=True)(cache, None, seeds[0]).draw(seeds)
    expected = _init_jitter(model, None, seeds, jitter=True, jitter_max_retries=10)
    np.testing.assert_array_equal(positions, np.stack([ravel(model, p) for p in expected]))
    first_tries = make_initial_point_fn(model=model, jitter_rvs=set(model.free_RVs))
    assert any((ravel(model, first_tries(s)) != x).any() for s, x in zip(seeds, positions))
    # The points were checked with the cache's logp
    compiled = cache.n_compiled
    cache.get(LogpBundle)
    assert cache.n_compiled == compiled


def test_retries_exhausted():
    with pm.Model() as model:
        x = pm.Normal("x")
        pm.Uniform("y", lower=x, upper=x + 0.1, observed=5.0)
    init_distribution = SupportPoint(jitter=True, max_retries=2)(ModelBundleCache(model), None, 0)
    with pytest.raises(SamplingError, match="Initial evaluation"):
        init_distribution.draw([1])


def test_initvals_per_chain(model):
    initvals = [{"x": np.array([1.0, 2.0])}, {"x": np.array([3.0, 4.0])}]
    init_distribution = SupportPoint(initvals=initvals)(ModelBundleCache(model), None, 0)
    positions = init_distribution.draw([1, 2])
    np.testing.assert_array_equal(positions[:, :2], [[1.0, 2.0], [3.0, 4.0]])
    # Fewer points take the first chains' initvals; more than there are chains raise
    np.testing.assert_array_equal(init_distribution.draw([5])[:, :2], [[1.0, 2.0]])
    with pytest.raises(ValueError, match="initvals were given for 2 chains"):
        init_distribution.draw([1, 2, 3])


def test_support_point_is_recordable():
    stage = SupportPoint(initvals={"x": np.ones(2)}, jitter=True)
    decoded = decode_value(encode_value(stage))
    assert decoded.jitter and decoded.max_retries == 10
    np.testing.assert_array_equal(decoded.initvals["x"], np.ones(2))


@dataclass(frozen=True)
class Shift(InitStrategy):
    """A non-root stage: its upstream's points, shifted."""

    Bundle: ClassVar = ModelBundle
    by: float = 1.0

    def __call__(self, bundles, upstream, seed):
        return upstream


def test_with_root():
    assert with_root(None, chains=2) == SupportPoint()
    assert with_root(Shift(), chains=2) == InitPipeline((SupportPoint(), Shift()))
    root = SupportPoint(initvals={"x": 1}, jitter=True)
    assert with_root(root, chains=2) is root
    pipeline = root >> Shift()
    assert with_root(pipeline, chains=2) is pipeline


def test_with_root_checks_initvals_per_chain():
    per_chain = [{"x": 1}, None, {"x": 2}]
    root = SupportPoint(initvals=per_chain)
    assert with_root(root, chains=3) is root
    # pm.sample raises for them too
    with pytest.raises(ValueError, match=r"initval dicts \(3\) does not match .* chains \(2\)"):
        with_root(root, chains=2)
    with pytest.raises(ValueError, match=r"initval dicts \(3\) does not match .* chains \(4\)"):
        with_root(root >> Shift(), chains=4)
