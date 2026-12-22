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

import pymc as pm

from pymc.bundles.model import GradBundle, LogpBundle
from pymc.initial_point.root import SupportPoint
from pymc.pytensorf import get_mode
from pymc.sampling.mcmc import _init_jitter
from pymc.sampling.prepare import prepare
from pymc.sampling.run import make_request
from pymc.step_methods.base import Requirements, SpaceMismatchError
from pymc.util import get_random_generator


@pytest.fixture
def model():
    with pm.Model() as model:
        pm.Normal("x", shape=2)
        pm.HalfNormal("s")
    return model


def test_seeds_and_positions_as_pm_sample(model):
    request = make_request(chains=3, random_seed=42)
    prepared = prepare(
        model,
        request,
        Bundle=GradBundle,
        requirements=Requirements(gradient=True),
        init=SupportPoint(jitter=True),
    )
    # As pm.sample derives them (pymc/sampling/mcmc.py)
    rngs = get_random_generator(42).spawn(3)
    seeds = [rng.integers(2**30) for rng in rngs]
    assert prepared.seeds == tuple(seeds)
    points = _init_jitter(model, None, seeds, jitter=True, jitter_max_retries=10)
    expected = np.stack(
        [np.concatenate([np.ravel(p[v.name]) for v in model.value_vars]) for p in points]
    )
    np.testing.assert_array_equal(prepared.init_result.positions, expected)
    # Each chain continues on its own generator
    for got, rng in zip(prepared.rngs, rngs):
        assert got.integers(2**30) == rng.integers(2**30)
    assert isinstance(prepared.bundle, GradBundle)


def test_per_chain_positions(model):
    request = make_request(chains=2, random_seed=1)
    prepared = prepare(
        model,
        request,
        Bundle=LogpBundle,
        requirements=Requirements(),
        init=SupportPoint(jitter=True),
        per_chain=4,
    )
    assert prepared.init_result.positions.shape == (2, 4, 3)


def test_space_checked_before_initialization():
    with pm.Model() as model:
        pm.Poisson("k", 1.0)
    with pytest.raises(SpaceMismatchError, match="discrete"):
        prepare(
            model,
            make_request(chains=1),
            Bundle=LogpBundle,
            requirements=Requirements(values="continuous"),
            init=SupportPoint(),
        )


def test_make_request():
    request = make_request(draws=10, chains=2)
    assert request.given == {"draws", "chains"}
    assert request.tune is None and request.compile_kwargs == {}
    with pytest.raises(TypeError, match="Unknown sampling arguments"):
        make_request(nuts_sampler="nutpie")
    request = make_request(backend="c")
    assert request.backend == "c" and request.compile_kwargs == {"mode": get_mode("cvm")}
    with pytest.raises(ValueError, match="one of `backend` or `compile_kwargs"):
        make_request(backend="c", compile_kwargs={"mode": "FAST_RUN"})
