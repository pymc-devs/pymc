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

from pymc.comm import IDENTITY
from pymc.step_methods.legacy.metropolis import tune as legacy_tune
from pymc.step_methods.params import Param, ParamField, Signal, SignalField
from pymc.tuning.adapters import AcceptanceScale, MetropolisTune, metropolis_tune_factor


class MParams(Param):
    scaling: ParamField[np.ndarray]


class MSignals(Signal):
    accepted: SignalField[np.ndarray]
    accept_prob: SignalField[float]


def test_factor_matches_legacy():
    rates = np.array(
        [0.0, 0.0009, 0.001, 0.04, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.75, 0.8, 0.95, 0.96, 1.0]
    )
    scale = np.full(rates.shape, 0.7)
    np.testing.assert_array_equal(scale * metropolis_tune_factor(rates), legacy_tune(scale, rates))


@pytest.mark.parametrize("tune", [350, 300])  # the second ends where a tuning falls due
def test_metropolis_tune_reproduces_legacy(tune):
    with pm.Model():
        pm.Normal("x", 3.0, 0.001)
        idata = pm.sample(
            tune=tune,
            draws=20,
            chains=1,
            step=pm.Metropolis(tune_interval=100),
            random_seed=1,
            discard_tuned_samples=False,
            compute_convergence_checks=False,
            progressbar=False,
        )
    warmup = idata.warmup_sample_stats
    sample = idata.sample_stats
    adapter = MetropolisTune(MParams.scaling, accepted=MSignals.accepted)
    a = adapter.init(np.atleast_1d(1.0), None)
    scaling = np.atleast_1d(1.0)
    for i in range(tune):
        assert np.mean(scaling) == warmup["scaling"].values[0, i], i
        accepted = np.array([warmup["accepted"].values[0, i] == 1.0])
        a = adapter.update(a, adapter.read(MSignals(accepted=accepted, accept_prob=0.0)), IDENTITY)
        scaling = adapter.propose(a)
    final = adapter.final(a)
    assert (sample["scaling"].values[0] == np.mean(final)).all()
    assert len(np.unique(warmup["scaling"].values)) > 2  # it did tune


def test_acceptance_scale_reaches_its_target():
    adapter = AcceptanceScale(MParams.scaling, accept=MSignals.accept_prob, target_rate=0.234)
    a = adapter.init(np.array([10.0]), None)
    for _ in range(20_000):
        alpha = float(np.exp(-adapter.propose(a)[0]))  # accepts less as the scale grows
        a = adapter.update(
            a, adapter.read(MSignals(accepted=np.array([True]), accept_prob=alpha)), IDENTITY
        )
    np.testing.assert_allclose(adapter.final(a), -np.log(0.234), rtol=0.02)
    assert adapter.validity == "diminishing"
