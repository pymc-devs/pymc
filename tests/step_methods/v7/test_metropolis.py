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

from pymc.bundles.model import LogpBundle, ModelBundleCache
from pymc.sampling.run import make_request, run_request
from pymc.sampling.step.sampler import StepSampler
from pymc.step_methods.legacy import metropolis as legacy
from pymc.step_methods.v7.metropolis import Metropolis, MetropolisParams, MetropolisSignals
from pymc.tuning.adapters import AcceptanceScale, MetropolisTune
from pymc.tuning.schedule import Iterations, Phase

GROUPS = ("posterior", "warmup_posterior", "sample_stats", "warmup_sample_stats")


def sample_legacy(model, kwargs, draws, tune, seed):
    """pm.sample with legacy Metropolis, its logp difference taken from the bundle's logp.

    PyTensor may reassociate a compiled ``logp(q) - logp(q0)`` across variables, so the
    difference is computed from two calls to the function the v7 step uses.
    """
    with model:
        step = legacy.Metropolis(blocked=True, **kwargs)
    bundle = ModelBundleCache(model).get(LogpBundle, step.vars)
    step.delta_logp = lambda q, q0: bundle.logp(q) - bundle.logp(q0)
    with model:
        return pm.sample(
            draws,
            tune=tune,
            step=step,
            chains=2,
            cores=1,
            random_seed=seed,
            discard_tuned_samples=False,
            compute_convergence_checks=False,
            progressbar=False,
        )


def sample_v7(model, step, draws, tune, seed, **arguments):
    request = make_request(
        sampler=StepSampler(step), draws=draws, tune=tune, chains=2, random_seed=seed, **arguments
    )
    return run_request(model, request).result()


def continuous():
    with pm.Model() as model:
        pm.Normal("x", shape=3)
        pm.HalfNormal("s")
    return model


def scalar():
    with pm.Model() as model:
        pm.Normal("x")
    return model


def discrete():
    with pm.Model() as model:
        pm.Poisson("n", 3, shape=2)
    return model


def mixed():
    with pm.Model() as model:
        pm.Poisson("n", 3, shape=2)
        pm.Normal("x", shape=2)
    return model


def discrete_multivariate():
    with pm.Model() as model:
        pm.Multinomial("c", 10, [0.2, 0.3, 0.5])
        pm.Normal("x")
    return model


COVARIANCE = np.array([[1.0, 0.3, 0, 0], [0.3, 1.0, 0, 0], [0, 0, 2.0, 0], [0, 0, 0, 0.5]])


@pytest.mark.parametrize(
    "model, legacy_kwargs, kwargs",
    [
        pytest.param(continuous, {}, {}, id="elementwise"),
        pytest.param(scalar, {}, {}, id="joint"),
        pytest.param(discrete, {}, {}, id="discrete"),
        pytest.param(mixed, {}, {}, id="mixed"),
        pytest.param(discrete_multivariate, {}, {}, id="discrete-multivariate"),
        *(
            pytest.param(
                continuous, {"proposal_dist": cls}, {"proposal": name}, id=f"{name}-proposal"
            )
            for name, cls in [
                ("uniform", legacy.UniformProposal),
                ("cauchy", legacy.CauchyProposal),
                ("laplace", legacy.LaplaceProposal),
                ("poisson", legacy.PoissonProposal),
            ]
        ),
        pytest.param(continuous, {"S": COVARIANCE}, {"S": COVARIANCE}, id="mvnormal-proposal"),
        pytest.param(
            continuous,
            {"scaling": 0.5, "tune_interval": 50},
            {"scaling": 0.5, "tune_interval": 50},
            id="tuning-due-at-warmup-end",
        ),
    ],
)
def test_reproduces_legacy(model, legacy_kwargs, kwargs):
    model = model()
    expected = sample_legacy(model, legacy_kwargs, draws=150, tune=200, seed=7)
    tree = sample_v7(model, Metropolis(**kwargs), draws=150, tune=200, seed=7)
    for group in GROUPS:
        assert set(tree[group].data_vars) == set(expected[group].data_vars), group
        for name, values in expected[group].data_vars.items():
            np.testing.assert_array_equal(
                tree[group][name].values, values.values, f"{group}/{name}"
            )
            assert tree[group][name].dtype == values.dtype, f"{group}/{name}"


def test_posterior_moments():
    with pm.Model() as model:
        pm.Normal("x", mu=[-1.0, 2.0], sigma=[0.5, 3.0])
    tree = sample_v7(model, Metropolis(), draws=4000, tune=1000, seed=3)
    x = tree["posterior"]["x"].values.reshape(-1, 2)
    np.testing.assert_allclose(x.mean(0), [-1.0, 2.0], atol=0.15)
    np.testing.assert_allclose(x.std(0), [0.5, 3.0], rtol=0.1)


def test_default_adapters():
    (tuner,) = Metropolis(tune_interval=20).default_adapters()
    assert isinstance(tuner, MetropolisTune) and tuner.interval == 20
    assert Metropolis(tune=False).default_adapters() == ()


def test_acceptance_scale_schedule():
    with pm.Model() as model:
        pm.Normal("x")
    adapter = AcceptanceScale(MetropolisParams.scaling, accept=MetropolisSignals.accept_prob)
    schedule = (
        Phase("tune", (adapter,), Iterations(1000)),
        Phase("sample", (), Iterations(2000), warmup=False),
    )
    sampler = StepSampler(Metropolis(), schedule=schedule)
    request = make_request(sampler=sampler, chains=2, random_seed=1)
    tree = run_request(model, request).result()
    assert abs(float(tree["sample_stats"]["accept"].mean()) - 0.234) < 0.08
    assert np.unique(tree["sample_stats"]["scaling"].values[0]).size == 1


def test_invalid_arguments():
    with pytest.raises(ValueError, match="proposal must be one of"):
        Metropolis(proposal="student")
    with pytest.raises(ValueError, match="Invalid rank"):
        Metropolis(S=np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="not symmetric"):
        Metropolis(S=np.ones((2, 3)))
