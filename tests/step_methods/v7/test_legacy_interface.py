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
from unittest import mock

import numpy as np
import pytest

import pymc as pm

from pymc.pytensorf import get_mode
from pymc.sampling.mcmc import instantiate_steppers
from pymc.sampling.run import make_request, run_request
from pymc.sampling.step.sampler import CoverageError, StepSampler
from pymc.step_methods import CauchyProposal, LaplaceProposal, PoissonProposal, UniformProposal
from pymc.step_methods.v7.legacy_interface import LegacyParams, LegacyStep, LegacyTuning
from pymc.testing.conformance import RecordingMonitor

# Wall-clock stats and attributes differ between any two runs
TIMING_STATS = {"process_time_diff", "perf_counter_diff", "perf_counter_start"}
TIMING_ATTRS = {"created_at", "sampling_time"}


def continuous():
    with pm.Model(coords={"d": ["a", "b", "c"]}) as model:
        scale = pm.Data("scale", 2.0)
        x = pm.Normal("x", dims="d")
        s = pm.HalfNormal("s")
        pm.Deterministic("t", x.sum() * scale)
        pm.Normal("y", x.sum(), s, observed=[0.1, -0.3, 0.5])
    return model


def mixed():
    model = continuous()
    with model:
        pm.Bernoulli("b", 0.3)
        pm.Categorical("c", [0.2, 0.3, 0.5])
        pm.Poisson("n", 3)
    return model


def var(name):
    return pm.modelcontext(None)[name]


def other_blocks():
    """Steps for every variable of mixed() but b."""
    return [
        pm.CategoricalGibbsMetropolis([var("c")]),
        pm.Metropolis([var("n")]),
        pm.NUTS([var("x"), var("s")]),
    ]


def assert_same_output(expected, tree):
    assert list(tree.children) == list(expected.children)
    for group in expected.children:
        want, got = expected[group].to_dataset(), tree[group].to_dataset()
        names = set(want.data_vars) - TIMING_STATS
        assert set(got.data_vars) - TIMING_STATS == names, group
        for name in names:
            a, b = want[name], got[name]
            assert (b.dims, b.dtype) == (a.dims, a.dtype), f"{group}/{name}"
            np.testing.assert_array_equal(b.values, a.values, f"{group}/{name}")
        for coord in want.coords:
            np.testing.assert_array_equal(got[coord].values, want[coord].values)
        attrs = {k: str(v) for k, v in want.attrs.items() if k not in TIMING_ATTRS}
        assert {k: str(v) for k, v in got.attrs.items() if k not in TIMING_ATTRS} == attrs, group


def sample_both(make_model, make_step, draws=60, tune=40, seed=5):
    """pm.sample's output, and the canonical loop's with the same legacy step."""
    with make_model() as model:
        step = make_step() if make_step else None
        expected = pm.sample(
            draws,
            tune=tune,
            step=step,
            chains=2,
            cores=1,
            random_seed=seed,
            discard_tuned_samples=False,
            compute_convergence_checks=False,
            progressbar=False,
            nuts_sampler="pymc",
        )
    with make_model() as model:
        step = LegacyStep(make_step()) if make_step else None
    request = make_request(
        sampler=StepSampler(step), draws=draws, tune=tune, chains=2, random_seed=seed
    )
    return expected, run_request(model, request).result()


@pytest.mark.parametrize(
    "make_model, make_step",
    [
        pytest.param(continuous, None, id="default-nuts"),
        pytest.param(mixed, None, id="default-compound"),
        pytest.param(continuous, pm.NUTS, id="NUTS"),
        pytest.param(continuous, pm.HamiltonianMC, id="HamiltonianMC"),
        pytest.param(continuous, pm.Slice, id="Slice"),
        pytest.param(continuous, pm.DEMetropolisZ, id="DEMetropolisZ"),
        pytest.param(continuous, pm.Metropolis, id="Metropolis"),
        pytest.param(continuous, lambda: pm.Metropolis(blocked=True), id="Metropolis-blocked"),
        *(
            pytest.param(
                continuous, lambda p=proposal: pm.Metropolis(proposal_dist=p), id=proposal.__name__
            )
            for proposal in (
                UniformProposal,
                CauchyProposal,
                LaplaceProposal,
                PoissonProposal,
            )
        ),
        pytest.param(
            mixed, lambda: [pm.BinaryMetropolis([var("b")]), *other_blocks()], id="BinaryMetropolis"
        ),
        pytest.param(
            mixed,
            lambda: [pm.BinaryGibbsMetropolis([var("b")]), *other_blocks()],
            id="BinaryGibbsMetropolis-CategoricalGibbsMetropolis",
        ),
        pytest.param(
            mixed,
            lambda: pm.CompoundStep([pm.BinaryGibbsMetropolis([var("b")]), *other_blocks()]),
            id="CompoundStep",
        ),
    ],
)
def test_reproduces_pm_sample(make_model, make_step):
    assert_same_output(*sample_both(make_model, make_step))


@pytest.mark.parametrize("make_step", [None, pm.Metropolis], ids=["default", "Metropolis"])
def test_no_tuning(make_step):
    expected, tree = sample_both(continuous, make_step, tune=0)
    assert "warmup_posterior" not in tree.children
    assert_same_output(expected, tree)


def test_stats_of_a_compound():
    with mixed():
        step = LegacyStep([pm.BinaryMetropolis([var("b")]), *other_blocks()])
    # Two blocks are Metropolis-like, so their stats get an axis; the others keep their names
    assert step.stats["accept"].shape == (2,)
    assert step.stats["depth"].arviz_name == "tree_depth"
    assert step.stats["model_logp"].arviz_name == "lp"
    assert step.stats["warning"].warning
    assert "tune" not in step.stats
    # The stats NUTS's and Metropolis's progress bars show go to the monitors
    monitored = {name: stat.monitor for name, stat in step.stats.items() if stat.monitor}
    assert monitored == dict.fromkeys(
        ["accept", "scaling", "divergences", "step_size", "tree_size"], "last"
    )


def test_monitors_get_the_stats_pm_samples_bar_shows():
    """The default NUTS's divergences, step size and tree size, as of the chain's last draw."""
    monitor = RecordingMonitor()
    request = make_request(draws=10, tune=10, chains=1, random_seed=1, monitor=monitor)
    tree = run_request(continuous(), request).result()
    last = [event for kind, event in monitor.events if kind == "progress"][-1]
    draw = tree["sample_stats"].isel(chain=0, draw=-1)
    assert {name: value.item() for name, value in last.stats.items()} == {
        "divergences": draw["divergences"].item(),
        "step_size": draw["step_size"].item(),
        "tree_size": draw["n_steps"].item(),  # pm.sample's name for it
    }


def test_assign_reads_the_defaults_from_the_classes():
    assert LegacyStep.assign(continuous()).default_init().jitter
    step = LegacyStep.assign(mixed())
    assert not step.default_init().jitter and step.default_tune == 1000
    assert step.default_adapters() == (LegacyTuning(LegacyParams.tune),)


def test_population_steps_raise():
    with continuous():
        with pytest.raises(NotImplementedError, match="population step"):
            LegacyStep(pm.DEMetropolis())


def test_assigned_steps_compile_with_the_requests_compile_kwargs():
    sampler = StepSampler().for_run(cores=None, chains=1)
    request = make_request(draws=5, tune=5, chains=1, backend="c")
    with mock.patch("pymc.sampling.mcmc.instantiate_steppers", wraps=instantiate_steppers) as spy:
        sampler.setup(mixed(), request)
    assert spy.call_args.kwargs["compile_kwargs"] == {"mode": get_mode("cvm")}


def test_rejected_requests():
    model = continuous()
    with model:
        partial = LegacyStep(pm.NUTS([model["x"]]))
    with pytest.raises(CoverageError, match=r"\['s_log__'\] aren't sampled"):
        run_request(model, make_request(sampler=StepSampler(partial), draws=5, tune=5, chains=1))
    with pytest.raises(ValueError, match="model_transform"):
        run_request(model, make_request(draws=5, tune=5, chains=1, model_transform=lambda m: m))


def test_snapshot_copies_the_legacy_object():
    """A snapshot continues as the original does; deepcopy would share HMC's compiled logp."""
    model = mixed()
    with model:
        step = LegacyStep([pm.BinaryMetropolis([var("b")]), *other_blocks()])
    request = make_request(draws=10, tune=10, chains=1, random_seed=3)
    spec = StepSampler(step).for_run(cores=None, chains=1).setup(model, request)
    step, bundle = spec.step, spec.bundle
    state = step.init(spec.states[0], bundle)
    for _ in range(3):
        state, _, _ = step.transition(state, bundle)
    copy = state.snapshot()
    for _ in range(5):
        state, stats, _ = step.transition(state, bundle)
        copy, copy_stats, _ = step.transition(copy, bundle)
        np.testing.assert_array_equal(copy.position, state.position)
        assert copy_stats["energy"] == stats["energy"]
