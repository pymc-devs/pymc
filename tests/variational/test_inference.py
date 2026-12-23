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

import io
import operator
import warnings

import cloudpickle
import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from xarray import Dataset

import pymc as pm
import pymc.variational.opvi as opvi

from pymc.model.transform.basic import remove_minibatched_nodes
from pymc.pytensorf import floatX
from pymc.variational.inference import ADVI, ASVGD, SVGD, FullRankADVI
from pymc.variational.opvi import NotImplementedInference
from tests import models

pytestmark = pytest.mark.usefixtures("strict_float32", "seeded_test", "fail_on_warning")


@pytest.mark.parametrize("score", [True, False])
def test_fit_with_nans(score):
    X_mean = floatX(np.linspace(0, 10, 10))
    y = floatX(np.random.normal(X_mean * 4, 0.05))
    with pm.Model():
        inp = pm.Normal("X", X_mean, size=X_mean.shape)
        coef = pm.Normal("b", 4.0)
        mean = inp * coef
        pm.Normal("y", mean, 0.1, observed=y)
        with pytest.raises(FloatingPointError) as e:
            advi = pm.fit(100, score=score, obj_optimizer=pm.adam(learning_rate=float("nan")))


@pytest.fixture(scope="module", params=[True, False], ids=["mini", "full"])
def use_minibatch(request):
    return request.param


@pytest.fixture
def simple_model_data(use_minibatch):
    n = 1000
    sigma0 = 2.0
    mu0 = 4.0
    sigma = 3.0
    mu = -5.0

    data = floatX(sigma * np.random.randn(n) + mu)
    d = n / sigma**2 + 1 / sigma0**2
    mu_post = (n * np.mean(data) / sigma**2 + mu0 / sigma0**2) / d
    if use_minibatch:
        data = pm.Minibatch(data, batch_size=128)
    return {
        "n": n,
        "data": data,
        "mu_post": mu_post,
        "d": d,
        "mu0": mu0,
        "sigma0": sigma0,
        "sigma": sigma,
    }


@pytest.fixture
def simple_model(simple_model_data):
    with pm.Model() as model:
        mu_ = pm.Normal(
            "mu",
            mu=pt.as_tensor_variable(simple_model_data["mu0"]).astype("floatX"),
            sigma=pt.as_tensor_variable(simple_model_data["sigma0"]).astype("floatX"),
            initval=0,
        )
        pm.Normal(
            "x",
            mu=mu_,
            sigma=pt.as_tensor_variable(simple_model_data["sigma"]).astype("floatX"),
            observed=simple_model_data["data"],
            total_size=simple_model_data["n"],
        )
    return model


@pytest.fixture(
    scope="module",
    params=[
        {"cls": ADVI, "init": {}},
        {"cls": FullRankADVI, "init": {}},
        {"cls": SVGD, "init": {"n_particles": 500, "jitter": 1}},
        {"cls": ASVGD, "init": {"temperature": 1.0}},
    ],
    ids=["ADVI", "FullRankADVI", "SVGD", "ASVGD"],
)
def inference_spec(request):
    cls = request.param["cls"]
    init = request.param["init"]

    def init_(**kw):
        k = init.copy()
        k.update(kw)
        if cls == ASVGD:
            with pytest.warns(UserWarning, match="experimental inference Operator"):
                return cls(**k)
        else:
            return cls(**k)

    init_.cls = cls
    return init_


@pytest.fixture(scope="function")
def inference(inference_spec, simple_model):
    with simple_model:
        return inference_spec(random_seed=42)


@pytest.fixture(scope="function")
def fit_kwargs(inference, use_minibatch):
    _select = {
        (ADVI, "full"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.02, n_win=50),
            "n": 5000,
        },
        (ADVI, "mini"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.01, n_win=50),
            "n": 12000,
        },
        (FullRankADVI, "full"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.015, n_win=50),
            "n": 6000,
        },
        (FullRankADVI, "mini"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.007, n_win=50),
            "n": 12000,
        },
        (SVGD, "full"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.075, n_win=7),
            "n": 300,
        },
        (SVGD, "mini"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.075, n_win=7),
            "n": 300,
        },
        (ASVGD, "full"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.07, n_win=10),
            "n": 500,
            "obj_n_mc": 300,
        },
        (ASVGD, "mini"): {
            "obj_optimizer": pm.adagrad_window(learning_rate=0.07, n_win=10),
            "n": 500,
            "obj_n_mc": 300,
        },
    }
    if use_minibatch:
        key = "mini"
        # backward compat for PR#3071
        inference.approx.scale_cost_to_minibatch = False
    else:
        key = "full"
    if (type(inference), key) in {(SVGD, "mini"), (ASVGD, "mini")}:
        pytest.skip("Not Implemented Inference")
    return _select[(type(inference), key)]


def test_fit_oo(inference, fit_kwargs, simple_model, simple_model_data):
    with simple_model:
        trace = inference.fit(**fit_kwargs).sample(10000)
    mu_post = simple_model_data["mu_post"]
    d = simple_model_data["d"]
    np.testing.assert_allclose(np.mean(trace.posterior["mu"]), mu_post, rtol=0.05)
    np.testing.assert_allclose(np.std(trace.posterior["mu"]), np.sqrt(1.0 / d), rtol=0.2)


def test_fit_start(inference_spec, simple_model):
    mu_init = 17
    mu_sigma_init = 13

    with simple_model:
        if type(inference_spec()) is ASVGD:
            # ASVGD doesn't support the start argument
            return
        elif type(inference_spec()) is ADVI:
            has_start_sigma = True
        else:
            has_start_sigma = False

    kw = {"start": {"mu": mu_init}}
    if has_start_sigma:
        kw.update({"start_sigma": {"mu": mu_sigma_init}})
    with simple_model:
        inference = inference_spec(**kw)

    try:
        with simple_model:
            trace = inference.fit(n=0).sample(10000)
    except NotImplementedInference as e:
        pytest.skip(str(e))

    np.testing.assert_allclose(np.mean(trace.posterior["mu"]), mu_init, rtol=0.05)
    if has_start_sigma:
        np.testing.assert_allclose(np.std(trace.posterior["mu"]), mu_sigma_init, rtol=0.05)


@pytest.mark.parametrize(
    ["method", "kwargs", "error"],
    [
        ("undefined", {}, KeyError),
        (1, {}, TypeError),
        ("advi", {"total_grad_norm_constraint": 10}, None),
        ("fullrank_advi", {}, None),
        ("svgd", {"total_grad_norm_constraint": 10}, None),
        ("svgd", {"start": {}}, None),
        # start argument is not allowed for ASVGD
        ("asvgd", {"start": {}, "total_grad_norm_constraint": 10}, TypeError),
        ("asvgd", {"total_grad_norm_constraint": 10}, None),
        ("nfvi=bad-formula", {"start": {}}, KeyError),
    ],
)
def test_fit_fn_text(method, kwargs, error):
    with models.another_simple_model():
        if method == "asvgd":
            with pytest.warns(UserWarning, match="experimental inference Operator"):
                if error is not None:
                    with pytest.raises(error):
                        pm.fit(10, method=method, **kwargs)
                else:
                    pm.fit(10, method=method, **kwargs)
        else:
            if error is not None:
                with pytest.raises(error):
                    pm.fit(10, method=method, **kwargs)
            else:
                pm.fit(10, method=method, **kwargs)


def test_profile(inference):
    if type(inference) in {SVGD, ASVGD}:
        pytest.skip("Not Implemented Inference")
    inference.run_profiling(n=100).summary()


@pytest.fixture(scope="module")
def binomial_model():
    n_samples = 100
    xs = np.random.binomial(n=1, p=0.2, size=n_samples)
    with pm.Model() as model:
        p = pm.Beta("p", alpha=1, beta=1)
        pm.Binomial("xs", n=1, p=p, observed=xs)
    return model


@pytest.fixture(scope="module")
def binomial_model_inference(binomial_model, inference_spec):
    with binomial_model:
        return inference_spec()


@pytest.mark.xfail("pytensor.config.warn_float64 == 'raise'", reason="too strict float32")
def test_replacements(binomial_model_inference):
    d = pytensor.shared(1)
    approx = binomial_model_inference.approx
    p = approx.model.p
    p_t = p**3
    p_s = approx.sample_node(p_t)
    assert not any(
        isinstance(n.owner.op, pytensor.tensor.random.basic.BetaRV)
        for n in pytensor.graph.ancestors([p_s])
        if n.owner
    ), "p should be replaced"
    sampled = [pm.draw(p_s) for _ in range(100)]
    assert any(map(operator.ne, sampled[1:], sampled[:-1]))  # stochastic
    p_z = approx.sample_node(p_t, deterministic=False, size=10)
    assert p_z.shape.eval() == (10,)
    try:
        p_z = approx.sample_node(p_t, deterministic=True, size=10)
        assert p_z.shape.eval() == (10,)
    except opvi.NotImplementedInference:
        pass

    try:
        p_d = approx.sample_node(p_t, deterministic=True)
        sampled = [pm.draw(p_d) for _ in range(100)]
        assert all(map(operator.eq, sampled[1:], sampled[:-1]))  # deterministic
    except opvi.NotImplementedInference:
        pass

    p_r = approx.sample_node(p_t, deterministic=d)
    d.set_value(1)
    sampled = [pm.draw(p_r) for _ in range(100)]
    assert all(map(operator.eq, sampled[1:], sampled[:-1]))  # deterministic
    d.set_value(0)
    sampled = [pm.draw(p_r) for _ in range(100)]
    assert any(map(operator.ne, sampled[1:], sampled[:-1]))  # stochastic


def test_sample_replacements(binomial_model_inference):
    i = pt.iscalar()
    approx = binomial_model_inference.approx
    p = approx.model.p
    p_t = p**3
    p_s = approx.sample_node(p_t, size=100)
    sampled = p_s.eval()
    assert any(map(operator.ne, sampled[1:], sampled[:-1]))  # stochastic
    assert sampled.shape[0] == 100

    p_d = approx.sample_node(p_t, size=i)
    sampled = p_d.eval({i: 100})
    assert any(map(operator.ne, sampled[1:], sampled[:-1]))  # deterministic
    assert sampled.shape[0] == 100
    sampled = p_d.eval({i: 101})
    assert sampled.shape[0] == 101


def test_remove_scan_op():
    with pm.Model():
        pm.Normal("n", 0.0, 1.0)
        inference = ADVI()
        buff = io.StringIO()
        inference.run_profiling(n=10).summary(buff)
        assert "pytensor.scan.op.Scan" not in buff.getvalue()
        buff.close()


def test_var_replacement():
    X_mean = floatX(np.linspace(0, 10, 10))
    y = floatX(np.random.normal(X_mean * 4, 0.05))
    inp_size = pytensor.shared(np.array(10, dtype="int64"), name="inp_size")
    with pm.Model():
        inp = pm.Normal("X", X_mean, size=(inp_size,))
        coef = pm.Normal("b", 4.0)
        mean = inp * coef
        pm.Normal("y", mean, 0.1, shape=inp.shape, observed=y)
        advi = pm.fit(100)
        assert advi.sample_node(mean).eval().shape == (10,)

        inp_size.set_value(11)
        x_new = floatX(np.linspace(0, 10, 11))
        assert advi.sample_node(mean, more_replacements={inp: x_new}).eval().shape == (11,)


def test_clear_cache():
    with pm.Model():
        pm.Normal("n", 0.0, 1.0)
        inference = ADVI()
        inference.fit(n=10)
        assert any(len(c) != 0 for c in inference.approx._cache.values())
        inference.approx._cache.clear()
        # should not be cleared at this call
        assert all(len(c) == 0 for c in inference.approx._cache.values())
        new_a = cloudpickle.loads(cloudpickle.dumps(inference.approx))
        assert not hasattr(new_a, "_cache")
        inference_new = pm.variational.KLqp(new_a)
        inference_new.fit(n=10)
        assert any(len(c) != 0 for c in inference_new.approx._cache.values())
        inference_new.approx._cache.clear()
        assert all(len(c) == 0 for c in inference_new.approx._cache.values())


def test_fit_data(inference, fit_kwargs, simple_model_data):
    fitted = inference.fit(**fit_kwargs)
    mu_post = simple_model_data["mu_post"]
    d = simple_model_data["d"]
    np.testing.assert_allclose(fitted.mean_data["mu"].values, mu_post, rtol=0.05)
    np.testing.assert_allclose(fitted.std_data["mu"], np.sqrt(1.0 / d), rtol=0.2)


@pytest.fixture
def hierarchical_model_data():
    group_coords = {
        "group_d1": np.arange(3),
        "group_d2": np.arange(7),
    }
    group_shape = tuple(len(d) for d in group_coords.values())
    data_coords = {"data_d": np.arange(11), **group_coords}

    data_shape = tuple(len(d) for d in data_coords.values())

    mu = -5.0

    sigma_group_mu = 3
    group_mu = sigma_group_mu * np.random.randn(*group_shape)

    sigma = 3.0

    data = sigma * np.random.randn(*data_shape) + group_mu + mu

    return {
        "group_coords": group_coords,
        "group_shape": group_shape,
        "data_coords": data_coords,
        "data_shape": data_shape,
        "mu": mu,
        "sigma_group_mu": sigma_group_mu,
        "sigma": sigma,
        "group_mu": group_mu,
        "data": data,
    }


@pytest.fixture
def hierarchical_model(hierarchical_model_data):
    with pm.Model(coords=hierarchical_model_data["data_coords"]) as model:
        mu = pm.Normal("mu", mu=0.0, sigma=10.0)
        sigma_group_mu = pm.HalfNormal("sigma_group_mu", sigma=5.0)

        group_mu = pm.Normal(
            "group_mu",
            mu=0.0,
            sigma=sigma_group_mu,
            dims=list(hierarchical_model_data["group_coords"].keys()),
        )

        sigma = pm.HalfNormal("sigma", sigma=3.0)

        pm.Normal(
            "data",
            mu=(mu + group_mu),
            sigma=sigma,
            observed=hierarchical_model_data["data"],
        )
    return model


def test_fit_data_coords(hierarchical_model, hierarchical_model_data):
    with hierarchical_model:
        fitted = pm.fit(1)

    for data in [fitted.mean_data, fitted.std_data]:
        assert set(data.keys()) == {"sigma_group_mu_log__", "sigma_log__", "group_mu", "mu"}
        assert data["group_mu"].shape == hierarchical_model_data["group_shape"]
        assert list(data["group_mu"].coords.keys()) == list(
            hierarchical_model_data["group_coords"].keys()
        )
        assert data["mu"].shape == ()


def test_sample_posterior_after_minibatch():
    with pm.Model(coords={"obs_id": [0, 1, 2]}) as model:
        x = pm.Data("x", floatX([1.0, 2.0, 3.0]), dims="obs_id")
        y = pm.Data("y", floatX([1.0, 2.0, 3.0]), dims="obs_id")
        x_mini, y_mini = pm.Minibatch(x, y, batch_size=2)
        beta = pm.Normal("beta", 0, 10.0)
        y_hat = pm.Deterministic("y_hat", beta * x_mini, dims="obs_id")
        pm.Normal("obs", y_hat, floatX(np.sqrt(1e-2)), observed=y_mini, total_size=3, dims="obs_id")
        approx = pm.fit(
            10,
            method="advi",
            progressbar=False,
        )

    model_post = remove_minibatched_nodes(model)
    with model_post:
        trace = approx.sample(500)

    assert trace.posterior["beta"].shape == (1, 500)
    assert trace.constant_data["x"].shape == (3,)
    assert trace.observed_data["obs"].shape == (3,)

    with model_post, warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Numba will use object mode", UserWarning)
        x_test = [5, 6, 9, 12, 15]
        pm.set_data(
            new_data={"x": x_test, "y": [0.0] * len(x_test)},
            coords={"obs_id": list(range(len(x_test)))},
        )
        y_test = pm.sample_posterior_predictive(trace, predictions=True, progressbar=False)

    assert y_test.predictions["obs"].shape == (1, 500, 5)


def test_multiple_minibatch_variables():
    """Regression test for bug reported in
    https://discourse.pymc.io/t/verifying-that-minibatch-is-actually-randomly-sampling/14308
    """
    true_weights = np.array([-5, 5] * 5)
    feature = floatX(np.repeat(np.eye(10), 10_000, axis=0))
    y = floatX(feature @ true_weights)

    with pm.Model() as model:
        minibatch_feature, minibatch_y = pm.Minibatch(feature, y, batch_size=1)
        weights = pm.Normal("weights", 0.0, 10.0, shape=10)
        pm.Normal(
            "y",
            mu=minibatch_feature @ weights,
            sigma=0.01,
            observed=minibatch_y,
            total_size=len(y),
        )
        mean_field = pm.fit(10_000, obj_optimizer=pm.adam(learning_rate=0.01), progressbar=False)
    np.testing.assert_allclose(mean_field.mean.get_value(), true_weights, rtol=1e-1)


def test_sample_outside_model_context():
    with pm.Model() as model:
        mu = pm.Normal("mu", 0.0, 1.0)

    approx = pm.fit(10, method="advi", model=model, progressbar=False)
    trace = approx.sample(50)
    assert trace.posterior["mu"].shape == (1, 50)


class TestUntransformedData:
    def test_state_mean_field(self):
        """ADVI state has family='mean_field', mean and std in constrained space."""
        rng = np.random.default_rng(42)
        with pm.Model():
            pm.HalfNormal("sigma", sigma=5.0)
            pm.Normal("mu", 0.0, 1.0)
            pm.Normal("y", floatX(rng.normal(size=3)), observed=floatX(rng.normal(size=3)))
            fitted = pm.fit(100, method="advi", progressbar=False, random_seed=42)

        s = fitted.state
        assert set(s.mean.keys()) == {"sigma", "mu"}
        assert set(s.std.keys()) == {"sigma", "mu"}
        assert s.std is not None
        assert s.mean["sigma"].values > 0
        assert s.std["sigma"].values > 0

    def test_state_full_rank(self):
        """FullRankADVI state has mean and std."""
        rng = np.random.default_rng(42)
        with pm.Model():
            pm.HalfNormal("sigma", sigma=5.0)
            pm.Normal("mu", 0.0, 1.0)
            pm.Normal("y", floatX(rng.normal(size=3)), observed=floatX(rng.normal(size=3)))
            fitted = pm.fit(100, method="fullrank_advi", progressbar=False, random_seed=42)

        s = fitted.state
        assert s.mean.keys() == {"sigma", "mu"}
        assert s.std is not None
        assert s.mean["sigma"].values > 0

    def test_state_empirical_std_is_none(self):
        """Empirical state has std=None."""
        rng = np.random.default_rng(42)
        with pm.Model():
            pm.Normal("mu", 0.0, 1.0)
            pm.Normal("y", floatX(rng.normal(size=10)), observed=floatX(rng.normal(size=10)))
            inference = pm.SVGD(n_particles=50, random_seed=42)
            fitted = inference.fit(100, progressbar=False)

        s = fitted.state
        assert s.std is None
        assert "mu" in s.mean

    def test_state_is_single_group_approx_attr(self):
        """state is accessible from SingleGroupApproximation via __getattr__ proxy."""
        with pm.Model():
            pm.Normal("mu", 0.0, 1.0)
            inference = pm.ADVI(random_seed=42)
            fitted = inference.fit(10, progressbar=False)

        s = fitted.state
        assert "mu" in s.mean

    def test_state_in_callback(self):
        """Callbacks can access state during training."""
        rng = np.random.default_rng(42)
        snapshots = []

        def callback(approx, losses, i):
            s = approx.state
            snapshots.append(
                {
                    "i": i,
                    "mean": s.mean,
                    "std": s.std,
                }
            )

        with pm.Model():
            pm.HalfNormal("sigma", sigma=5.0)
            pm.Normal("mu", 0.0, 1.0)
            pm.Normal("y", floatX(rng.normal(size=3)), observed=floatX(rng.normal(size=3)))
            inference = pm.ADVI(random_seed=42)
            fitted = inference.fit(50, callbacks=[callback], progressbar=False)

        assert len(snapshots) == 50
        for snap in snapshots:
            assert isinstance(snap["mean"], Dataset)
            assert set(snap["mean"].keys()) == {"sigma", "mu"}
            assert snap["std"] is not None
            assert set(snap["std"].keys()) == {"sigma", "mu"}
        # The last snapshot should match the final state
        final = fitted.state
        np.testing.assert_allclose(
            snapshots[-1]["mean"]["sigma"].values, final.mean["sigma"].values
        )
        # Parameters should have moved from their initial values
        first_mean = snapshots[0]["mean"]["mu"].values
        last_mean = snapshots[-1]["mean"]["mu"].values
        assert not np.allclose(first_mean, last_mean), "parameters should change during training"

    def test_state_dirichlet(self):
        """State works with Dirichlet (simplex transform changes dimensionality)."""
        with pm.Model():
            pm.Dirichlet("p", a=floatX([1, 2, 3]))
            fitted = pm.fit(50, method="advi", progressbar=False, random_seed=42)

        s = fitted.state
        # Dirichlet with K=3 has K-1=2 unconstrained dims, 3 constrained dims
        assert "p" in s.mean
        assert s.mean["p"].values.shape == (3,)
        # Values should be on the simplex (sum to 1)
        np.testing.assert_allclose(s.mean["p"].values.sum(), 1.0, atol=1e-6)
        assert (s.mean["p"].values >= 0).all()
        assert (s.mean["p"].values <= 1).all()
        # std should also be in constrained space
        assert s.std is not None
        assert "p" in s.std
        assert s.std["p"].values.shape == (3,)

    def test_state_include_transformed(self):
        """include_transformed=True adds unconstrained variables to state."""
        with pm.Model():
            pm.HalfNormal("sigma", sigma=5.0)
            pm.Normal("mu", 0.0, 1.0)
            fitted = pm.fit(
                50,
                method="advi",
                progressbar=False,
                random_seed=42,
                include_transformed=True,
            )

        s = fitted.state
        # Constrained variables always present
        assert "sigma" in s.mean
        assert "mu" in s.mean
        # Unconstrained variables included when include_transformed=True
        assert "sigma_log__" in s.mean
        # mu has no transform, so it appears only once
        assert list(s.mean.data_vars) == ["sigma", "mu", "sigma_log__"]
        assert s.std is not None
        assert "sigma_log__" in s.std

    def test_state_include_transformed_dirichlet(self):
        """include_transformed=True with Dirichlet (dimensionality-changing transform)."""
        with pm.Model():
            pm.Dirichlet("p", a=floatX([1, 2, 3]))
            fitted = pm.fit(
                50,
                method="advi",
                progressbar=False,
                random_seed=42,
                include_transformed=True,
            )

        s = fitted.state
        # Constrained: p (shape 3, on simplex)
        assert "p" in s.mean
        assert s.mean["p"].values.shape == (3,)
        np.testing.assert_allclose(s.mean["p"].values.sum(), 1.0, atol=1e-6)
        # Unconstrained: p_simplex__ (shape 2, K-1 dims)
        assert "p_simplex__" in s.mean
        assert s.mean["p_simplex__"].values.shape == (2,)


@pytest.mark.parametrize("score", [False])
def test_fit_uses_create_simple_progress(score):
    from unittest.mock import patch

    with patch("pymc.variational.inference.create_simple_progress") as mock_csp:
        with pm.Model():
            pm.Normal("x", 0, 1)
            pm.fit(n=10, score=score, progressbar=True)
        assert mock_csp.called
        mock_csp.assert_called_once_with(
            progressbar=True, progressbar_theme=pm.progress_bar.default_progress_theme
        )


def test_fit_with_loss_uses_marimo_progress_in_marimo():
    """_iterate_with_loss branches to MarimoSimpleProgress when inside Marimo."""
    from unittest.mock import patch

    from pymc.progress_bar.marimo_progress import MarimoSimpleProgress

    with (
        patch("pymc.variational.inference.in_marimo_notebook", return_value=True),
        patch.object(MarimoSimpleProgress, "__enter__", return_value=None) as mock_enter,
        patch.object(MarimoSimpleProgress, "__exit__", return_value=None),
        patch.object(MarimoSimpleProgress, "add_task", return_value=0) as mock_add_task,
        patch.object(MarimoSimpleProgress, "advance") as mock_advance,
        patch.object(MarimoSimpleProgress, "update") as mock_update,
    ):
        with pm.Model():
            pm.Normal("x", 0, 1)
            # score=True → _iterate_with_loss → should pick MarimoSimpleProgress
            pm.fit(n=10, score=True, progressbar=True)

        # Prove the Marimo branch was actually taken, not silently skipped.
        mock_enter.assert_called_once()
        mock_add_task.assert_called_once()
        assert mock_advance.call_count == 10
        mock_update.assert_called_once()
