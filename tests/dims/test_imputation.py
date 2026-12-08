#   Copyright 2026 - present The PyMC Developers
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

from pytensor.xtensor.type import XTensorVariable
from xarray import DataArray

import pymc as pm

from pymc import dims as pmd
from pymc.distributions import transforms as tensor_transforms
from pymc.logprob.transforms import (
    CircularTransform,
    LogOddsTransform,
    LogTransform,
    SimplexTransform,
)
from pymc.model.transform.optimization import freeze_dims_and_data

pytestmark = pytest.mark.filterwarnings("error")


def test_dims_silent_nan_raises():
    Y = DataArray([[1.0, 2.0], [np.nan, 3.0]], dims=("a", "b"))
    with pm.Model(coords={"a": [0, 1], "b": [0, 1]}):
        mu_a = pmd.Normal("mu_a", 0, 1, dims="a")
        with pytest.raises(ValueError, match="impute_nan"):
            pmd.Normal("obs", mu_a, 1.0, observed=Y, dims=("a", "b"))

    with pm.Model(coords={"a": [0, 1], "b": [0, 1]}):
        y_data = pmd.Data("y_data", Y.to_numpy(), dims=("a", "b"))
        mu_a = pmd.Normal("mu_a", 0, 1, dims="a")
        with pytest.raises(ValueError, match="impute_nan"):
            pmd.Normal("obs", mu_a, 1.0, observed=y_data, dims=("a", "b"))


def test_dims_impute_nan_basic_matches_regular():
    Y_np = np.array([[1.0, 2.0], [np.nan, 3.0]])
    Y_xr = DataArray(Y_np, dims=("a", "b"))
    coords = {"a": [0, 1], "b": [0, 1]}

    with pm.Model(coords=coords) as m_dims:
        mu_a = pmd.Normal("mu_a", 0, 1, dims="a")
        obs = pmd.Normal("obs", mu_a, 1.0, observed=pm.impute_nan(Y_xr), dims=("a", "b"))

    assert isinstance(obs, XTensorVariable)
    assert obs.type.dims == ("a", "b")
    assert "obs_observed" in m_dims.named_vars
    assert "obs_unobserved" in m_dims.named_vars
    assert m_dims["obs"] in m_dims.deterministics
    assert m_dims.named_vars_to_dims["obs"] == ("a", "b")

    with pm.Model(coords=coords) as m_ref:
        mu_a = pm.Normal("mu_a", 0, 1, dims="a")
        with pytest.warns(pm.exceptions.ImputationWarning):
            pm.Normal("obs", mu_a[:, None], 1.0, observed=Y_np, dims=("a", "b"))

    ip_dims = m_dims.initial_point()
    ip_ref = m_ref.initial_point()
    assert ip_dims.keys() == ip_ref.keys()
    for k in ip_dims:
        np.testing.assert_allclose(ip_dims[k], ip_ref[k])

    np.testing.assert_allclose(
        m_dims.compile_logp()(ip_dims),
        m_ref.compile_logp()(ip_ref),
    )
    np.testing.assert_allclose(
        m_dims.compile_dlogp()(ip_dims),
        m_ref.compile_dlogp()(ip_ref),
    )


def test_dims_impute_nan_hierarchical_sampling_and_transforms():
    Y_np = np.array(
        [
            [72.0, 85.0, np.nan, 90.0],
            [68.0, 80.0, 75.0, 88.0],
            [74.0, np.nan, 78.0, 92.0],
        ]
    )
    Y_xr = DataArray(Y_np, dims=("student", "subject"))
    coords = {"student": ["s1", "s2", "s3"], "subject": ["math", "eng", "sci", "hist"]}

    with pm.Model(coords=coords) as m:
        alpha = pmd.Normal("alpha", 75.0, 10.0, dims="student")
        beta = pmd.Normal("beta", 0.0, 5.0, dims="subject")
        sigma = pmd.HalfNormal("sigma", 5.0)
        obs = pmd.Normal(
            "obs",
            mu=alpha + beta,
            sigma=sigma,
            observed=pm.impute_nan(Y_xr),
            dims=("student", "subject"),
        )
        pmd.Deterministic("student_mean", obs.mean("subject"))

    ip = m.initial_point()
    assert ip["obs_unobserved"].shape == (2,)
    assert np.isfinite(m.compile_logp()(ip))
    assert np.all(np.isfinite(m.compile_dlogp()(ip)))

    # Model table & freeze_dims_and_data
    assert m.table() is not None
    frozen_m = freeze_dims_and_data(m)
    np.testing.assert_allclose(
        frozen_m.compile_logp()(frozen_m.initial_point()),
        m.compile_logp()(ip),
    )

    with m:
        pm.sample_prior_predictive(draws=10, random_seed=1)
        idata = pm.sample(
            tune=50,
            draws=20,
            chains=2,
            compute_convergence_checks=False,
            progressbar=False,
            random_seed=1,
        )
        pm.sample_posterior_predictive(idata, progressbar=False, random_seed=1)

    assert idata.posterior["obs_unobserved"].shape == (2, 20, 2)
    assert idata.posterior["obs"].shape == (2, 20, 3, 4)
    assert idata.observed_data["obs_observed"].shape == (10,)


def test_dims_impute_nan_transposed_dims():
    Y_np = np.array([[1.0, 2.0, 3.0], [np.nan, 5.0, np.nan]])
    Y_xr = DataArray(Y_np, dims=("a", "b"))
    coords = {"a": range(2), "b": range(3)}

    with pm.Model(coords=coords) as m_dims:
        mu_a = pmd.Normal("mu_a", 0, 1, dims="a")
        obs = pmd.Normal("obs", mu_a, 1.0, observed=pm.impute_nan(Y_xr), dims=("b", "a"))

    assert obs.type.dims == ("b", "a")

    with pm.Model(coords=coords) as m_ref:
        mu_a = pm.Normal("mu_a", 0, 1, dims="a")
        with pytest.warns(pm.exceptions.ImputationWarning):
            pm.Normal("obs", mu_a[None, :], 1.0, observed=Y_np.T, dims=("b", "a"))

    ip = m_dims.initial_point()
    ip_ref = m_ref.initial_point()
    test_pt = {
        "mu_a": np.array([0.4, -0.7]),
        "obs_unobserved": np.array([1.2, -0.3]),
    }
    assert ip.keys() == ip_ref.keys()
    np.testing.assert_allclose(
        m_dims.compile_logp()(test_pt),
        m_ref.compile_logp()(test_pt),
    )
    np.testing.assert_allclose(
        m_dims.compile_dlogp()(test_pt),
        m_ref.compile_dlogp()(test_pt),
    )


def test_dims_impute_nan_constrained_scalar_transforms():
    coords = {"a": range(2), "b": range(3)}
    Y_pos = DataArray([[0.5, 1.2, np.nan], [2.0, np.nan, 0.8]], dims=("a", "b"))
    Y_unit = DataArray([[0.2, 0.8, np.nan], [0.4, np.nan, 0.6]], dims=("a", "b"))

    with pm.Model(coords=coords) as m:
        sigma = pmd.HalfNormal("sigma", 1.0, dims="a")
        obs_pos = pmd.HalfNormal(
            "obs_pos", sigma=sigma, observed=pm.impute_nan(Y_pos), dims=("b", "a")
        )
        obs_unit = pmd.Beta(
            "obs_unit", alpha=2.0, beta=3.0, observed=pm.impute_nan(Y_unit), dims=("a", "b")
        )
        low = pmd.math.as_xtensor(np.array([0.0, 1.0]), dims=("a",))
        obs_unif = pmd.Uniform(
            "obs_unif",
            lower=low,
            upper=5.0,
            observed=pm.impute_nan(Y_pos + 1.0),
            dims=("a", "b"),
        )
        obs_circ = pmd.VonMises(
            "obs_circ",
            mu=0.0,
            kappa=1.0,
            observed=pm.impute_nan(Y_unit),
            dims=("a", "b"),
        )

    assert isinstance(
        m.rvs_to_transforms[m["obs_pos_unobserved"]],
        LogTransform,
    )
    assert isinstance(
        m.rvs_to_transforms[m["obs_unit_unobserved"]],
        LogOddsTransform,
    )
    assert isinstance(
        m.rvs_to_transforms[m["obs_unif_unobserved"]],
        tensor_transforms.Interval,
    )
    assert isinstance(
        m.rvs_to_transforms[m["obs_circ_unobserved"]],
        CircularTransform,
    )
    ip = m.initial_point()
    assert np.isfinite(m.compile_logp()(ip))
    assert np.all(np.isfinite(m.compile_dlogp()(ip)))


def test_dims_impute_nan_discrete_with_data_and_mask():
    coords = {"a": range(2), "b": range(2)}
    Y_counts_init = np.array([[1, 2], [-1, 4]], dtype=np.int64)
    mask_init = np.array([[False, False], [True, False]], dtype=bool)

    with pm.Model(coords=coords) as m:
        y_data = pmd.Data("y_data", Y_counts_init, dims=("a", "b"))
        y_mask = pmd.Data("y_mask", mask_init, dims=("a", "b"))
        lam = pmd.Exponential("lam", 1.0, dims="a")
        obs = pmd.Poisson(
            "obs",
            mu=lam,
            observed=pm.impute_nan(y_data, mask=y_mask),
            dims=("a", "b"),
        )

    assert obs.type.dtype.startswith("int")
    assert m["obs_observed"].type.dtype.startswith("int")
    assert m["obs_unobserved"].type.dtype.startswith("int")

    ip = m.initial_point()
    logp_fn = m.compile_logp()
    val1 = logp_fn(ip)
    assert np.isfinite(val1)

    # Updating observed data values with set_data updates logp dynamically
    with m:
        pm.set_data({"y_data": np.array([[3, 5], [-1, 7]], dtype=np.int64)})
    val2 = logp_fn(ip)
    assert np.isfinite(val2)
    assert not np.isclose(val1, val2)

    # Float Data for discrete RV must fail fast instead of casting NaNs to int
    with pm.Model(coords=coords):
        bad_float_data = pmd.Data(
            "bad_float_data", np.array([[1.0, 2.0], [np.nan, 4.0]]), dims=("a", "b")
        )
        bad_mask = DataArray(mask_init, dims=("a", "b"))
        lam = pmd.Exponential("lam", 1.0, dims="a")
        with pytest.raises(TypeError, match="integer dtype"):
            pmd.Poisson("obs", mu=lam, observed=pm.impute_nan(bad_float_data, mask=bad_mask))


def test_dims_impute_nan_multivariate_batch_and_core_guards():
    coords = {"batch": range(3), "item": range(3)}
    Y_batch_missing = DataArray(
        [[0.2, 0.3, 0.5], [np.nan, np.nan, np.nan], [0.1, 0.4, 0.5]],
        dims=("batch", "item"),
    )

    with pm.Model(coords=coords) as m_dir:
        alpha = pmd.math.as_xtensor(np.array([1.0, 2.0, 3.0]), dims=("item",))
        pmd.Dirichlet("obs", a=alpha, core_dims="item", observed=pm.impute_nan(Y_batch_missing))

    assert isinstance(
        m_dir.rvs_to_transforms[m_dir["obs_unobserved"]],
        SimplexTransform,
    )
    ip = m_dir.initial_point()
    assert ip["obs_unobserved_simplex__"].shape == (1, 2)
    assert np.isfinite(m_dir.compile_logp()(ip))

    # Broadcast 1D batch-level mask for ZeroSumNormal
    batch_mask = DataArray([False, True, False], dims=("batch",))
    Y_zsn = DataArray(
        [[1.0, -0.5, -0.5], [0.0, 0.0, 0.0], [0.2, 0.3, -0.5]],
        dims=("batch", "item"),
    )
    with pm.Model(coords=coords) as m_zsn:
        pmd.ZeroSumNormal(
            "obs",
            core_dims="item",
            dims=("batch", "item"),
            observed=pm.impute_nan(Y_zsn, mask=batch_mask),
        )
    assert isinstance(
        m_zsn.rvs_to_transforms[m_zsn["obs_unobserved"]],
        tensor_transforms.ZeroSumTransform,
    )
    assert np.isfinite(m_zsn.compile_logp()(m_zsn.initial_point()))

    # Batch-varying sigma on ZeroSumNormal splits sigma cleanly along batch mask
    with pm.Model(coords=coords) as m_zsn_batch_sigma:
        sig = pmd.math.exp(pmd.Normal("sig", 0, 1, dims="batch"))
        pmd.ZeroSumNormal(
            "obs",
            sigma=sig,
            core_dims="item",
            dims=("batch", "item"),
            observed=pm.impute_nan(Y_zsn, mask=batch_mask),
        )
    ip_zsn_bs = m_zsn_batch_sigma.initial_point()
    assert np.isfinite(m_zsn_batch_sigma.compile_logp()(ip_zsn_bs))
    assert np.all(np.isfinite(m_zsn_batch_sigma.compile_dlogp()(ip_zsn_bs)))

    # Partial within-core_dims missingness on constrained manifolds raises NotImplementedError
    Y_partial_dir = DataArray(
        [[0.2, 0.3, 0.5], [0.1, np.nan, np.nan], [0.1, 0.4, 0.5]],
        dims=("batch", "item"),
    )
    with pm.Model(coords=coords):
        alpha = pmd.math.as_xtensor(np.array([1.0, 2.0, 3.0]), dims=("item",))
        with pytest.raises(NotImplementedError, match="core dimensions"):
            pmd.Dirichlet("obs", a=alpha, core_dims="item", observed=pm.impute_nan(Y_partial_dir))

    with pm.Model(coords=coords):
        with pytest.raises(NotImplementedError, match="core dimensions"):
            pmd.ZeroSumNormal(
                "obs",
                core_dims="item",
                dims=("batch", "item"),
                observed=pm.impute_nan(Y_partial_dir),
            )


def test_dims_impute_nan_all_observed_all_missing_and_initval():
    coords = {"a": range(2), "b": range(2)}
    Y_full = DataArray([[1.0, 2.0], [3.0, 4.0]], dims=("a", "b"))
    with pm.Model(coords=coords) as m_full:
        mu_a = pmd.Normal("mu_a", 0, 1, dims="a")
        obs = pmd.Normal("obs", mu_a, 1.0, observed=pm.impute_nan(Y_full), dims=("a", "b"))

    assert "obs_unobserved" not in m_full.named_vars
    assert m_full["obs"] in m_full.observed_RVs
    assert obs.type.dims == ("a", "b")

    Y_empty = DataArray(np.full((2, 2), np.nan), dims=("a", "b"))
    init_vals = DataArray([[1.5, 2.5], [3.5, 4.5]], dims=("a", "b"))
    with pm.Model(coords=coords) as m_empty:
        mu_a = pmd.Normal("mu_a", 0, 1, dims="a")
        pmd.Normal(
            "obs",
            mu_a,
            1.0,
            observed=pm.impute_nan(Y_empty),
            dims=("a", "b"),
            initval=init_vals,
        )

    ip_empty = m_empty.initial_point()
    assert ip_empty["obs_unobserved"].shape == (4,)
    assert np.isfinite(m_empty.compile_logp()(ip_empty))
    # Joined Deterministic `obs` restores the requested ("a", "b") axis order
    [obs_expr] = m_empty.replace_rvs_by_values([m_empty["obs"]])
    obs_at_ip = m_empty.compile_fn(obs_expr, inputs=m_empty.value_vars, on_unused_input="ignore")(
        ip_empty
    )
    np.testing.assert_allclose(obs_at_ip, init_vals.to_numpy())
    assert pm.draw(m_empty["obs_unobserved"], random_seed=1).shape == (4,)
