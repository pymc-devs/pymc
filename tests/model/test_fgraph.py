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
import pytensor.tensor as pt
import pytest

from pytensor import config, shared
from pytensor.graph import Constant, FunctionGraph, ancestors, graph_inputs, node_rewriter
from pytensor.graph.rewriting.basic import in2out
from pytensor.tensor.exceptions import NotScalarConstantError

import pymc as pm

from pymc.distributions.shape_utils import rv_size_is_none
from pymc.model.fgraph import (
    ModelData,
    ModelDeterministic,
    ModelFreeRV,
    ModelObservedRV,
    ModelPotential,
    ModelVar,
    clone_model,
    fgraph_from_model,
    model_deterministic,
    model_free_rv,
    model_from_fgraph,
)


def test_basic():
    """Test we can convert from a PyMC Model to a FunctionGraph and back"""
    with pm.Model(coords={"test_dim": range(3)}) as m_old:
        x = pm.Normal("x")
        y = pm.Deterministic("y", x + 1)
        w = pm.HalfNormal("w", pm.math.exp(y))
        z = pm.Normal("z", y, w, observed=[0, 1, 2], dims=("test_dim",))
        pot = pm.Potential("pot", x * 2)

    m_fgraph, memo = fgraph_from_model(m_old)
    assert isinstance(m_fgraph, FunctionGraph)

    assert isinstance(memo[x].owner.op, ModelFreeRV)
    assert isinstance(memo[y].owner.op, ModelDeterministic)
    assert isinstance(memo[w].owner.op, ModelFreeRV)
    assert isinstance(memo[z].owner.op, ModelObservedRV)
    assert isinstance(memo[pot].owner.op, ModelPotential)

    m_new = model_from_fgraph(m_fgraph)
    assert isinstance(m_new, pm.Model)

    assert m_new.coords == {"test_dim": tuple(range(3))}
    assert m_new._dim_lengths["test_dim"].eval() == 3
    assert m_new.named_vars_to_dims == {"z": ("test_dim",)}
    assert m_new.named_vars_to_dims == m_old.named_vars_to_dims

    named_vars = {"x", "y", "w", "z", "pot"}
    assert set(m_new.named_vars) == named_vars
    for named_var in named_vars:
        assert m_new[named_var] is not m_old[named_var]
    for value_new, value_old in zip(m_new.rvs_to_values.values(), m_old.rvs_to_values.values()):
        # Constants are not cloned
        if not isinstance(value_new, Constant):
            assert value_new is not value_old
    assert m_new["x"] in m_new.free_RVs
    assert m_new["w"] in m_new.free_RVs
    assert m_new["y"] in m_new.deterministics
    assert m_new["z"] in m_new.observed_RVs
    assert m_new["pot"] in m_new.potentials
    assert m_new.rvs_to_transforms[m_new["x"]] is None
    assert m_new.rvs_to_transforms[m_new["w"]] is pm.distributions.transforms.log
    assert m_new.rvs_to_transforms[m_new["z"]] is None

    # Test random
    new_y_draw, new_z_draw = pm.draw([m_new["y"], m_new["z"]], draws=5, random_seed=1)
    old_y_draw, old_z_draw = pm.draw([m_old["y"], m_old["z"]], draws=5, random_seed=1)
    np.testing.assert_array_equal(new_y_draw, old_y_draw)
    np.testing.assert_array_equal(new_z_draw, old_z_draw)

    # Test logp
    ip = m_new.initial_point()
    np.testing.assert_equal(
        m_new.compile_logp()(ip),
        m_old.compile_logp()(ip),
    )


@pytest.mark.parametrize("inline_views", (False, True))
def test_named_variable_without_value(inline_views):
    with pm.Model(coords={"obs": range(2)}) as model:
        x = pm.Data("x", [0.0, 1.0], dims="obs")
        mu = pm.Normal("mu")
        y = pm.Normal.dist(mu=mu + x)
        y.name = "y"
        model.add_named_variable(y, dims="obs")

    fg, memo = fgraph_from_model(model, inlined_views=inline_views)
    assert type(memo[y].owner.op) is ModelVar
    cloned = model_from_fgraph(fg)
    assert cloned["y"] is not y
    assert cloned.named_vars_to_dims["y"] == ("obs",)
    assert cloned.data_vars == [cloned["x"]]
    assert cloned.free_RVs == [cloned["mu"]]
    assert cloned["y"] not in cloned.rvs_to_values
    assert cloned["mu"] in ancestors([cloned["y"]])
    point = {"mu": 0.3}
    np.testing.assert_allclose(cloned.compile_logp()(point), model.compile_logp()(point))


@pytest.mark.parametrize("inline_views", (False, True))
def test_shared_named_observed_value(inline_views):
    """Cloning preserves a shared named observation without adding it to data_vars."""
    with pm.Model() as model:
        x = shared(np.array(1.0, dtype=config.floatX), name="x")
        model.add_named_variable(x)
        pm.Normal("obs1", observed=x)
        pm.Normal("obs2", observed=x)

    fg, _ = fgraph_from_model(model, inlined_views=inline_views)
    cloned = model_from_fgraph(fg)
    assert cloned.rvs_to_values[cloned["obs1"]] is cloned["x"]
    assert cloned.rvs_to_values[cloned["obs2"]] is cloned["x"]
    assert not cloned.data_vars


def same_storage(shared_1, shared_2) -> bool:
    """Check if two shared variables have the same storage containers (i.e., they point to the same memory)."""
    return shared_1.container.storage is shared_2.container.storage


@pytest.mark.parametrize("inline_views", (False, True))
def test_data(inline_views):
    """Test shared RNGs, Data, and dim lengths are handled correctly.

    All model-related shared variables should be copied to become independent across models.
    """
    with pm.Model(coords={"test_dim": range(3)}) as m_old:
        x = pm.Data("x", [0.0, 1.0, 2.0], dims=("test_dim",))
        y = pm.Data("y", [10.0, 11.0, 12.0], dims=("test_dim",))
        sigma = pm.Data("sigma", [1.0], shape=(1,))
        b0 = pm.Data("b0", np.zeros((1,)), shape=((1,)))
        b1 = pm.Normal("b1", 1.0, sigma=1e-8)
        mu = pm.Deterministic("mu", b0 + b1 * x, dims=("test_dim",))
        obs = pm.Normal("obs", mu=mu, sigma=sigma, observed=y, dims=("test_dim",))

    m_fgraph, memo = fgraph_from_model(m_old, inlined_views=inline_views)
    assert isinstance(memo[x].owner.op, ModelData)
    assert isinstance(memo[y].owner.op, ModelData)
    assert isinstance(memo[sigma].owner.op, ModelData)
    assert isinstance(memo[b0].owner.op, ModelData)
    mu_inp = memo[mu].owner.inputs[0]
    obs = memo[obs]
    if not inline_views:
        # Add(b0, Mul(FreeRV(b1), x) not Add(Named(b0), Mul(FreeRV(b1), Named(x))
        assert mu_inp.owner.inputs[0] is memo[b0].owner.inputs[0]
        assert mu_inp.owner.inputs[1].owner.inputs[1] is memo[x].owner.inputs[0]
        # ObservedRV(obs, y, *dims) not ObservedRV(obs, Named(y), *dims)
        assert obs.owner.inputs[1] is memo[y].owner.inputs[0]
        # ObservedRV(Normal(..., sigma), ...) not ObservedRV(Normal(..., Named(sigma)), ...)
        assert obs.owner.inputs[0].owner.inputs[-1] is memo[sigma].owner.inputs[0]
    else:
        assert mu_inp.owner.inputs[0] is memo[b0]
        assert mu_inp.owner.inputs[1].owner.inputs[1] is memo[x]
        assert obs.owner.inputs[1] is memo[y]
        assert obs.owner.inputs[0].owner.inputs[-1] is memo[sigma]

    m_new = model_from_fgraph(m_fgraph)

    # The rv-data mapping is preserved
    assert m_new.rvs_to_values[m_new["obs"]] is m_new["y"]

    # Data is still accessible as a model variable
    np.testing.assert_array_equal(m_new["b0"].get_value(), m_old["b0"].get_value())

    # Shared model variables, dim lengths, and rngs are copied and no longer point to the same memory
    assert not same_storage(m_new["x"], x)
    assert not same_storage(m_new["y"], y)
    assert not same_storage(m_new["sigma"], sigma)
    assert not same_storage(m_new["b1"].owner.inputs[0], b1.owner.inputs[0])
    assert not same_storage(m_new.dim_lengths["test_dim"], m_old.dim_lengths["test_dim"])

    # Check they have the same type
    assert m_new["x"].type == x.type
    assert m_new["y"].type == y.type
    assert m_new["sigma"].type == sigma.type
    assert m_new["b1"].owner.inputs[0].type == b1.owner.inputs[0].type
    assert m_new.dim_lengths["test_dim"].type == m_old.dim_lengths["test_dim"].type

    # Updating model shared variables in new model, doesn't affect old one
    with m_new:
        pm.set_data({"x": [100.0, 200.0]}, coords={"test_dim": range(2)})
    assert m_new.dim_lengths["test_dim"].eval() == 2
    assert m_old.dim_lengths["test_dim"].eval() == 3
    np.testing.assert_allclose(pm.draw(m_new["mu"]), [100.0, 200.0])
    np.testing.assert_allclose(pm.draw(m_old["mu"]), [0.0, 1.0, 2.0], atol=1e-6)

    # Check model dim_lengths contains the exact variables used in the graph of RVs
    m_new_size_param = m_new["obs"].owner.inputs[1]
    [m_new_dim_len] = graph_inputs([m_new_size_param])
    assert m_new.dim_lengths["test_dim"] is m_new_dim_len


@config.change_flags(floatX="float64")  # Avoid downcasting Ops in the graph
def test_shared_variable():
    """Test that user defined shared variables (other than RNGs) aren't copied."""
    mu = shared(np.array([1, 2, 3.0]), shape=(None,), name="mu")
    sigma = shared(np.array([1.0]), shape=(1,), name="sigma")
    obs = shared(np.array([1, 2, 3.0]), shape=(3,), name="obs")

    with pm.Model() as m_old:
        test = pm.Normal("test", mu=mu, sigma=sigma, observed=obs)

    assert test.owner.inputs[2] is mu
    assert test.owner.inputs[3] is sigma
    assert m_old.rvs_to_values[test] is obs

    m_new = clone_model(m_old)
    test_new = m_new["test"]
    # Shared Variables are cloned but still point to the same memory
    mu_new, sigma_new = test_new.owner.op.dist_params(test_new.owner)
    obs_new = m_new.rvs_to_values[test_new]
    assert mu_new is not mu
    assert sigma_new is not sigma
    assert obs_new is not obs
    assert mu_new.type == mu.type
    assert sigma_new.type == sigma.type
    assert obs_new.type == obs.type
    assert same_storage(mu, mu_new)
    assert same_storage(sigma, sigma_new)
    assert same_storage(obs, obs_new)


@pytest.mark.parametrize("inline_views", (False, True))
def test_deterministics(inline_views):
    """Test handling of deterministics.

    We don't want Deterministics in the middle of the FunctionGraph, as they would make rewrites cumbersome
    However we want them in the middle of Model.basic_RVs, so they display nicely in graphviz

    There is one edge case that has to be considered, when a Deterministic is just a copy of a RV.
    In that case we don't bother to reintroduce it in between other Model.basic_RVs
    """
    with pm.Model() as m:
        x = pm.Normal("x")
        mu = pm.Deterministic("mu", pm.math.abs(x))
        sigma = pm.math.exp(x)
        pm.Deterministic("sigma", sigma)
        y = pm.Normal("y", mu, sigma)
        # Special case where the Deterministic
        # is a direct view on another model variable
        y_ = pm.Deterministic("y_", y)
        # Just for kicks, make it a double one!
        y__ = pm.Deterministic("y__", y_)
        z = pm.Normal("z", y__)

    # Deterministic mu is in the graph of x to y but not sigma
    assert m["y"].owner.inputs[2] is m["mu"]
    assert m["y"].owner.inputs[3] is not m["sigma"]

    fg, _ = fgraph_from_model(m, inlined_views=inline_views)

    # Check that no Deterministics are in graph of x to y and y to z
    x, y, z, det_mu, det_sigma, det_y_, det_y__ = fg.outputs
    # [Det(mu), Det(sigma)]
    mu = det_mu.owner.inputs[0]
    sigma = det_sigma.owner.inputs[0]
    assert y.owner.inputs[0].owner.inputs[3] is sigma
    assert det_y_ is not det_y__
    assert det_y_.owner.inputs[0] is y
    if not inline_views:
        # FreeRV(y(mu, sigma)) not FreeRV(y(Det(mu), Det(sigma)))
        assert y.owner.inputs[0].owner.inputs[2] is mu
        # FreeRV(z(y)) not FreeRV(z(Det(Det(y))))
        assert z.owner.inputs[0].owner.inputs[2] is y
        # Det(y), not Det(Det(y))
        assert det_y__.owner.inputs[0] is y
    else:
        assert y.owner.inputs[0].owner.inputs[2] is det_mu
        assert z.owner.inputs[0].owner.inputs[2] is det_y__
        assert det_y__.owner.inputs[0] is det_y_

    # Both mu and sigma deterministics are now in the graph of x to y
    m = model_from_fgraph(fg)
    assert m["y"].owner.inputs[2] is m["mu"]
    assert m["y"].owner.inputs[3] is m["sigma"]
    # But not y_* in y to z, since there was no real Op in between
    assert m["z"].owner.inputs[2] is m["y"]
    assert m["y_"].owner.inputs[0] is m["y"]
    assert m["y__"].owner.inputs[0] is m["y"]


@pytest.mark.parametrize("inline_views", (False, True))
def test_deterministic_aliases(inline_views):
    """A Deterministic that only renames another Deterministic, a data variable or a Potential keeps its name.

    Without a view, the alias and the variable it renames would be one object, and one of the
    names would be lost. The renamed variable stays the base, and every alias is a view of it.
    """
    with pm.Model() as m:
        x = pm.Normal("x")
        y = pm.Deterministic("y", x + 1)
        z = pm.Deterministic("z", y)
        pm.Deterministic("w", z)
        data = pm.Data("data", np.ones(3))
        pm.Deterministic("data_alias", data)
        pot = pm.Potential("pot", -(x**2))
        pm.Deterministic("pot_alias", pot)

    fg, _ = fgraph_from_model(m, inlined_views=inline_views)
    m = model_from_fgraph(fg)

    assert sorted(var.name for var in m.deterministics) == [
        "data_alias",
        "pot_alias",
        "w",
        "y",
        "z",
    ]
    assert [var.name for var in m.data_vars] == ["data"]
    assert [var.name for var in m.potentials] == ["pot"]
    assert m["z"].owner.inputs[0] is m["y"]
    assert m["w"].owner.inputs[0] is m["y"]
    assert m["data_alias"].owner.inputs[0] is m["data"]
    assert m["pot_alias"].owner.inputs[0] is m["pot"]


def test_context_error():
    """Test that model_from_fgraph fails when called inside a Model context.

    We can't allow it, because the new Model that's returned would be a child of whatever Model context is active.
    """
    with pm.Model() as m:
        x = pm.Normal("x")

        fg, _ = fgraph_from_model(m)

        new_m = model_from_fgraph(fg)
        new_x = new_m["x"]

    assert new_m.parent is None
    assert x != new_x
    assert m.named_vars == {"x": x}
    assert new_m.named_vars == {"x": new_x}


def test_sub_model_error():
    """Test Error is raised when trying to convert a sub-model to fgraph."""
    with pm.Model() as m:
        x = pm.Beta("x", 1, 1)
        with pm.Model() as sub_m:
            y = pm.Normal("y", x)

    nodes = [v for v in fgraph_from_model(m)[0].toposort() if not isinstance(v.op, ModelVar)]
    assert len(nodes) == 2
    assert isinstance(nodes[0].op, pm.Beta)
    assert isinstance(nodes[1].op, pm.Normal)

    with pytest.raises(ValueError, match="Nested sub-models cannot be converted"):
        fgraph_from_model(sub_m)


@pytest.fixture()
def non_centered_rewrite():
    @node_rewriter(tracks=[ModelFreeRV])
    def non_centered_param(fgraph: FunctionGraph, node):
        """Rewrite that replaces centered normal by non-centered parametrization."""

        rv, value = node.inputs
        name, dims = node.op.name, node.op.dims
        if not isinstance(rv.owner.op, pm.Normal):
            return
        rng, size, loc, scale = rv.owner.inputs

        # Only apply rewrite if size information is explicit
        if rv_size_is_none(size):
            return None

        try:
            is_unit = (
                pt.get_underlying_scalar_constant_value(loc) == 0
                and pt.get_underlying_scalar_constant_value(scale) == 1
            )
        except NotScalarConstantError:
            is_unit = False

        # Nothing to do here
        if is_unit:
            return

        raw_name = f"{name}_raw_"
        raw_norm = pm.Normal.dist(0, 1, size=size, rng=rng)
        raw_norm_value = raw_norm.clone()
        raw_norm_value.name = raw_name
        fgraph.add_input(raw_norm_value)
        raw_norm = model_free_rv(raw_norm, raw_norm_value, node.op.transform, raw_name, *dims)

        new_norm = loc + raw_norm * scale
        new_norm_det = model_deterministic(new_norm, name, *dims)
        fgraph.add_output(new_norm_det)

        return [new_norm]

    return in2out(non_centered_param)


def test_fgraph_rewrite(non_centered_rewrite):
    """Test we can apply a simple rewrite to a PyMC Model."""

    with pm.Model(coords={"subject": range(10)}) as m_old:
        group_mean = pm.Normal("group_mean")
        group_std = pm.HalfNormal("group_std")
        subject_mean = pm.Normal("subject_mean", group_mean, group_std, dims=("subject",))
        obs = pm.Normal("obs", subject_mean, 1, observed=np.zeros(10), dims=("subject",))

    fg, _ = fgraph_from_model(m_old)
    non_centered_rewrite.apply(fg)

    m_new = model_from_fgraph(fg)
    assert m_new.named_vars_to_dims == {
        "subject_mean": ("subject",),
        "subject_mean_raw_": ("subject",),
        "obs": ("subject",),
    }
    assert set(m_new.named_vars) == {
        "group_mean",
        "group_std",
        "subject_mean_raw_",
        "subject_mean",
        "obs",
    }
    assert {rv.name for rv in m_new.free_RVs} == {"group_mean", "group_std", "subject_mean_raw_"}
    assert {rv.name for rv in m_new.observed_RVs} == {"obs"}
    assert {rv.name for rv in m_new.deterministics} == {"subject_mean"}

    with pm.Model() as m_ref:
        group_mean = pm.Normal("group_mean")
        group_std = pm.HalfNormal("group_std")
        subject_mean_raw = pm.Normal("subject_mean_raw_", 0, 1, shape=(10,))
        subject_mean = pm.Deterministic("subject_mean", group_mean + subject_mean_raw * group_std)
        obs = pm.Normal("obs", subject_mean, 1, observed=np.zeros(10))

    np.testing.assert_array_equal(
        pm.draw(m_new["subject_mean_raw_"], draws=7, random_seed=1),
        pm.draw(m_ref["subject_mean_raw_"], draws=7, random_seed=1),
    )

    ip = m_new.initial_point()
    np.testing.assert_equal(
        m_new.compile_logp()(ip),
        m_ref.compile_logp()(ip),
    )


def test_multivariate_transform():
    with pm.Model() as m:
        x = pm.Dirichlet("x", a=[1, 1, 1])
        y, *_ = pm.LKJCholeskyCov("y", n=4, eta=1, sd_dist=pm.Exponential.dist(1))

    new_m = clone_model(m)

    ip = m.initial_point()
    new_ip = new_m.initial_point()
    np.testing.assert_allclose(ip["x_simplex__"], new_ip["x_simplex__"])
    np.testing.assert_allclose(ip["y_cholesky-cov-packed__"], new_ip["y_cholesky-cov-packed__"])
