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

from pytensor.tensor import TensorVariable

import pymc as pm

from pymc.backends.ndarray import NDArray
from pymc.blocking import RaveledVars
from pymc.bundles.base import RawDraws
from pymc.bundles.model import (
    GradBundle,
    LogpBundle,
    ModelBundle,
    ModelBundleCache,
    PriorLikelihoodBundle,
)
from pymc.model.transform.conditioning import remove_value_transforms
from pymc.step_methods.base import Requirements, SpaceMismatchError, check_space


@pytest.fixture
def model():
    with pm.Model(coords={"g": ["a", "b", "c"]}) as model:
        data = pm.Data("data", np.array([1.0, 2.0]))
        scale = pm.Data("scale", np.array([1.0, 2.0, 3.0]), dims="g")
        x = pm.Normal("x", dims="g")
        s = pm.HalfNormal("s")
        pm.Deterministic("d", (x * scale).sum() * s)
        pm.Normal("y", x.sum(), s, observed=data)
    return model


@pytest.fixture
def mixed_model():
    with pm.Model() as model:
        pm.Uniform("u", 0, 1, default_transform=None)
        pm.Poisson("k", 2.0)
        pm.MvNormal("mv", np.zeros(2), np.eye(2))
    return model


def points(model, n=3, seed=1):
    rng = np.random.default_rng(seed)
    ip = model.initial_point()
    for _ in range(n):
        yield {
            name: np.asarray(value + rng.normal(size=np.shape(value))) for name, value in ip.items()
        }


def ravel(model, point, space=None):
    names = [v.name for v in (model.value_vars if space is None else space.vars)]
    return np.concatenate([np.ravel(point[name]) for name in names])


def test_space_layout(model, mixed_model):
    space = LogpBundle.build(model).space
    assert [(v.name, v.shape, v.start, v.transform) for v in space.vars] == [
        ("x", (3,), 0, None),
        ("s_log__", (), 3, "log"),
    ]
    assert space.ndim == 4 and space.jacobian
    space = ModelBundleCache(mixed_model).space(tuple(mixed_model.value_vars))
    u, k, mv = space.vars
    assert u.constrained and not u.discrete and u.transform is None
    assert k.discrete and not k.constrained
    assert (u.ndim_supp, k.ndim_supp, mv.ndim_supp) == (0, 0, 1)


def test_check_space(mixed_model):
    space = ModelBundleCache(mixed_model).space(tuple(mixed_model.value_vars))
    check_space(Requirements(), space)
    with pytest.raises(SpaceMismatchError, match=r"\['u'\] are bounded"):
        check_space(Requirements(space="unconstrained"), space)
    with pytest.raises(SpaceMismatchError, match=r"\['k'\] are discrete"):
        check_space(Requirements(values="continuous"), space)
    with pytest.raises(SpaceMismatchError, match="needs a gradient"):
        check_space(Requirements(gradient=True), space)
    with pytest.raises(SpaceMismatchError, match="discrete variables only"):
        check_space(Requirements(values="discrete"), space)


@pytest.mark.parametrize("transform", [None, remove_value_transforms])
def test_fields_match_the_model(model, transform):
    cache = ModelBundleCache(model, transform=transform)
    target = cache.model
    logp_fn, dlogp_fn = target.compile_logp(), target.compile_dlogp()
    prior_fn, loglik_fn = target.compile_fn(target.varlogp), target.compile_fn(target.datalogp)
    # By RVs of the model before the transform, in their order
    logp_bundle = cache.get(LogpBundle, model.free_RVs)
    assert logp_bundle.space.vars[0].name == "x"
    logp_dlogp = cache.get(GradBundle).logp_dlogp
    prior_loglik = cache.get(PriorLikelihoodBundle).prior_loglik
    for point in points(target):
        if transform is not None:
            point["s"] = np.abs(point["s"])
        np.testing.assert_allclose(
            logp_bundle.logp(ravel(target, point, logp_bundle.space)), logp_fn(point)
        )
        x = ravel(target, point)
        value, grad = logp_dlogp(x)
        np.testing.assert_allclose(value, logp_fn(point))
        np.testing.assert_allclose(grad, dlogp_fn(point))
        prior, loglik = prior_loglik(x)
        np.testing.assert_allclose(prior, prior_fn(point))
        np.testing.assert_allclose(loglik, loglik_fn(point))


def test_cond_holds_the_other_blocks(model):
    bundle = LogpBundle.build(model, [model["x"]])
    point = next(points(model))
    cond = RaveledVars(np.ravel(point["s_log__"]), (("s_log__", (), 1, np.dtype("float64")),))
    np.testing.assert_allclose(bundle.logp(point["x"], cond), model.compile_logp()(point))
    with pytest.raises(ValueError, match="cond"):
        bundle.logp(point["x"])


def test_postprocessing_matches_ndarray(model):
    bundle = LogpBundle.build(model)
    trace = NDArray(model=model)
    pts = list(points(model))
    raw = RawDraws(
        chain=1,
        draw_start=5,
        phase="tune",
        warmup=True,
        structure=None,
        space="unconstrained_raveled",
        values={"position": np.stack([ravel(model, p) for p in pts])},
        stats={"accept": np.ones(len(pts))},
    )
    batch = bundle.postprocess(raw)
    assert (batch.chain, batch.draw_start, batch.phase, batch.warmup) == (1, 5, "tune", True)
    assert list(batch.values) == ["x", "s", "d"]
    for i, point in enumerate(pts):
        expected = dict(zip(trace.varnames, trace.fn(**point)))
        for name, values in batch.values.items():
            np.testing.assert_array_equal(values[i], expected[name])
    layout = bundle.output_layout()
    assert layout.vars["x"].dims == ("g",) and layout.vars["x"].shape == (3,)
    np.testing.assert_array_equal(layout.coords["g"], ["a", "b", "c"])
    np.testing.assert_array_equal(layout.data["observed_data"]["y"], [1.0, 2.0])
    np.testing.assert_array_equal(layout.data["constant_data"]["scale"], [1.0, 2.0, 3.0])
    assert layout.dims["scale"] == ("g",)


def test_fingerprint(model):
    first = LogpBundle.build(model).fingerprint
    assert LogpBundle.build(model).fingerprint == first
    assert GradBundle.build(model).fingerprint != first
    with model:
        pm.set_data({"data": np.array([3.0, 4.0])})
    assert LogpBundle.build(model).fingerprint != first


def test_compiled_once_and_graphs_shared(model, monkeypatch):
    calls = []
    original = type(model).logp

    def counting_logp(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(model), "logp", counting_logp)
    cache = ModelBundleCache(model)
    logp_bundle = cache.get(LogpBundle)
    grad_bundle = cache.get(GradBundle)
    assert len(calls) == 1  # the logp graph is built once, for both
    assert cache.get(LogpBundle) is logp_bundle
    assert cache.n_compiled == 2

    class Combined(GradBundle, LogpBundle):
        pass

    combined = cache.get(Combined)
    assert isinstance(combined, GradBundle) and isinstance(combined, LogpBundle)
    assert combined.logp is logp_bundle.logp and combined.logp_dlogp is grad_bundle.logp_dlogp
    assert cache.n_compiled == 2
    assert set(combined.functions) == {"logp", "logp_dlogp", "point_fn"}


def test_model_bundle_holds_the_transformed_model(model):
    bundle = ModelBundle.build(model, transform=remove_value_transforms)
    assert bundle.model is not model
    assert sorted(v.name for v in bundle.model.value_vars) == ["s", "x"]
    assert set(bundle.functions) == {"point_fn"}


def test_clone_has_independent_functions(model):
    bundle = LogpBundle.build(model)
    clone = bundle.clone()
    assert clone.logp is not bundle.logp and clone.logp.fn is not bundle.logp.fn
    x = ravel(model, next(points(model)))
    assert clone.logp(x) == bundle.logp(x)


def test_vars_by_rv_or_name(model):
    cache = ModelBundleCache(model)
    assert cache.get(LogpBundle, [model["s"]]) is cache.get(LogpBundle, ["s_log__"])
    with pytest.raises(ValueError, match="isn't a free variable"):
        cache.get(LogpBundle, ["d"])
    restricted = cache.restrict([model["x"]])
    assert [v.name for v in restricted.resolve(None)] == ["x"]
    with pytest.raises(ValueError, match="outside"):
        restricted.get(LogpBundle, [model["s"]])
    assert isinstance(restricted.resolve(None)[0], TensorVariable)
