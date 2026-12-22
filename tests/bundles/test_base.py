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
import pickle

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from pymc.blocking import DictToArrayBijection, RaveledVars
from pymc.bundles.base import CompiledBundle, ModelSpace, VarSpace


def make_space():
    return ModelSpace(
        vars=(
            VarSpace(
                name="mu",
                shape=(2, 3),
                dtype=np.dtype("float64"),
                start=0,
                transform=None,
                constrained=False,
                discrete=False,
            ),
            VarSpace(
                name="sigma_log__",
                shape=(),
                dtype=np.dtype("float64"),
                start=6,
                transform="log",
                constrained=False,
                discrete=False,
            ),
        ),
        jacobian=True,
    )


def test_layout():
    space = make_space()
    mu, sigma = space.vars
    assert (mu.size, sigma.size) == (6, 1)
    assert (mu.slice, sigma.slice) == (slice(0, 6), slice(6, 7))
    assert space.ndim == 7


def test_non_contiguous_layout_raises():
    (mu, sigma) = make_space().vars
    with pytest.raises(ValueError, match="'sigma_log__' starts at 6"):
        ModelSpace(vars=(sigma, mu), jacobian=True)


def test_equal_when_built_twice_and_pickles():
    space = make_space()
    assert space == make_space()
    assert hash(space) == hash(make_space())
    assert pickle.loads(pickle.dumps(space)) == space


def test_ravel_and_unravel():
    space = ModelSpace(
        vars=(
            VarSpace(
                name="n",
                shape=(2,),
                dtype=np.dtype("int64"),
                start=0,
                transform=None,
                constrained=False,
                discrete=True,
            ),
            VarSpace(
                name="mu",
                shape=(2, 3),
                dtype=np.dtype("float32"),
                start=2,
                transform=None,
                constrained=False,
                discrete=False,
            ),
        ),
        jacobian=True,
    )
    point = {
        "mu": np.arange(6, dtype="float32").reshape(2, 3),
        "n": np.array([7, 8]),
        "other": np.array(1.0),  # outside the space: ignored
    }
    x = space.ravel(point)
    np.testing.assert_array_equal(x, [7, 8, 0, 1, 2, 3, 4, 5])
    assert x.dtype == np.result_type("int64", "float32")

    back = space.unravel(x)
    assert list(back) == ["n", "mu"]
    for name in back:
        np.testing.assert_array_equal(back[name], point[name])
        assert back[name].dtype == point[name].dtype
    back["mu"][0, 0] = -1
    assert x[2] == 0  # the values are copies


def test_point_map_info_works_with_dict_to_array_bijection():
    space = make_space()
    point = {"mu": np.arange(6.0).reshape(2, 3), "sigma_log__": np.array(0.5)}
    raveled = DictToArrayBijection.map(point)
    assert raveled.point_map_info == space.point_map_info()

    flat = np.arange(7.0)
    back = DictToArrayBijection.rmap(RaveledVars(flat, space.point_map_info()))
    np.testing.assert_array_equal(back["mu"], flat[space.vars[0].slice].reshape(2, 3))
    np.testing.assert_array_equal(back["sigma_log__"], flat[space.vars[1].slice].reshape(()))


class _Bundle(CompiledBundle):
    @classmethod
    def build(cls, model, vars=None, *, transform=None, compile_kwargs=None):
        raise NotImplementedError

    def postprocess(self, raw):
        raise NotImplementedError

    def output_layout(self):
        raise NotImplementedError


@dataclass(frozen=True)
class LogpBundle(_Bundle):
    space: ModelSpace
    fingerprint: str
    logp: Callable[[np.ndarray], float]


def test_functions_are_the_callable_fields():
    def logp(x):
        return -0.5 * float(x @ x)

    bundle = LogpBundle(space=make_space(), fingerprint="f", logp=logp)
    assert bundle.functions == {"logp": logp}


def test_functions_needs_a_dataclass():
    with pytest.raises(TypeError, match="must override functions"):
        _Bundle().functions
