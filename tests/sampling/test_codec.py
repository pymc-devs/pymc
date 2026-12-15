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
import json

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

import pymc as pm

from pymc.sampling.codec import (
    NotRecordableError,
    check_recordable,
    decode_value,
    encode_value,
    register_pickled,
)
from pymc.step_methods.base import Requirements, Stat, Step, StepState
from pymc.step_methods.params import Param, ParamField, Signal, SignalField
from pymc.tuning.schedule import Iterations, Phase, PhaseProgress


def roundtrip(value, **kwargs):
    encoded = encode_value(value)
    json.dumps(encoded.attrs, allow_nan=False)  # strict JSON
    return decode_value(encoded, **kwargs)


class RWParams(Param):
    scale: ParamField[np.ndarray]


class RWSignals(Signal):
    accept: SignalField[float]


@dataclass(frozen=True)
class RWState(StepState[RWParams]):
    logp: float | None = None


class RW(Step[RWState, Any, RWParams, RWSignals]):
    State, Params, Signals = RWState, RWParams, RWSignals
    stats = {"accept": Stat(np.float64)}
    requirements = Requirements()

    def __init__(self, vars=None, *, target=0.3):
        super().__init__(vars)
        self.target = target

    def default_params(self, bundle, init_result):
        return RWParams(scale=np.ones(1))

    def default_init(self):
        raise NotImplementedError

    def default_adapters(self):
        return ()

    def init(self, state, bundle):
        return state

    def transition(self, state, bundle):
        raise NotImplementedError


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        3,
        -(2**70),
        2**127,
        1.5,
        "text",
        [1, "a", None],
        (1, (2, 3)),
        {"a": 1, "b": [2.5]},
    ],
)
def test_builtin_roundtrip(value):
    assert roundtrip(value) == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_floats(value):
    out = roundtrip(value)
    assert out == value or (np.isnan(out) and np.isnan(value))


def test_tuple_and_list_are_kept_apart():
    assert isinstance(roundtrip((1, 2)), tuple)
    assert isinstance(roundtrip([1, 2]), list)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int8", "uint64", "bool", "complex128"])
def test_arrays_and_scalars_keep_their_dtype(dtype):
    array = np.arange(6).reshape(2, 3).astype(dtype)
    out = roundtrip(array)
    assert out.dtype == array.dtype
    np.testing.assert_array_equal(out, array)
    scalar = array.flat[1]
    out = roundtrip(scalar)
    assert type(out) is type(scalar) and out == scalar
    assert roundtrip(np.dtype(dtype)) == np.dtype(dtype)


def test_arrays_are_copied():
    array = np.zeros(3)
    encoded = encode_value(array)
    array[0] = 1
    assert decode_value(encoded)[0] == 0


@pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.MT19937, np.random.Philox])
def test_generator_continues_and_spawns_the_same(bit_generator):
    rng = np.random.Generator(bit_generator(np.random.SeedSequence(123, spawn_key=(4,))))
    rng.normal(size=3)
    rng.spawn(2)
    copy = roundtrip(rng)
    np.testing.assert_array_equal(copy.normal(size=5), rng.normal(size=5))
    assert copy.bit_generator.seed_seq.n_children_spawned == 2
    np.testing.assert_array_equal(copy.spawn(1)[0].normal(size=3), rng.spawn(1)[0].normal(size=3))


def test_state_with_nested_params():
    state = RWState(
        position=np.arange(3.0),
        params=RWParams(scale=np.ones(3, dtype="float32")),
        rng=np.random.default_rng(1),
        logp=-1.5,
    )
    out = roundtrip(state)
    assert type(out) is RWState and type(out.params) is RWParams
    np.testing.assert_array_equal(out.position, state.position)
    assert out.params.scale.dtype == np.float32
    assert out.logp == -1.5 and out.iteration == 0 and out.cond is None
    assert out.rng.random() == state.rng.random()


def test_refs_and_schedule():
    phases = (
        Phase("tune", until=Iterations(10) | Iterations(20)),
        Phase("sample", until=Iterations(5), warmup=False),
    )
    assert roundtrip(phases) == phases
    assert roundtrip(RWParams.scale) == RWParams.scale
    assert roundtrip(PhaseProgress(1, 3, 0.5)) == PhaseProgress(1, 3, 0.5)


def test_component_with_variables():
    with pm.Model() as model:
        pm.Normal("x")
        pm.HalfNormal("s")
    step = RW(vars=model.value_vars, target=0.5)
    out = roundtrip(step, model=model)
    assert type(out) is RW and out.target == 0.5
    assert out.vars == tuple(model.value_vars)
    with pytest.raises(ValueError, match="needs the model"):
        roundtrip(step)


def test_not_recordable():
    with pytest.raises(NotRecordableError, match="object dtype"):
        encode_value(np.array([None]))
    with pytest.raises(NotRecordableError, match="string keys"):
        encode_value({1: 2})

    class Unregistered:
        pass

    with pytest.raises(NotRecordableError, match="Unregistered"):
        encode_value(Unregistered())

    class MissingAttribute(RW):
        def __init__(self, vars=None, *, hidden=1):
            super().__init__(vars)

    with pytest.raises(NotRecordableError, match="no attribute 'hidden'"):
        encode_value(MissingAttribute())


class Opaque:
    def __init__(self, value):
        self.value = value


register_pickled(Opaque)


def test_pickle_gate():
    encoded = encode_value({"inner": Opaque(3)})
    with pytest.raises(PermissionError, match="allow_pickle"):
        decode_value(encoded)
    assert decode_value(encoded, allow_pickle=True)["inner"].value == 3


def test_check_recordable():
    check_recordable(RW(), [Phase("tune", until=Iterations(3))])

    @dataclass(frozen=True)
    class AnyState(StepState[RWParams]):
        extra: Any = None

    class AnyStep(RW):
        State = AnyState

    with pytest.raises(NotRecordableError, match="typed Any"):
        check_recordable(AnyStep())

    @dataclass(frozen=True)
    class FnState(StepState[RWParams]):
        fn: "np.ufunc | None" = None

    class FnStep(RW):
        State = FnState

    with pytest.raises(NotRecordableError, match="holds a callable"):
        check_recordable(FnStep())
