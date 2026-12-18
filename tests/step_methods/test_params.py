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
import dataclasses
import pickle

import numpy as np
import pytest

from pymc.step_methods.params import (
    Param,
    ParamField,
    ParamRef,
    Signal,
    SignalField,
    SignalRef,
    param_field,
    signal_field,
)


class HMCParams(Param):
    step_size: ParamField[float]
    max_treedepth: ParamField[int] = param_field(default=10)


class NUTSParams(HMCParams):
    step_size: ParamField[float] = param_field(default=0.25)  # re-declared with a default


class HMCSignals(Signal):
    accept_stat: SignalField[float]
    position: SignalField[np.ndarray] = signal_field(default=None)


@pytest.mark.parametrize(
    "cls, ref_type, kwargs",
    [(HMCParams, ParamRef, {"step_size": 0.5}), (HMCSignals, SignalRef, {"accept_stat": 0.5})],
)
def test_class_access_gives_ref_and_instance_access_gives_value(cls, ref_type, kwargs):
    (name, value) = next(iter(kwargs.items()))
    ref = getattr(cls, name)
    assert isinstance(ref, ref_type)
    assert ref == ref_type(cls, name)

    instance = cls(**kwargs)
    assert getattr(instance, name) == value
    assert ref.get(instance) == value


@pytest.mark.parametrize("instance", [HMCParams(step_size=0.5), HMCSignals(accept_stat=0.5)])
def test_frozen_replace_and_pickle(instance):
    name = dataclasses.fields(instance)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, name, 1.0)
    assert getattr(dataclasses.replace(instance, **{name: 1.0}), name) == 1.0
    assert pickle.loads(pickle.dumps(instance)) == instance


def test_defaults_and_redeclared_inherited_field():
    assert HMCParams(step_size=0.5).max_treedepth == 10
    params = NUTSParams()
    assert params.step_size == 0.25
    assert params.max_treedepth == 10
    # A reference through the subclass names the same field, with the subclass as owner
    assert NUTSParams.max_treedepth == ParamRef(NUTSParams, "max_treedepth")


@pytest.mark.parametrize("base, field_type", [(Param, ParamField), (Signal, SignalField)])
def test_decorating_a_subclass_raises(base, field_type):
    with pytest.raises(TypeError):

        @dataclasses.dataclass(frozen=True)
        class Decorated(base):
            x: field_type[int]


@pytest.mark.parametrize(
    "cls, ref_type, name", [(HMCParams, ParamRef, "step_size"), (HMCSignals, SignalRef, "position")]
)
def test_ref_to(cls, ref_type, name):
    assert cls.ref_to(name) == ref_type(cls, name)
    with pytest.raises(AttributeError, match="no field 'nope'"):
        cls.ref_to("nope")
