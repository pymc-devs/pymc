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

"""Turning values into records (:class:`~pymc.sampling.checkpoint.Encoded`) and back.

A record is arrays plus JSON: decoding it runs no code from the record. Classes are named by
their registry key (:mod:`pymc.registry`), and must be registered to be decoded.

What can be recorded:

- ``None``, ``bool``, ``int``, ``float`` and ``str``. Integers outside 64 bits and non-finite
  floats are stored as strings, so the JSON stays strict.
- numpy arrays (not of object dtype) and numpy scalars, with their exact dtype; numpy dtypes.
- tuples, lists and dicts with string keys.
- ``numpy.random.Generator``: its bit generator's state and its seed sequence, so a decoded
  generator continues the same stream, and spawns the same children.
- Instances of registered dataclasses, field by field.
- Instances of other registered classes (components, such as steps), by their constructor
  arguments: every argument of ``__init__`` must be an attribute of the same name, as in
  scikit-learn's ``get_params``.
- Registered classes themselves (as in ``ParamRef.owner``), and named tuples.
- PyTensor variables, by name: decoding resolves them against the model.
- Instances of classes registered with :func:`register_pickled`, as cloudpickle bytes. Only
  legacy step methods need this. Decoding them requires ``allow_pickle=True``.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import types
import typing

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Union

import numpy as np

from pymc.registry import lookup, registry_key
from pymc.sampling.checkpoint import Encoded, JSONValue

if TYPE_CHECKING:
    from pymc.model.core import Model
    from pymc.sampling.spec import RunSpec

__all__ = [
    "PICKLE_FORMAT",
    "NotRecordableError",
    "check_fields",
    "check_recordable",
    "constructor_arguments",
    "decode_value",
    "encode_run_spec",
    "encode_value",
    "register_pickled",
]


PICKLE_FORMAT: Final = "pymc-legacy-pickle/1"

_PICKLED: set[type] = set()

_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


class NotRecordableError(TypeError):
    """A value, or a declared field type, that can't be recorded."""


def register_pickled(cls: type) -> type:
    """Record instances of ``cls`` (and of its subclasses) with cloudpickle.

    Only for objects that can't be recorded as arrays and JSON, such as legacy step methods,
    which hold compiled functions. Decoding them needs ``allow_pickle=True``.
    """
    _PICKLED.add(cls)
    return cls


def _is_pickled(cls: type) -> bool:
    return any(issubclass(cls, pickled) for pickled in _PICKLED)


def _is_registered(cls: type) -> bool:
    try:
        return lookup(*registry_key(cls)) is cls
    except LookupError:
        return False


def _class_ref(cls: type, path: str) -> list[JSONValue]:
    if not _is_registered(cls):
        raise NotRecordableError(
            f"{path}: {cls.__module__}.{cls.__qualname__} isn't registered, so it can't be "
            "recorded; decorate it with pymc.registry.recordable"
        )
    return list(registry_key(cls))


def _is_pytensor_variable(value: Any) -> bool:
    module = type(value).__module__
    if not module.startswith("pytensor"):
        return False
    from pytensor.graph.basic import Variable

    return isinstance(value, Variable)


def constructor_arguments(obj: Any) -> dict[str, Any]:
    """The arguments that rebuild ``obj``: one attribute per parameter of its ``__init__``."""
    cls = type(obj)
    arguments = {}
    for name, parameter in inspect.signature(cls.__init__).parameters.items():
        if name == "self":
            continue
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise NotRecordableError(
                f"{cls.__qualname__}.__init__ takes *{name}; a recordable component needs named "
                "arguments only"
            )
        if not hasattr(obj, name):
            raise NotRecordableError(
                f"{cls.__qualname__} has no attribute {name!r} for its constructor argument "
                f"{name!r}; a recordable component keeps each argument as an attribute"
            )
        arguments[name] = getattr(obj, name)
    return arguments


def encode_value(value: Any) -> Encoded:
    """Record ``value``: its arrays by path, everything else as JSON under ``attrs["value"]``."""
    arrays: dict[str, np.ndarray] = {}
    node = _encode(value, "value", arrays)
    return Encoded(arrays=arrays, attrs={"value": node})


def _encode(value: Any, path: str, arrays: dict[str, np.ndarray]) -> JSONValue:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int) and not isinstance(value, np.generic):
        if _INT64_MIN <= value <= _INT64_MAX:
            return value
        return {"__int__": str(value)}
    if isinstance(value, float) and not isinstance(value, np.generic):
        if math.isfinite(value):
            return value
        return {"__float__": repr(value)}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise NotRecordableError(f"{path}: arrays of object dtype can't be recorded")
        arrays[path] = np.array(value, copy=True)
        return {"__array__": path}
    if isinstance(value, np.generic):
        if isinstance(value, np.object_):
            raise NotRecordableError(f"{path}: object scalars can't be recorded")
        arrays[path] = np.asarray(value)
        return {"__scalar__": path}
    if isinstance(value, np.dtype):
        return {"__dtype__": value.str if value.names is None else str(value.descr)}
    if isinstance(value, np.random.Generator):
        bit_generator = value.bit_generator
        seed_seq = typing.cast(np.random.SeedSequence, bit_generator.seed_seq)  # type: ignore[attr-defined]
        return {
            "__generator__": {
                "state": _encode(bit_generator.state, f"{path}/state", arrays),
                "seed_seq": _encode(seed_seq.state, f"{path}/seed_seq", arrays),
            }
        }
    if isinstance(value, type):
        return {"__class__": _class_ref(value, path)}
    if _is_pickled(type(value)):
        import cloudpickle

        arrays[path] = np.frombuffer(cloudpickle.dumps(value), dtype=np.uint8).copy()
        return {"__pickle__": path, "format": PICKLE_FORMAT}
    if _is_pytensor_variable(value):
        if value.name is None:
            raise NotRecordableError(f"{path}: an unnamed PyTensor variable can't be recorded")
        return {"__var__": value.name}
    if isinstance(value, tuple) and hasattr(value, "_fields"):  # a named tuple
        return {
            "__namedtuple__": _class_ref(type(value), path),
            "items": [
                _encode(v, f"{path}/{name}", arrays) for name, v in zip(value._fields, value)
            ],
        }
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(v, f"{path}/{i}", arrays) for i, v in enumerate(value)]}
    if isinstance(value, list):
        return [_encode(v, f"{path}/{i}", arrays) for i, v in enumerate(value)]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise NotRecordableError(f"{path}: only dicts with string keys can be recorded")
        return {"__dict__": {key: _encode(v, f"{path}/{key}", arrays) for key, v in value.items()}}
    if dataclasses.is_dataclass(value):
        return {
            "__dataclass__": _class_ref(type(value), path),
            "fields": {
                field.name: _encode(getattr(value, field.name), f"{path}/{field.name}", arrays)
                for field in dataclasses.fields(value)
            },
        }
    if _is_registered(type(value)):
        return {
            "__component__": list(registry_key(type(value))),
            "args": {
                name: _encode(argument, f"{path}/{name}", arrays)
                for name, argument in constructor_arguments(value).items()
            },
        }
    raise NotRecordableError(
        f"{path}: a {type(value).__module__}.{type(value).__qualname__} can't be recorded"
    )


def encode_run_spec(spec: RunSpec, **fields: Any) -> Encoded:
    """Record a spec's base fields, with the bundle's fingerprint in place of the bundle.

    ``fields`` are a sampler's own, which it needs to rebuild the spec on a resume.
    """
    return encode_value(
        {
            "description": spec.description,
            "fingerprint": spec.bundle.fingerprint,
            "init_result": spec.init_result,
            "schedule": tuple(spec.schedule),
            "stats": dict(spec.stats),
            "seeds": spec.seeds,
            **fields,
        }
    )


def decode_value(
    encoded: Encoded, *, model: Model | None = None, allow_pickle: bool = False
) -> Any:
    """The value :func:`encode_value` recorded.

    ``model`` resolves recorded PyTensor variables by name. ``allow_pickle`` allows decoding
    values that were recorded with cloudpickle.
    """
    return _Decoder(encoded.arrays, model, allow_pickle).decode(encoded.attrs["value"], "value")


def unpickle(buffer: bytes, format: str) -> Any:
    if format == "pymc-legacy-pickle/1":
        import cloudpickle

        return cloudpickle.loads(buffer)
    raise ValueError(f"Unknown format {format}")  # pragma: no cover


class _Decoder:
    def __init__(self, arrays: Mapping[str, np.ndarray], model: Model | None, allow_pickle: bool):
        self.arrays = arrays
        self.model = model
        self.allow_pickle = allow_pickle

    def variable(self, name: str, path: str) -> Any:
        if self.model is None:
            raise ValueError(f"{path}: decoding the variable {name!r} needs the model")
        for var in self.model.value_vars:
            if var.name == name:
                return var
        try:
            return self.model[name]
        except KeyError:
            raise KeyError(f"{path}: the model has no variable {name!r}") from None

    def decode(self, node: JSONValue, path: str) -> Any:
        if node is None or isinstance(node, bool | int | float | str):
            return node
        if isinstance(node, list):
            return [self.decode(v, f"{path}/{i}") for i, v in enumerate(node)]
        assert isinstance(node, dict), node
        if "__int__" in node:
            return int(typing.cast(str, node["__int__"]))
        if "__float__" in node:
            return float(typing.cast(str, node["__float__"]))
        if "__array__" in node:
            return np.array(self.arrays[typing.cast(str, node["__array__"])], copy=True)
        if "__scalar__" in node:
            return self.arrays[typing.cast(str, node["__scalar__"])][()]
        if "__dtype__" in node:
            return np.dtype(typing.cast(str, node["__dtype__"]))
        if "__generator__" in node:
            spec = typing.cast(dict, node["__generator__"])
            state = self.decode(spec["state"], f"{path}/state")
            seed_seq = np.random.SeedSequence(**self.decode(spec["seed_seq"], f"{path}/seed_seq"))
            bit_generator = getattr(np.random, state["bit_generator"])(seed_seq)
            bit_generator.state = state
            return np.random.Generator(bit_generator)
        if "__class__" in node:
            return lookup(*typing.cast(list, node["__class__"]))
        if "__pickle__" in node:
            if not self.allow_pickle:
                raise PermissionError(
                    f"{path} was recorded with pickle ({node['format']}), and decoding it would "
                    "run code from the record. Pass allow_pickle=True only for records you trust."
                )

            buffer = self.arrays[typing.cast(str, node["__pickle__"])].tobytes()
            format = typing.cast(str, node["format"])
            return unpickle(buffer=buffer, format=format)
        if "__var__" in node:
            return self.variable(typing.cast(str, node["__var__"]), path)
        if "__namedtuple__" in node:
            cls = lookup(*typing.cast(list, node["__namedtuple__"]))
            items = typing.cast(list, node["items"])
            return cls(*(self.decode(v, f"{path}/{i}") for i, v in enumerate(items)))
        if "__tuple__" in node:
            items = typing.cast(list, node["__tuple__"])
            return tuple(self.decode(v, f"{path}/{i}") for i, v in enumerate(items))
        if "__dict__" in node:
            entries = typing.cast(dict, node["__dict__"])
            return {key: self.decode(v, f"{path}/{key}") for key, v in entries.items()}
        if "__dataclass__" in node:
            cls = lookup(*typing.cast(list, node["__dataclass__"]))
            obj: Any = object.__new__(cls)
            # Restored field by field, as recorded: neither __init__ nor __post_init__ runs
            for name, v in typing.cast(dict, node["fields"]).items():
                object.__setattr__(obj, name, self.decode(v, f"{path}/{name}"))
            return obj
        if "__component__" in node:
            cls = lookup(*typing.cast(list, node["__component__"]))
            args = typing.cast(dict, node["args"])
            return cls(**{name: self.decode(v, f"{path}/{name}") for name, v in args.items()})
        raise ValueError(f"{path}: unknown record node {sorted(node)}")


# Declared field types


_LEAF_TYPES: Final = (
    type(None),
    bool,
    int,
    float,
    str,
    np.ndarray,
    np.generic,
    np.dtype,
    np.random.Generator,
)


def _check_hint(hint: Any, where: str) -> None:
    if hint is Any:
        raise NotRecordableError(f"{where} is typed Any; declare a type that can be recorded")
    if isinstance(hint, typing.TypeVar):
        return  # checked through the class that binds it, such as Step.Params
    origin = typing.get_origin(hint)
    if origin is typing.ClassVar:
        return
    if origin in (Union, types.UnionType):
        for arg in typing.get_args(hint):
            _check_hint(arg, where)
        return
    if origin is not None:
        from pymc.step_methods.params import ParamField, SignalField

        if origin in (ParamField, SignalField, tuple, list, dict, Sequence, Mapping):
            for arg in typing.get_args(hint):
                if arg is not Ellipsis:
                    _check_hint(arg, where)
            return
        if isinstance(origin, type) and issubclass(origin, np.ndarray | np.dtype):
            return
        hint = origin
    if not isinstance(hint, type):
        raise NotRecordableError(f"{where}: {hint!r} isn't a recordable type")
    if issubclass(hint, _LEAF_TYPES) or _is_registered(hint) or _is_pickled(hint):
        return
    if issubclass(hint, Callable):  # type: ignore[arg-type]
        raise NotRecordableError(f"{where} holds a callable, which can't be recorded")
    raise NotRecordableError(
        f"{where}: {hint.__module__}.{hint.__qualname__} isn't recordable; register it with "
        "pymc.registry.recordable"
    )


def check_fields(cls: type) -> None:
    """Raise if a field ``cls`` declares has a type that can't be recorded."""
    if _is_pickled(cls):
        return
    if not _is_registered(cls):
        raise NotRecordableError(f"{cls.__module__}.{cls.__qualname__} isn't registered")
    try:
        hints = typing.get_type_hints(cls)
    except NameError as err:
        raise NotRecordableError(
            f"The field types of {cls.__qualname__} can't be resolved: {err}"
        ) from err
    names = (
        [field.name for field in dataclasses.fields(cls)]
        if dataclasses.is_dataclass(cls)
        else hints
    )
    for name in names:
        _check_hint(hints[name], f"{cls.__qualname__}.{name}")


def check_recordable(step: Any, schedule: Sequence[Any] = ()) -> None:
    """Raise if a run with ``step`` and ``schedule`` couldn't be checkpointed.

    It runs before anything is compiled: it records the step's constructor arguments and the
    schedule's phases, adapters and stop conditions, and checks the field types the step's
    ``State``, ``Params`` and ``Signals`` classes declare.
    """
    encode_value(step)
    encode_value(tuple(schedule))
    for cls in (step.State, step.Params, step.Signals):
        check_fields(cls)
