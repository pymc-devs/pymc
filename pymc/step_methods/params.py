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

"""Typed parameters and signals that couple a step to its adapters.

A step declares what adapters may tune (a :class:`Param` subclass) and what it reports to them
after each iteration (a :class:`Signal` subclass). Subclasses become frozen dataclasses without
the decorator. Accessing a field on the class gives a typed reference to it
(:class:`ParamRef`, :class:`SignalRef`); accessing it on an instance gives its value.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys

from collections.abc import Iterable
from dataclasses import MISSING, dataclass
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar, dataclass_transform, overload

from pymc.registry import recordable, register

__all__ = [
    "Param",
    "ParamField",
    "ParamRef",
    "Signal",
    "SignalField",
    "SignalRef",
    "param_field",
    "signal_field",
]


OwnerT = TypeVar("OwnerT")
FieldT = TypeVar("FieldT")


if sys.version_info >= (3, 14):
    import annotationlib

    def _own_annotation_names(cls: type) -> Iterable[str]:
        return annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF)

else:

    def _own_annotation_names(cls: type) -> Iterable[str]:
        return inspect.get_annotations(cls)


def _install_fields(cls: type, descriptor: type[ParamField | SignalField]) -> None:
    """Turn ``cls`` into a frozen dataclass, then put a descriptor on it for each field.

    The dataclass must come first: a descriptor present while ``dataclass`` runs would be taken
    for the field's default.
    """
    for name in _own_annotation_names(cls):
        # A re-declared inherited field must not take its parent's descriptor as its default
        if name not in cls.__dict__:
            setattr(cls, name, dataclasses.field())
    dataclass(frozen=True)(cls)
    for f in dataclasses.fields(cls):  # type: ignore[arg-type]
        setattr(cls, f.name, descriptor(f.name))


def _check_field_name(cls: type, name: str) -> None:
    if name not in getattr(cls, "__dataclass_fields__", {}):
        raise AttributeError(f"{cls.__qualname__} has no field {name!r}")


@recordable
@dataclass(frozen=True)
class ParamRef(Generic[OwnerT, FieldT]):
    """A reference to a field of a :class:`Param` subclass."""

    owner: type[OwnerT]  # the class the reference was taken from
    name: str  # the field

    def get(self, params: OwnerT) -> FieldT:
        return getattr(params, self.name)


class ParamField(Generic[FieldT]):
    """The descriptor that wraps a field of a :class:`Param` subclass.

    Annotate a field as ``ParamField[float]``. On the class, it gives a ``ParamRef``; on an
    instance, the value, read from the instance's ``__dict__`` without reaching ``__get__``.
    """

    def __init__(self, name: str):
        self.name = name

    @overload
    def __get__(self, obj: None, owner: type[OwnerT]) -> ParamRef[OwnerT, FieldT]: ...
    @overload
    def __get__(self, obj: OwnerT, owner: type[OwnerT]) -> FieldT: ...
    def __get__(self, obj, owner):
        return ParamRef(owner, self.name)  # only reached on class access

    if TYPE_CHECKING:
        # Tells type checkers that __init__ takes a FieldT. At run time, a __set__ would make this a
        # data descriptor, and every instance read would go through __get__.
        def __set__(self, obj: object, value: FieldT) -> None: ...


def param_field(*, default: Any = MISSING, **kwargs: Any) -> Any:
    """Declare a field of a :class:`Param` subclass; takes the arguments of ``dataclasses.field``."""
    return dataclasses.field(default=default, **kwargs)


@dataclass_transform(frozen_default=True, field_specifiers=(param_field,))
class Param:
    """Base class of a step's tunable parameters.

    Subclasses are frozen dataclasses; don't decorate them with ``@dataclass``.
    """

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        _install_fields(cls, ParamField)
        register(cls)

    @classmethod
    def ref_to(cls, name: str) -> ParamRef[Self, Any]:
        """A reference to the field ``name``, known only at run time; raises if there is none."""
        _check_field_name(cls, name)
        return ParamRef(cls, name)


@recordable
@dataclass(frozen=True)
class SignalRef(Generic[OwnerT, FieldT]):
    """A reference to a field of a :class:`Signal` subclass."""

    owner: type[OwnerT]
    name: str

    def get(self, signals: OwnerT) -> FieldT:
        return getattr(signals, self.name)


class SignalField(Generic[FieldT]):
    """The descriptor that wraps a field of a :class:`Signal` subclass; see :class:`ParamField`."""

    def __init__(self, name: str):
        self.name = name

    @overload
    def __get__(self, obj: None, owner: type[OwnerT]) -> SignalRef[OwnerT, FieldT]: ...
    @overload
    def __get__(self, obj: OwnerT, owner: type[OwnerT]) -> FieldT: ...
    def __get__(self, obj, owner):
        return SignalRef(owner, self.name)

    if TYPE_CHECKING:

        def __set__(self, obj: object, value: FieldT) -> None: ...


def signal_field(*, default: Any = MISSING, **kwargs: Any) -> Any:
    """Declare a field of a :class:`Signal` subclass; takes the arguments of ``dataclasses.field``."""
    return dataclasses.field(default=default, **kwargs)


@dataclass_transform(frozen_default=True, field_specifiers=(signal_field,))
class Signal:
    """Base class of what a step reports to adapters after each iteration.

    Subclasses are frozen dataclasses; don't decorate them with ``@dataclass``.
    """

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        _install_fields(cls, SignalField)
        register(cls)

    @classmethod
    def ref_to(cls, name: str) -> SignalRef[Self, Any]:
        """A reference to the field ``name``, known only at run time; raises if there is none."""
        _check_field_name(cls, name)
        return SignalRef(cls, name)
