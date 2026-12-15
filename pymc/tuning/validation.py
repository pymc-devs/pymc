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

"""Checks that a schedule fits the step it tunes, before anything is compiled.

The checks below refer to these rules by number:

1. every adapter's ``param`` is a field of its step's ``Params`` (or of a class it inherits
   from) of the adapter's ``ValueT``;
2. every ``SignalRef`` among an adapter's fields is a field of its step's ``Signals`` of the
   type the adapter declares;
3. every block an ``OnBlock`` names is a block of the step being sampled;
4. a phase has at most one adapter per hyperparameter;
5. an adapter valid only during warmup isn't in a phase with ``warmup=False``, unless the phase
   sets ``allow_invalid_adaptation``;
6. run-scoped stop conditions are only used with samplers that can evaluate them;
7. an adapter that needs an approximation is in the first phase that tunes its hyperparameter,
   and initialization provides one;
8. every phase is bounded.
"""

from __future__ import annotations

import inspect
import types
import typing

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeVar, Union, get_args, get_origin

from pymc.step_methods.params import ParamField, ParamRef, SignalField, SignalRef
from pymc.tuning.adaptation import Adapter, OnBlock
from pymc.tuning.schedule import Phase

if TYPE_CHECKING:
    from pymc.initial_point.base import InitStrategy
    from pymc.sampling.base import SampleRequest
    from pymc.sampling.spec import SamplerCapabilities
    from pymc.step_methods.base import Step

__all__ = [
    "ScheduleError",
    "check_binding",
    "check_schedule",
    "reject_schedule_conflicts",
]


class ScheduleError(ValueError):
    """A schedule doesn't fit the step, the initialization or the sampler."""


def _name(adapter: Adapter) -> str:
    return type(adapter).__qualname__


def _hints(cls: type) -> dict[str, Any]:
    try:
        return typing.get_type_hints(cls)
    except NameError:  # an annotation only a type checker can resolve: nothing to compare
        return {}


def _field_type(owner: type, name: str, descriptor: type) -> Any:
    """The value type of field ``name`` of a Param or Signal class: ``T`` in ``ParamField[T]``."""
    hint = _hints(owner).get(name, Any)
    if get_origin(hint) is descriptor:
        return get_args(hint)[0]
    return hint


def _erase(tp: Any) -> Any:
    if get_origin(tp) in (Union, types.UnionType):
        return frozenset(_erase(arg) for arg in get_args(tp))
    return get_origin(tp) or tp


def _compatible(declared: Any, field: Any) -> bool:
    """Whether a field of type ``field`` is what an adapter declares; unknown types pass."""
    if declared is Any or field is Any or isinstance(declared, TypeVar):
        return True
    return declared == field or _erase(declared) == _erase(field)


def _value_type(cls: type) -> Any:
    """The adapter class's ``ValueT``, from its generic bases; ``Any`` when it leaves it open."""

    def search(klass: type, substitutions: dict[Any, Any]) -> Any:
        for base in getattr(klass, "__orig_bases__", ()):
            origin = get_origin(base) or base
            args = tuple(substitutions.get(arg, arg) for arg in get_args(base))
            if origin is Adapter:
                return args[0] if args else Any
            if isinstance(origin, type) and issubclass(origin, Adapter):
                found = search(origin, dict(zip(getattr(origin, "__parameters__", ()), args)))
                if found is not None:
                    return found
        return None

    found = search(cls, {})
    return Any if found is None or isinstance(found, TypeVar) else found


def _check_ref(
    adapter: Adapter, label: str, ref: ParamRef | SignalRef, target: type, declared: Any
) -> None:
    kind = "Params" if isinstance(ref, ParamRef) else "Signals"
    descriptor = ParamField if isinstance(ref, ParamRef) else SignalField
    if not (isinstance(ref.owner, type) and issubclass(target, ref.owner)):
        raise ScheduleError(
            f"{_name(adapter)}.{label} refers to {ref.owner.__qualname__}.{ref.name}, "
            f"which isn't a field of the step's {kind}, {target.__qualname__}"
        )
    if ref.name not in getattr(ref.owner, "__dataclass_fields__", {}):
        raise ScheduleError(
            f"{_name(adapter)}.{label}: {ref.owner.__qualname__} has no field {ref.name!r}"
        )
    field = _field_type(ref.owner, ref.name, descriptor)
    if not _compatible(declared, field):
        raise ScheduleError(
            f"{_name(adapter)}.{label} needs a field of type {declared!r}, but "
            f"{ref.owner.__qualname__}.{ref.name} is {field!r}"
        )


def check_binding(adapter: Adapter, step_cls: type[Step]) -> None:
    """Check that ``adapter`` can tune a step of class ``step_cls``.

    An adapter names what it tunes and what it reads with references: ``param`` is a
    :class:`~pymc.step_methods.params.ParamRef`, and each of its inputs is a field holding a
    :class:`~pymc.step_methods.params.SignalRef`. Each reference must be taken from
    ``step_cls.Params`` (for ``param``) or ``step_cls.Signals`` (for an input), or from a class
    they inherit from, and name one of its fields. That field's annotation must match the type
    the adapter declares: ``ValueT`` in ``Adapter[ValueT, ...]`` for ``param``, and ``T`` in
    ``SignalRef[..., T]`` for an input.

    Types match when they are equal once their arguments are dropped, so ``list[int]`` matches
    ``list[float]``, but ``int`` doesn't match ``float``. A type that is missing, ``Any`` or a
    type variable matches any type. So do all of a class's annotations when any one of them can't
    be resolved at runtime, such as a name imported only for type checkers. An adapter that
    declares no types is therefore only checked for its references.

    Raises
    ------
    ScheduleError
        If ``param`` isn't a ``ParamRef``, if a reference isn't to a field of the step's
        ``Params`` or ``Signals``, or if that field's type doesn't match the adapter's.
    """
    if not isinstance(adapter.param, ParamRef):
        raise ScheduleError(f"{_name(adapter)}.param must be a ParamRef, not {adapter.param!r}")
    _check_ref(adapter, "param", adapter.param, step_cls.Params, _value_type(type(adapter)))
    hints = _hints(type(adapter))
    for name in getattr(adapter, "__dataclass_fields__", {}):
        value = getattr(adapter, name)
        if name == "param" or not isinstance(value, SignalRef):
            continue
        hint = hints.get(name, Any)
        declared = get_args(hint)[1] if get_origin(hint) is SignalRef else Any
        _check_ref(adapter, name, value, step_cls.Signals, declared)


def check_schedule(
    schedule: Sequence[Phase],
    step: Step,
    init: InitStrategy | None,
    capabilities: SamplerCapabilities,
) -> None:
    """Check a whole schedule against the step being sampled, its initialization and sampler."""
    tuned: set[tuple[int | None, str]] = set()  # hyperparameters an earlier phase tunes
    for phase in schedule:
        if not isinstance(phase, Phase):
            raise TypeError(f"A schedule holds Phases, not {phase!r}")
        where = f"Phase {phase.name!r}"
        if phase.until.max_iterations() is None:  # rule 8
            raise ScheduleError(
                f"{where} is unbounded: its stop condition must set a maximum number of "
                "iterations, for example Iterations(n) | ..."
            )
        if phase.until.scope == "run":  # rule 6
            raise ScheduleError(
                f"{where} stops on a run-scoped condition, which this sampler can't evaluate"
            )
        keys: set[tuple[int | None, str]] = set()
        for entry in phase.adapters:
            if isinstance(entry, OnBlock):  # rule 3
                raise ScheduleError(
                    f"{where} puts {_name(entry.adapter)} on a block, but the step being "
                    f"sampled, {type(step).__qualname__}, has no blocks"
                )
            adapter = entry
            check_binding(adapter, type(step))  # rules 1 and 2
            key = (None, adapter.param.name)
            if key in keys:  # rule 4
                raise ScheduleError(f"{where} has two adapters for {adapter.param.name!r}")
            keys.add(key)
            if (  # rule 5
                not phase.warmup
                and adapter.validity == "warmup_only"
                and not phase.allow_invalid_adaptation
            ):
                raise ScheduleError(
                    f"{where} keeps its draws (warmup=False), but {_name(adapter)} is valid "
                    "only during warmup; set allow_invalid_adaptation=True to keep it anyway"
                )
            if adapter.needs_approximation:  # rule 7
                if key in tuned:
                    raise ScheduleError(
                        f"{_name(adapter)} needs the initialization's approximation, so it "
                        f"must be in the first phase that tunes {adapter.param.name!r}"
                    )
                if init is None or not init.provides_approximation:
                    raise ScheduleError(
                        f"{_name(adapter)} needs an approximation of the posterior, which "
                        f"{init!r} doesn't provide"
                    )
        tuned |= keys


def _is_set(step: Step, name: str) -> bool:
    """Whether the step's constructor argument ``name`` differs from its default."""
    parameter = inspect.signature(type(step)).parameters.get(name)
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return True
    value = getattr(step, name)
    try:
        return not bool(value == parameter.default)
    except (TypeError, ValueError):  # arrays and other values without a single truth value
        return value is not parameter.default


def reject_schedule_conflicts(request: SampleRequest, step: Step) -> None:
    """Raise for the arguments that only shape the default schedule; for an explicit schedule.

    They are ``draws`` and ``tune``, when the user passed them, and the step's adaptation
    settings that differ from their defaults.
    """
    conflicts = sorted({"draws", "tune"} & request.given)
    conflicts += [
        f"{type(step).__qualname__}({name}=...)"
        for name in step.adaptation_settings
        if _is_set(step, name)
    ]
    if conflicts:
        raise ScheduleError(
            f"An explicit schedule sets the phases and their adapters, so it can't be combined "
            f"with {', '.join(conflicts)}"
        )
