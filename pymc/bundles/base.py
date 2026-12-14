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

"""Compiled bundles: the compiled callables a step or a sampler needs.

A bundle is built once, in the calling process, from the (transformed) model, and records the
space its callables work in. Concrete bundles are typed dataclasses whose fields are the
callables.
"""

from __future__ import annotations

import builtins
import dataclasses
import math

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar

import numpy as np

if TYPE_CHECKING:
    # Annotations only: the contracts stay importable while pymc itself is loading.
    from pytensor.graph.basic import Variable

    from pymc.model.core import Model

__all__ = [
    "BundleCache",
    "BundleT",
    "CompiledBundle",
    "DrawBatch",
    "ModelSpace",
    "OutputLayout",
    "RawDraws",
    "VarLayout",
    "VarSpace",
]


@dataclass(frozen=True)
class VarSpace:
    """How one variable of a step's block is represented in the bundle's space.

    It is recorded, compared and sent to workers, so it holds plain values only: the transform
    is named, not held.
    """

    name: str
    shape: tuple[int, ...]  # in the bundle's space, i.e. after the transform
    dtype: np.dtype
    start: int  # its offset in the flat position vector
    transform: str | None  # the transform's name, e.g. "log"; None → sampled on the original scale
    constrained: bool  # bounded support with no transform applied
    discrete: bool
    ndim_supp: int = 0  # the dimensions of one draw of its distribution: 0 for a scalar one

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def slice(self) -> builtins.slice:
        """Where it is in the flat position vector."""
        return slice(self.start, self.start + self.size)


@dataclass(frozen=True)
class ModelSpace:
    """The space a bundle's callables operate on."""

    vars: tuple[VarSpace, ...]  # the step's block, in ravel order, laid out contiguously
    jacobian: bool  # whether logp includes the transforms' log-Jacobian

    def __post_init__(self):
        start = 0
        for var in self.vars:
            if var.start != start:
                raise ValueError(
                    f"{var.name!r} starts at {var.start}, but the variables before it end at {start}"
                )
            start += var.size

    @property
    def ndim(self) -> int:
        """The length of the flat position vector."""
        return sum(var.size for var in self.vars)

    def ravel(self, point: Mapping[str, np.ndarray]) -> np.ndarray:
        """The flat position of ``point``, which holds a value per variable, by name.

        Values of variables outside the space are ignored.
        """
        return np.concatenate([np.ravel(point[var.name]) for var in self.vars])

    def unravel(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Each variable's value in the flat position ``x``, by name, with its shape and dtype.

        The values are copies: changing them leaves ``x`` as it is.
        """
        return {var.name: x[var.slice].reshape(var.shape).astype(var.dtype) for var in self.vars}

    def point_map_info(self) -> tuple[tuple[str, tuple[int, ...], int, np.dtype], ...]:
        """The layout as ``RaveledVars.point_map_info``, for ``DictToArrayBijection``."""
        return tuple((var.name, var.shape, var.size, var.dtype) for var in self.vars)


# PLACEHOLDER
# TODO: Needs to be finalized when the storage classes are actually written
@dataclass(frozen=True)
class VarLayout:
    """One variable of what postprocessing produces."""

    shape: tuple[int | None, ...]
    dtype: np.dtype
    dims: tuple[str, ...]


# PLACEHOLDER
# TODO: Needs to be finalized when the storage classes are actually written
@dataclass(frozen=True)
class OutputLayout:
    """What a bundle's ``postprocess`` produces: names, shapes, dtypes, dims and coords."""

    vars: Mapping[str, VarLayout]
    coords: Mapping[str, np.ndarray]
    # The dims of every named variable, data included
    dims: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # Groups that don't change during a run, such as "observed_data" and "constant_data"
    data: Mapping[str, Mapping[str, np.ndarray]] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class RawDraws:
    """What a sampler emits: consecutive draws of one chain, before postprocessing."""

    chain: int
    draw_start: int  # index of the first draw in the chain
    phase: str  # a batch never spans two phases
    warmup: bool
    structure: Hashable | None  # None: the model's structure never changes
    space: Literal["unconstrained_raveled", "unconstrained", "constrained"]
    values: Mapping[str, np.ndarray]  # (draw, *shape): the sampled variables only, in `space`
    stats: Mapping[str, np.ndarray]  # (draw, *shape); ArviZ sample_stats names where they exist


@dataclass(frozen=True)
class DrawBatch:
    """What storage writes: the same draws after postprocessing."""

    chain: int
    draw_start: int
    phase: str
    warmup: bool
    structure: Hashable | None
    values: Mapping[str, np.ndarray]  # (draw, *shape): constrained variables and deterministics
    stats: Mapping[str, np.ndarray]  # (draw, *shape)


class CompiledBundle(ABC):
    """The compiled callables a step needs, plus a description of the space they work in."""

    space: ModelSpace  # what the callables operate on
    fingerprint: str  # hash of the graph, the model transform and the data

    @property
    def functions(self) -> Mapping[str, Callable]:
        """Every compiled callable, by field name, for generic code.

        Concrete bundles are dataclasses, so the default lists the fields that hold a callable.
        A bundle that isn't a dataclass overrides it.
        """
        if not dataclasses.is_dataclass(self):
            raise TypeError(
                f"{type(self).__name__} isn't a dataclass, so it must override functions"
            )
        values = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}
        return {name: value for name, value in values.items() if callable(value)}

    @classmethod
    @abstractmethod
    def build(
        cls,
        model: Model,
        vars: Sequence[Variable] | None = None,
        *,
        transform: Callable[[Model], Model] | None = None,
        compile_kwargs: dict | None = None,
    ) -> Self:
        """Compile the bundle, in the calling process, after applying ``transform``."""

    @abstractmethod
    def postprocess(self, raw: RawDraws) -> DrawBatch:
        """Unravel, untransform and compute the deterministics of a batch of draws."""

    @abstractmethod
    def output_layout(self) -> OutputLayout:
        """What ``postprocess`` produces."""


BundleT = TypeVar("BundleT", bound=CompiledBundle)


class BundleCache(ABC):
    """Builds the bundles of one run, each once, from one transformed model.

    ``prepare`` creates one per run, applying ``model_transform`` once, and every bundle the run
    needs comes from it: the step's or sampler's, and each initialization stage's. So they all
    work in the same space, and a bundle that several of them need is built once. It is used in
    the calling process only, and never sent to workers.

    A cache covers some of the model's variables: the step's, or a subset for the pipelines of a
    ``CompoundInit``. :meth:`restrict` gives a cache over fewer of them that shares the bundles.
    """

    model: Model  # after model_transform
    compile_kwargs: Mapping[str, Any]  # backend= already folded in
    vars: tuple[Variable, ...] | None  # the variables it covers; None: every free variable

    @abstractmethod
    def get(self, Bundle: type[BundleT], vars: Sequence[Variable] | None = None) -> BundleT:
        """The bundle of type ``Bundle`` for ``vars``, built on the first request for it.

        ``None``: the variables the cache covers. Raises if ``vars`` has any outside them.
        """

    @abstractmethod
    def restrict(self, vars: Sequence[Variable]) -> BundleCache:
        """A cache over ``vars`` only, sharing this one's bundles; raises for any it doesn't cover."""
