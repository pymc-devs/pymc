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

"""Initialization: the pipeline of stages that gives each chain its starting position.

A root stage gives the model's support point; each later stage refines the distribution the
previous one returned (MAP, ADVI, Pathfinder, jitter); each chain's starting position is then
drawn from the last stage's distribution.

A pipeline is itself a stage, so a stage, a pipeline and a pipeline nested in ``CompoundInit``
are all run the same way: ``init(bundles, upstream, seed)``.

Seeds. ``prepare`` calls the pipeline once with the first chain's seed, and then draws the
starting positions with one seed per chain. Inside a pipeline, every stage gets a seed of its
own:

- the last stage gets the pipeline's seed;
- each earlier stage gets a seed derived from the one after it (:func:`upstream_seed`).

Pipelines are flattened, so no two of their stages share a seed and ``a >> (b >> c)`` seeds its
stages as ``(a >> b) >> c`` does. A stage that runs other stages itself, such as ``CompoundInit``,
derives their seeds from its own in the same way. A stage that needs several streams spawns them
from its own seed.

The last stage keeps the pipeline's seed because today's ``init`` strings run their one random
stage with the first chain's seed: ``"advi"`` and ``"advi_map"`` fit ADVI with it, and
``"jitter+map"`` jitters MAP's start with it. The stages before it in their translations use no
randomness when they run (``SupportPoint()``, ``MAP()``), so each translated stage runs with the
seed it runs with today.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Final

import numpy as np

from pymc.bundles.base import BundleCache, CompiledBundle, ModelSpace
from pymc.registry import recordable
from pymc.step_methods.covariance import Covariance

__all__ = [
    "Approximation",
    "InitPipeline",
    "InitResult",
    "InitStrategy",
    "InitialDistribution",
    "upstream_seed",
]


@recordable
@dataclass(frozen=True)
class Approximation:
    """A Gaussian approximation of the posterior, in the bundle's space."""

    mean: np.ndarray
    cov: Covariance
    vars: tuple[str, ...] | None = None  # the variables it covers; None: all


class InitialDistribution(ABC):
    """What a stage returns, and the next stage starts from."""

    space: ModelSpace
    approximation: Approximation | None  # a Gaussian summary, when the stage has one

    @abstractmethod
    def draw(self, seeds: Sequence[int]) -> np.ndarray:
        """One point per seed: ``(len(seeds), ndim)``."""


class InitStrategy(ABC):
    """One stage of the initialization pipeline, or a pipeline of them.

    A stage gets the bundle it compiles against from the run's cache, as ``bundles.get(Bundle)``,
    which covers the variables the stage initializes.
    """

    Bundle: ClassVar[type[CompiledBundle]]  # the bundle a single stage uses; a pipeline has none

    # A single stage overrides these with class attributes (``root = True``); a pipeline derives
    # them from its stages.

    @property
    def root(self) -> bool:
        """Starts a pipeline, from the model alone: ``SupportPoint``, ``PriorDraw``."""
        return False

    @property
    def provides_approximation(self) -> bool:
        """Its distribution has an approximation: ``ADVI``, ``Pathfinder``."""
        return False

    @property
    def forwards_approximation(self) -> bool:
        """Passes its upstream's approximation on, as ``Jitter`` does."""
        return False

    @abstractmethod
    def __call__(
        self,
        bundles: BundleCache,
        upstream: InitialDistribution | None,  # None only for a root
        seed: int,
    ) -> InitialDistribution: ...

    def __rshift__(self, other: InitStrategy) -> InitPipeline:
        return InitPipeline((self, other))


# A spawn key no `SeedSequence.spawn` reaches in practice, so a derived seed differs from the
# seeds a stage spawns from its own.
_UPSTREAM_SPAWN_KEY: Final = 2**32 - 1


def upstream_seed(seed: int) -> int:
    """The seed of the stage that runs before the stage seeded with ``seed``."""
    return int(np.random.SeedSequence(seed, spawn_key=(_UPSTREAM_SPAWN_KEY,)).generate_state(1)[0])


@dataclass(frozen=True)
class InitPipeline(InitStrategy):
    """Stages run in order: ``stage >> stage >> ...``.

    Nested pipelines are flattened. Only the first stage may be a root; a pipeline without one
    gets ``SupportPoint()`` put in front of it when the run is prepared.
    """

    stages: tuple[InitStrategy, ...]

    def __post_init__(self):
        stages = tuple(
            inner
            for stage in self.stages
            for inner in (stage.stages if isinstance(stage, InitPipeline) else (stage,))
        )
        if not stages:
            raise ValueError("An InitPipeline needs at least one stage")
        if roots := [stage for stage in stages[1:] if stage.root]:
            raise ValueError(f"Only the first stage of a pipeline can be a root, got {roots}")
        object.__setattr__(self, "stages", stages)

    @property
    def root(self) -> bool:
        return self.stages[0].root

    @property
    def provides_approximation(self) -> bool:
        provides = False
        for stage in self.stages:
            provides = stage.provides_approximation or (provides and stage.forwards_approximation)
        return provides

    @property
    def forwards_approximation(self) -> bool:
        return all(stage.forwards_approximation for stage in self.stages)

    def __call__(
        self,
        bundles: BundleCache,
        upstream: InitialDistribution | None,
        seed: int,
    ) -> InitialDistribution:
        seeds = [seed]
        for _ in self.stages[1:]:
            seeds.append(upstream_seed(seeds[-1]))
        init_distribution = upstream
        for stage, stage_seed in zip(self.stages, reversed(seeds), strict=True):
            init_distribution = stage(bundles, init_distribution, stage_seed)
        assert init_distribution is not None  # a pipeline has at least one stage
        return init_distribution


@recordable
@dataclass(frozen=True)
class InitResult:
    """What the step and the adapters receive from initialization."""

    positions: np.ndarray  # (chains, ndim) in the bundle's space; (chains, particles, ndim) in SMC
    approximation: Approximation | None = None
