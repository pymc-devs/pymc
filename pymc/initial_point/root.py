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

"""Root stages: where the initialization pipeline starts, from the model alone.

:class:`SupportPoint` is the default root, and a root that draws from the prior comes with SMC
(M6). :func:`with_root` puts a root first in a pipeline that has none. The stages that refine a
root's points, such as MAP, ADVI, Pathfinder and ``Jitter``, come with the NUTS port (M2), each in a
module of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from pymc.bundles.base import BundleCache, ModelSpace
from pymc.bundles.model import LogpBundle, ModelBundle
from pymc.initial_point.base import (
    Approximation,
    InitialDistribution,
    InitPipeline,
    InitStrategy,
)
from pymc.initial_point.points import make_initial_point_fn
from pymc.registry import recordable

if TYPE_CHECKING:
    from pymc.bundles.model import RaveledFunction
    from pymc.initial_point import PointType, StartDict
    from pymc.model.core import Model
    from pymc.pytensorf import SeedSequenceSeed

__all__ = ["SupportPoint", "SupportPointDistribution", "with_root"]


@recordable
@dataclass(frozen=True)
class SupportPoint(InitStrategy):
    """The model's support point, with the user's ``initvals``, optionally jittered.

    It is today's initial point: each free variable starts at its support point or its
    ``initval``, overridden by ``initvals``, in the bundle's space. Each point comes from the
    model's initial point function seeded with the chain's seed, so the starting points are those
    ``pm.sample`` uses.

    Parameters
    ----------
    initvals : dict or sequence of dict, optional
        Initial values or strategies (``"support_point"``, ``"prior"``) by variable, overriding
        the model's. One mapping applies to every point; with one per chain, the i-th point drawn
        uses the i-th mapping, and drawing more points than there are mappings raises.
    jitter : bool, default False
        Move each free variable by a uniform draw in [-1, 1] in the bundle's space, and draw again
        a point whose log density isn't finite.
    max_retries : int, default 10
        How many times a jittered point is drawn again. When the last one is still invalid, the
        model's ``check_start_vals`` raises and says which terms aren't finite.

    Notes
    -----
    Its ``Bundle`` is :class:`~pymc.bundles.model.ModelBundle`: it compiles the initial point
    function from the model, because ``initvals`` change that graph. With ``jitter``, it also
    gets a :class:`~pymc.bundles.model.LogpBundle` from the run's cache, and checks each point
    with its ``logp``. Both are compiled when the stage runs, not each time it draws.
    """

    Bundle: ClassVar[type[ModelBundle]] = ModelBundle
    root: ClassVar[bool] = True  # type: ignore[misc]

    initvals: StartDict | Sequence[StartDict | None] | None = None
    jitter: bool = False
    max_retries: int = 10

    def __call__(
        self,
        bundles: BundleCache,
        upstream: InitialDistribution | None,
        seed: int,
    ) -> InitialDistribution:
        bundle = bundles.get(ModelBundle)
        model = bundle.model
        if self.initvals is None or isinstance(self.initvals, dict):
            per_chain, overrides = False, [self.initvals]
        else:
            per_chain, overrides = True, list(self.initvals)
        jitter_rvs = set(model.free_RVs) if self.jitter else set()
        point_fns = tuple(
            make_initial_point_fn(model=model, overrides=chain_overrides, jitter_rvs=jitter_rvs)
            for chain_overrides in overrides
        )
        return SupportPointDistribution(
            model=model,
            space=bundle.space,
            point_fns=point_fns,
            per_chain=per_chain,
            logp=bundles.get(LogpBundle).logp if self.jitter else None,
            max_retries=self.max_retries,
        )


class SupportPointDistribution(InitialDistribution):
    """The points :class:`SupportPoint` gives, one per seed.

    Parameters
    ----------
    model : Model
        The model the point functions were compiled from, after any ``model_transform``.
    space : ModelSpace
        The space the points are raveled in.
    point_fns : tuple of callable
        Seeded initial point functions, from a seed to a point by value variable name: one for
        every point, or one per point with ``per_chain``.
    per_chain : bool
        Whether ``point_fns`` holds one function per point.
    logp : RaveledFunction, optional
        The log density a point is checked with; ``None`` takes every point as it is drawn.
    max_retries : int
        How many times a point whose log density isn't finite is drawn again.
    """

    approximation: Approximation | None = None

    def __init__(
        self,
        model: Model,
        space: ModelSpace,
        point_fns: tuple[Callable[[SeedSequenceSeed], PointType], ...],
        per_chain: bool,
        logp: RaveledFunction | None,
        max_retries: int,
    ):
        self.model = model
        self.space = space
        self.point_fns = point_fns
        self.per_chain = per_chain
        self.logp = logp
        self.max_retries = max_retries

    def draw(self, seeds: Sequence[int]) -> np.ndarray:
        if self.per_chain and len(seeds) > len(self.point_fns):
            raise ValueError(
                f"initvals were given for {len(self.point_fns)} chains, but {len(seeds)} points "
                "were asked for"
            )
        return np.stack(
            [
                self._draw(self.point_fns[i if self.per_chain else 0], seed)
                for i, seed in enumerate(seeds)
            ]
        )

    def _draw(self, point_fn: Callable[[SeedSequenceSeed], PointType], seed: int) -> np.ndarray:
        if self.logp is None:
            return self.space.ravel(point_fn(seed))
        # The first draw and max_retries more, each reseeded as pm.sample reseeds them
        # (_init_jitter), so the points are the same
        rng = np.random.default_rng(seed)
        for _ in range(self.max_retries + 1):
            x = self.space.ravel(point_fn(seed))
            if np.isfinite(self.logp(x)):
                return x
            seed = int(rng.integers(2**30))
        self.model.check_start_vals(self.space.unravel(x))  # says which terms aren't finite
        return x


def with_root(init: InitStrategy | None, *, chains: int) -> InitStrategy:
    """``init`` with a root stage first: ``SupportPoint()`` when it has none.

    Initial values are a setting of the root, ``SupportPoint(initvals=...)``. Given one per
    chain, for a number of chains other than ``chains``, they raise here: every sampler's setup
    calls this, so that raises before anything compiles.
    """
    if init is None:
        init = SupportPoint()
    elif not init.root:
        init = InitPipeline((SupportPoint(), init))
    root = init.stages[0] if isinstance(init, InitPipeline) else init
    if isinstance(root, SupportPoint):
        given = root.initvals
        if given is not None and not isinstance(given, dict) and len(given) != chains:
            raise ValueError(
                f"Number of initval dicts ({len(given)}) does not match the number of chains "
                f"({chains})."
            )
    return init
