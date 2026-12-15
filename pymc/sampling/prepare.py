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

"""What every sampler's ``setup`` shares: compilation and initialization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pymc.bundles.base import CompiledBundle
from pymc.initial_point.base import InitResult, InitStrategy
from pymc.step_methods.base import Requirements, check_space

if TYPE_CHECKING:
    from pytensor.graph.basic import Variable

    from pymc.model.core import Model
    from pymc.sampling.base import SampleRequest

__all__ = ["Prepared", "prepare"]


@dataclass(frozen=True)
class Prepared:
    """A compiled and initialized run, before any state exists."""

    bundle: CompiledBundle  # the step's or the sampler's
    init_result: InitResult
    rngs: tuple[np.random.Generator, ...]  # one per chain; each chain's state continues it
    seeds: tuple[int, ...]  # one per chain, drawn first from its generator


def prepare(
    model: Model,
    request: SampleRequest,
    *,
    Bundle: type[CompiledBundle],
    vars: Sequence[Variable] | None = None,
    requirements: Requirements,
    init: InitStrategy,
    per_chain: int = 1,
) -> Prepared:
    """Compile the run's bundle and initialize every chain.

    Seeds are derived as ``pm.sample`` derives them: one generator per chain, spawned from
    ``random_seed``, which first gives an integer seed. Initialization uses only those seeds:
    stages that run once for every chain use the first chain's. Each chain then continues on its
    own generator.
    """
    from pymc.bundles.model import ModelBundleCache
    from pymc.util import get_random_generator

    if request.chains is None:
        raise ValueError("The number of chains must be set before prepare")
    bundles = ModelBundleCache(
        model, transform=request.model_transform, compile_kwargs=request.compile_kwargs
    )
    bundle = bundles.get(Bundle, vars)
    check_space(requirements, bundle.space)

    rngs = tuple(get_random_generator(request.random_seed).spawn(request.chains))
    seeds = tuple(int(rng.integers(2**30)) for rng in rngs)
    stage_bundles = bundles if vars is None else bundles.restrict(vars)
    init_distribution = init(stage_bundles, None, seeds[0])
    if per_chain == 1:
        positions = init_distribution.draw(seeds)
    else:
        positions = np.stack(
            [
                init_distribution.draw(
                    [int(s) for s in np.random.default_rng(seed).integers(2**30, size=per_chain)]
                )
                for seed in seeds
            ]
        )
    init_result = InitResult(positions=positions, approximation=init_distribution.approximation)
    return Prepared(bundle=bundle, init_result=init_result, rngs=rngs, seeds=seeds)
