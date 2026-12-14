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

"""What a run is: the spec a sampler's ``setup`` returns, and what the sampler allows.

Storage, monitors and run handles read these, so they live apart from the ``Sampler`` contract,
which in turn uses storage, monitors and run handles.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pymc.bundles.base import CompiledBundle
from pymc.initial_point.base import InitResult
from pymc.sampling.checkpoint import Checkpoint
from pymc.step_methods.base import Stat
from pymc.tuning.schedule import ResolvedSchedule

__all__ = ["RunSpec", "SamplerCapabilities", "SpecT"]


@dataclass(frozen=True, kw_only=True)
class RunSpec:
    """What every sampler's ``setup`` returns; storage, monitors and the run handle read it."""

    description: str  # for log lines and the output's attributes, e.g. "NUTS: [mu, sigma]"
    bundle: CompiledBundle  # postprocesses every chain's draws
    init_result: InitResult  # positions and approximation from initialization
    schedule: ResolvedSchedule  # the phases; adapters only for step samplers
    stats: Mapping[str, Stat]  # every stat the draws carry
    seeds: tuple[int, ...]  # one per chain
    checkpoint: Checkpoint[Any] | None = None  # set when resuming

    @property
    def chains(self) -> int:
        return len(self.seeds)


SpecT = TypeVar("SpecT", bound=RunSpec)


@dataclass(frozen=True)
class SamplerCapabilities:
    """What a sampler allows; the monitor, the storage and the run handle read it."""

    controls: frozenset[Literal["pause", "resume", "stop", "cancel", "checkpoint"]]
    progress: Literal["per_draw", "per_chunk", "end_only"]
    streaming_output: bool  # draws arrive during the run, or only at the end
    live_stats: bool  # the draws' stats reach the monitor during the run
