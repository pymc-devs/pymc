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

"""The monitor contract: how a run reports its progress while it runs.

This module also defines the payload of each of the five events a monitor receives.

Every sampler reports at most the same five events, so one monitor works with all of them.
Monitors only observe; they never change the run. The details are finalized with PyMC's
monitors (M3).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from pymc.sampling.spec import SamplerCapabilities
from pymc.stats.convergence import SamplerWarning
from pymc.step_methods.base import Stat
from pymc.tuning.schedule import PhaseProgress, ResolvedSchedule

__all__ = [
    "ConvergenceReport",
    "Monitor",
    "ProgressEvent",
    "RunInfo",
    "RunReport",
    "SamplingWarning",
]


@dataclass(frozen=True)
class RunInfo:
    """What a monitor receives when the run starts."""

    sampler: str  # Sampler.name
    capabilities: SamplerCapabilities  # e.g. progress per draw, per chunk or only at the end
    description: str  # the algorithm, e.g. its steps and their variables
    stats: Mapping[str, Stat]  # what progress events and warnings can carry
    schedule: ResolvedSchedule  # phase names; each bound is phase.until.max_iterations()
    start: Mapping[int, PhaseProgress]  # chain → where it starts: phase 0, unless resuming


@dataclass(frozen=True)
class ProgressEvent:
    """One chain's progress."""

    chain: int
    progress: PhaseProgress  # phase index, iterations in the phase, seconds in it
    stats: Mapping[str, Any]  # the stats declared with monitor=, summarized over the phase


@dataclass(frozen=True)
class SamplingWarning:
    """A warning a chain reported."""

    chain: int
    progress: PhaseProgress  # where the chain was when the warning fired
    warning: SamplerWarning


# Today's convergence checks. Placeholder: finalized with the storage contract (M3).
ConvergenceReport: TypeAlias = tuple[SamplerWarning, ...]


@dataclass(frozen=True)
class RunReport:
    """How a run ended: the monitor receives it in ``on_finish``, and storage stores it."""

    status: Literal["finished", "stopped", "cancelled", "failed"]
    draws: Mapping[int, Mapping[str, int]]  # chain → phase name → draws taken
    sampling_time: float  # seconds
    warnings: tuple[SamplingWarning, ...]  # as the monitor received them
    convergence: ConvergenceReport | None  # None if skipped
    versions: Mapping[str, str]  # pymc, pytensor, and the plugin's library


class Monitor:
    """Receives a run's events. Every method is optional; the defaults do nothing.

    Methods are called only in the calling process, one call at a time, in a fixed order:
    ``on_start`` first and ``on_finish`` last. They must return quickly.
    """

    progress_interval: float = 0.1  # seconds: the most often it wants progress

    def on_start(self, info: RunInfo) -> None:
        return None  # pragma: no cover

    def on_progress(self, event: ProgressEvent) -> None:
        return None  # pragma: no cover

    def on_phase_end(self, event: ProgressEvent) -> None:
        return None  # pragma: no cover

    def on_warning(self, warning: SamplingWarning) -> None:
        return None  # pragma: no cover

    def on_finish(self, report: RunReport) -> None:
        return None  # pragma: no cover
