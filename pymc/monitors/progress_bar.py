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

"""A run's progress, drawn with ``pymc.sample``'s progress bars."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import accumulate
from typing import Any, cast

import numpy as np

from rich.progress import TextColumn
from rich.table import Column
from rich.theme import Theme

from pymc.monitors.base import Monitor, ProgressEvent, RunInfo, RunReport, SamplingWarning
from pymc.progress_bar.progress import ProgressBarManager, ProgressBarOptions
from pymc.step_methods.base import Stat
from pymc.tuning.schedule import PhaseProgress

__all__ = ["ProgressBarMonitor"]


class ProgressBarMonitor(Monitor):
    """Draws a run's progress with ``pymc.sample``'s progress bars: rich, or marimo's in marimo.

    ``display`` takes the strings ``pymc.sample``'s ``progressbar`` takes: one bar per chain
    (``"split"``) or one for all (``"combined"``), optionally with a column for each stat
    declared with ``monitor=`` (``"+stats"``). ``theme`` is a rich ``Theme``, or CSS for marimo.

    A bar spans every phase, with a mark where warmup ends, and its draw count starts again after
    warmup. A chain's bar turns red at its first warning after warmup, such as a divergence.
    Warnings during warmup don't count: divergences are common while a step is still tuning, and
    ``pymc.sample``'s bar ignores them too. A stat with several values, such as one that several
    blocks of a compound step declare, shows them all.
    """

    def __init__(
        self, display: ProgressBarOptions = "split+stats", theme: Theme | str | None = None
    ):
        self.display = display
        self.theme = theme
        self.bars: _RunBars | None = None  # the bars of the run it last started on

    def on_start(self, info: RunInfo) -> None:
        self.bars = _RunBars(info, self.display, self.theme)
        self.bars.__enter__()

    def on_progress(self, event: ProgressEvent) -> None:
        assert self.bars is not None
        self.bars.update(event.chain, event.progress, event.stats)

    def on_phase_end(self, event: ProgressEvent) -> None:
        self.on_progress(event)

    def on_warning(self, warning: SamplingWarning) -> None:
        assert self.bars is not None
        if warning.progress.phase_idx not in self.bars.warmup_phases:
            self.bars.failing[warning.chain] = True

    def on_finish(self, report: RunReport) -> None:
        assert self.bars is not None
        self.bars.__exit__(None, None, None)


class _RunBars(ProgressBarManager):
    """``pymc.sample``'s bars, moved by each chain's position in the schedule."""

    step_name = "Draw"

    def __init__(self, info: RunInfo, display: ProgressBarOptions, theme: Theme | str | None):
        chains = sorted(info.start)
        super().__init__(n_bars=len(chains), progressbar=display, progressbar_theme=theme)
        # Every phase is bounded: checking the schedule rejects one that isn't
        bounds = [cast(int, phase.phase.until.max_iterations()) for phase in info.schedule]
        self.warmup_phases = {i for i, phase in enumerate(info.schedule) if phase.phase.warmup}
        warmup = sum(bounds[i] for i in self.warmup_phases)
        scale = len(chains) if self.combined_progress else 1
        self.total, self.warmup = sum(bounds) * scale, warmup * scale
        self.phase_starts = list(accumulate(bounds, initial=0))  # iterations before each phase
        self.bar = {chain: 0 if self.combined_progress else i for i, chain in enumerate(chains)}
        self.done = dict.fromkeys(chains, 0)  # iterations each chain has taken
        self.failing = dict.fromkeys(chains, False)

        # How each stat declared with monitor= is written
        self.formats = {
            name: _format_spec(stat)
            for name, stat in info.stats.items()
            if stat.monitor is not None
        }
        columns = [
            TextColumn(f"{{task.fields[{name}]}}", table_column=Column(_title(name), ratio=1))
            for name in self.formats
        ]
        stats: dict[str, list[Any]] = {name: [0] * len(chains) for name in self.formats}
        stats["draw"] = [0] * len(chains)
        stats["marker_pos"] = [self.warmup if 0 < self.warmup < self.total else None] * len(chains)
        self._backend = self._create_backend(
            total=self.total, progress_columns=columns, progress_stats=stats
        )

    def update(self, chain: int, progress: PhaseProgress, stats: Mapping[str, Any]) -> None:
        done = self.phase_starts[progress.phase_idx] + progress.iteration
        advance, self.done[chain] = done - self.done[chain], done
        if self.combined_progress:
            done, failing = sum(self.done.values()), any(self.failing.values())
        else:
            failing = self.failing[chain]
        shown: dict[str, Any] = {}
        if self.full_stats:
            shown = {name: _format(value, self.formats[name]) for name, value in stats.items()}
        shown["draw"] = done - self.warmup if done > self.warmup else done
        self._backend.update(
            task_id=self.bar[chain],
            advance=advance,
            failing=failing,
            stats=shown,
            is_last=done >= self.total,
        )


def _format_spec(stat: Stat) -> str:
    """Two decimals for a value that needn't be whole: a float, or a mean."""
    return "0.2f" if stat.dtype.kind == "f" or stat.monitor == "mean" else ""


def _format(value: Any, spec: str) -> str:
    """Each of ``value``'s entries, apart; a scalar is one entry."""
    return " ".join(format(entry, spec) for entry in np.ravel(value))


def _title(name: str) -> str:
    return name.replace("_", " ").capitalize()
