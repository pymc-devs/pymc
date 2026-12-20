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
import io

import numpy as np

from rich.console import Console

from pymc.monitors.base import ProgressEvent, RunInfo, RunReport, SamplingWarning
from pymc.monitors.progress_bar import ProgressBarMonitor
from pymc.sampling.runners.inline import InlineRunner
from pymc.step_methods.base import Stat
from pymc.tuning.schedule import Iterations, Phase, PhaseProgress, ResolvedPhase

INFO = RunInfo(
    sampler="toy",
    capabilities=InlineRunner.capabilities,
    description="Toy: [x]",
    stats={
        "accept": Stat(np.float64, monitor="mean"),
        "n_steps": Stat(np.int64, monitor="sum"),
        "scaling": Stat(np.float64, (2,), monitor="last"),  # e.g. one per block of a compound
        "accepted": Stat(np.float64),
    },
    schedule=(
        ResolvedPhase(Phase("tune", until=Iterations(10)), ()),
        ResolvedPhase(Phase("sample", until=Iterations(20), warmup=False), ()),
    ),
    start={0: PhaseProgress(0), 1: PhaseProgress(0)},
)
REPORT = RunReport("finished", {}, 0.0, (), None, {})


def progress(monitor, chain, phase_idx, iteration, **stats):
    monitor.on_progress(ProgressEvent(chain, PhaseProgress(phase_idx, iteration), stats))


def tasks(monitor):
    return monitor.bars._backend._progress.tasks


def rendered(monitor):
    bars = monitor.bars._backend._progress
    console = Console(file=io.StringIO(), width=200, record=True)
    console.print(bars.make_tasks_table(bars.tasks))
    return console.export_text()


def test_a_bar_per_chain_follows_it_through_the_phases():
    monitor = ProgressBarMonitor()
    monitor.on_start(INFO)
    first, second = tasks(monitor)
    assert first.total == second.total == 30 and first.fields["marker_pos"] == 10

    progress(monitor, 0, 0, 4, accept=0.5, n_steps=7, scaling=np.array([1.5, 0.25]))
    assert (first.completed, first.fields["draw"], second.completed) == (4, 4, 0)
    text = rendered(monitor)
    assert "Accept" in text and "0.50" in text and "N steps" in text and "Accepted" not in text
    assert "1.50 0.25" in text  # each of the stat's values

    monitor.on_phase_end(ProgressEvent(0, PhaseProgress(0, 10), {}))
    progress(monitor, 0, 1, 3)
    # The draw count starts again after warmup
    assert (first.completed, first.fields["draw"]) == (13, 3)

    # Warnings while tuning are expected; the first one after warmup turns the chain's bar red
    monitor.on_warning(SamplingWarning(1, PhaseProgress(0, 2), "diverged"))
    progress(monitor, 1, 0, 2)
    assert not second.fields["failing"]
    monitor.on_warning(SamplingWarning(1, PhaseProgress(1, 1), "diverged"))
    progress(monitor, 1, 1, 1)
    assert second.fields["failing"] and not first.fields["failing"]

    progress(monitor, 0, 1, 20)
    assert first.completed == 30
    monitor.on_finish(REPORT)


def test_a_combined_bar_adds_up_the_chains():
    monitor = ProgressBarMonitor(display="combined")
    monitor.on_start(INFO)
    (bar,) = tasks(monitor)
    assert bar.total == 60 and bar.fields["marker_pos"] == 20

    progress(monitor, 0, 0, 10)
    progress(monitor, 1, 0, 10)
    progress(monitor, 0, 1, 5)
    assert (bar.completed, bar.fields["draw"]) == (25, 5)

    monitor.on_warning(SamplingWarning(1, PhaseProgress(1, 1), "diverged"))
    progress(monitor, 0, 1, 6)
    assert bar.fields["failing"]

    progress(monitor, 0, 1, 20)
    progress(monitor, 1, 1, 20)
    assert bar.completed == 60
    monitor.on_finish(REPORT)
