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

"""The chain recorder: carries one chain's draws and checkpoints to storage, events to monitors."""

from __future__ import annotations

import time

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pymc.bundles.base import RawDraws
from pymc.monitors.base import ProgressEvent, SamplingWarning
from pymc.storage.base import CheckpointRecord

if TYPE_CHECKING:
    from pymc.monitors.base import Monitor
    from pymc.sampling.checkpoint import ChainCheckpoint, CheckpointCodec
    from pymc.sampling.spec import RunSpec
    from pymc.step_methods.base import Stats
    from pymc.storage.base import ChainWriter
    from pymc.tuning.schedule import Phase, PhaseProgress

__all__ = ["ChainRecorder", "RecorderError"]


class RecorderError(RuntimeError):
    """Draws or checkpoints arrived out of order."""


class ChainRecorder:
    """Batches one chain's draws for storage, saves its checkpoints, and reports its events.

    Draws are batched by phase: a batch closes when it is full, when the phase changes and
    before every checkpoint. A closed batch is postprocessed by the run's bundle and written.
    Phases with ``record=False`` aren't stored, but still report progress and warnings.

    The stats declared with ``monitor=`` are summarized over each phase for progress events,
    which are sent at most every ``monitor.progress_interval`` seconds; stats declared with
    ``warning=True`` are reported as warnings whenever they aren't ``None``. Without a codec,
    the sampler saves no checkpoints, so ``checkpoint`` raises.
    """

    def __init__(
        self,
        chain: int,
        spec: RunSpec,
        codec: CheckpointCodec | None,
        writer: ChainWriter,
        monitor: Monitor,
        draws_per_batch: int,
    ):
        self.chain = chain
        self.spec = spec
        self.codec = codec
        self.writer = writer
        self.monitor = monitor
        self.draws_per_batch = draws_per_batch
        self.draws = 0  # draws written so far, across recorded phases
        self.iterations: dict[str, int] = {}  # phase name → iterations recorded
        self.warnings: list[SamplingWarning] = []
        self.ended = False
        self._last: tuple[int, int] | None = None  # (phase_idx, iteration) of the last draw
        self._batch: list[tuple[np.ndarray, Stats]] = []
        self._batch_phase: Phase | None = None
        self._summary_phase: int | None = None
        self._summary: dict[str, Any] = {}
        self._last_event = -np.inf

    @property
    def chains(self) -> tuple[int, ...]:
        """The chains it serves, as checkpoint records list them: its one chain."""
        return (self.chain,)

    # Draws

    def record(self, phase: Phase, point: ChainCheckpoint, stats: Stats) -> None:
        """Take one iteration of ``phase``, whose draw is ``point.state.position``.

        1. It checks that the chain hasn't ended, and that the iteration follows the last one
           it took: the next iteration of the same phase, or any iteration of a later phase,
           where a resumed chain starts.
        2. If the phase is recorded, it adds the draw and its stats to the open batch. The batch
           is written to storage when it is full, before a draw of another phase joins it, and
           before a checkpoint.
        3. It updates this phase's summaries of the stats declared with ``monitor=``.
        4. It sends the monitor a warning for each stat declared with ``warning=True`` that isn't
           ``None``.
        5. It sends the monitor a progress event, with the summaries, if
           ``monitor.progress_interval`` seconds have passed since the last one.
        """
        self._check_open()
        progress = point.progress
        self._check_follows(progress)
        self._last = (progress.phase_idx, progress.iteration)
        self.iterations[phase.name] = self.iterations.get(phase.name, 0) + 1
        if phase.record:
            self._add_to_batch(phase, point.state.position, stats)  # type: ignore[attr-defined]
        self._summarize(progress, stats)
        self._warn(progress, stats)
        now = time.monotonic()
        if now - self._last_event >= self.monitor.progress_interval:
            self._last_event = now
            self.monitor.on_progress(self._event(progress))

    def _check_follows(self, progress: PhaseProgress) -> None:
        if progress.iteration < 1:
            raise RecorderError(f"Chain {self.chain}: {progress} doesn't follow {self._last}")
        if self._last is None:
            return
        last_phase, last_iteration = self._last
        if progress.phase_idx < last_phase:
            raise RecorderError(f"Chain {self.chain}: phase {progress.phase_idx} has ended")
        if progress.phase_idx == last_phase and progress.iteration != last_iteration + 1:
            raise RecorderError(f"Chain {self.chain}: {progress} doesn't follow {self._last}")

    def _add_to_batch(self, phase: Phase, position: np.ndarray, stats: Stats) -> None:
        if self._batch_phase is not None and self._batch_phase is not phase:
            self._flush()
        self._batch_phase = phase
        self._batch.append((np.array(position, copy=True), stats))
        if len(self._batch) >= self.draws_per_batch:
            self._flush()

    def _warn(self, progress: PhaseProgress, stats: Stats) -> None:
        for name, stat in self.spec.stats.items():
            if stat.warning and stats.get(name) is not None:
                warning = SamplingWarning(self.chain, progress, stats[name])
                self.warnings.append(warning)
                self.monitor.on_warning(warning)

    def _summarize(self, progress: PhaseProgress, stats: Stats) -> None:
        if self._summary_phase != progress.phase_idx:
            self._summary_phase = progress.phase_idx
            self._summary = {}
        n = progress.iteration
        for name, stat in self.spec.stats.items():
            if stat.monitor is None or name not in stats:
                continue
            value = stats[name]
            if stat.monitor == "last" or name not in self._summary:
                self._summary[name] = value
            elif stat.monitor == "sum":
                self._summary[name] = self._summary[name] + value
            else:  # running mean
                self._summary[name] = self._summary[name] + (value - self._summary[name]) / n

    def _event(self, progress: PhaseProgress) -> ProgressEvent:
        return ProgressEvent(self.chain, progress, dict(self._summary))

    def _flush(self) -> None:
        if not self._batch:
            return
        phase = self._batch_phase
        assert phase is not None
        positions = np.stack([position for position, _ in self._batch])
        stats = {
            name: np.asarray([s[name] for _, s in self._batch], dtype=stat.dtype)
            for name, stat in self.spec.stats.items()
        }
        raw = RawDraws(
            chain=self.chain,
            draw_start=self.draws,
            phase=phase.name,
            warmup=phase.warmup,
            structure=None,
            space="unconstrained_raveled",
            values={"position": positions},
            stats=stats,
        )
        self.writer.write(self.spec.bundle.postprocess(raw))
        self.draws += len(self._batch)
        self._batch = []

    def flush(self) -> None:
        """Write the open batch: for a chain that stops without a checkpoint (cancel, failure)."""
        if not self.ended:
            self._flush()

    # Checkpoints and boundaries

    def checkpoint(self, payload: ChainCheckpoint) -> None:
        """Write the open batch, then save the payload; a boundary also tells the monitor."""
        self._check_open()
        if self.codec is None:
            raise RecorderError(
                f"Chain {self.chain}: the sampler has no checkpoint codec, so it can't save a "
                "checkpoint"
            )
        progress = payload.progress
        here = (progress.phase_idx, progress.iteration)
        if here != self._last and not (
            progress.iteration == 0 and (self._last is None or progress.phase_idx >= self._last[0])
        ):
            raise RecorderError(
                f"Chain {self.chain}: a checkpoint at {progress} isn't at the last draw, "
                f"{self._last}"
            )
        self._flush()
        record = CheckpointRecord(
            chains=self.chains,
            draw=self.draws,
            progress=progress,
            boundary=payload.boundary,
            format=self.codec.format,
            payload=self.codec.encode(payload),
        )
        self.writer.save_checkpoint(record)
        if payload.boundary is not None:
            self._at_boundary(payload.boundary, progress)

    def boundary(self, kind: Literal["phase_end", "end"], progress: PhaseProgress) -> None:
        """A phase end or the chain's end, without saving a checkpoint."""
        self._check_open()
        self._flush()
        self._at_boundary(kind, progress)

    def _at_boundary(self, kind: Literal["phase_end", "end"], progress: PhaseProgress) -> None:
        if self._summary_phase != progress.phase_idx:  # a phase without iterations
            self._summary_phase, self._summary = progress.phase_idx, {}
        if kind == "phase_end":
            self.monitor.on_phase_end(self._event(progress))
        else:
            self.monitor.on_progress(self._event(progress))
            self.writer.close()
            self.ended = True

    def _check_open(self) -> None:
        if self.ended:
            raise RecorderError(f"Chain {self.chain} has ended")
