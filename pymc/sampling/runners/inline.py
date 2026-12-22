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

"""Running chains in the calling thread, round-robin."""

from __future__ import annotations

import asyncio
import time

from collections.abc import Callable, Generator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

from pymc.monitors.base import Monitor, ProgressEvent, RunInfo, RunReport, SamplingWarning
from pymc.sampling.handle import RunHandle, RunStatus
from pymc.sampling.spec import SamplerCapabilities

if TYPE_CHECKING:
    from xarray import DataTree

    from pymc.sampling.checkpoint import CheckpointCodec
    from pymc.sampling.recorder import ChainRecorder
    from pymc.sampling.spec import RunSpec
    from pymc.storage.base import Storage

__all__ = ["ChainLoop", "InlineRunHandle", "InlineRunner", "RunLog"]

# One chain's loop, given the chain's recorder: a generator that yields at control points
ChainLoop: TypeAlias = Callable[["ChainRecorder"], Generator[Any, Any, None]]


class InlineRunner:
    """Runs every chain in the calling thread, advancing them round-robin.

    For one core or one chain, debugging and Pyodide. It never runs by itself: whoever waits for
    the result drives the chains, through the handle's ``result`` or ``wait_async``.
    """

    capabilities: ClassVar[SamplerCapabilities] = SamplerCapabilities(
        controls=frozenset(), progress="per_draw", streaming_output=True, live_stats=True
    )

    def check(self, cores: int | None, chains: int) -> None:
        """Raise for more than one core with more than one chain: it runs one chain at a time."""
        if (cores or 1) > 1 and chains > 1:
            raise ValueError(
                f"InlineRunner runs every chain in the calling thread, so it can't use "
                f"cores={cores} for {chains} chains"
            )

    def start(
        self,
        spec: RunSpec,
        loops: Mapping[int, ChainLoop],
        *,
        codec: CheckpointCodec | None,
        storage: Storage,
        monitor: Monitor,
        info: RunInfo,
    ) -> InlineRunHandle:
        """Give each chain's loop a recorder, and return the handle; nothing runs yet.

        Each chain's recorder writes through the chain's writer, and reports to the monitor.
        """
        from pymc.sampling.recorder import ChainRecorder

        log = RunLog(monitor)
        chains = {}
        for chain, loop in loops.items():
            recorder = ChainRecorder(
                chain, spec, codec, storage.chain_writer(chain), log, storage.draws_per_batch
            )
            chains[chain] = (loop(recorder), recorder)
        return InlineRunHandle(
            chains, storage=storage, log=log, info=info, capabilities=self.capabilities
        )


class RunLog(Monitor):
    """Forwards a run's events to its monitor.

    It keeps the warnings and each chain's latest progress, for the run handle and the report.
    """

    def __init__(self, monitor: Monitor):
        self.monitor = monitor
        self.progress_interval = monitor.progress_interval
        self.warnings: list[SamplingWarning] = []
        self.latest: dict[int, ProgressEvent] = {}

    def on_start(self, info: RunInfo) -> None:
        self.monitor.on_start(info)

    def on_progress(self, event: ProgressEvent) -> None:
        self.latest[event.chain] = event
        self.monitor.on_progress(event)

    def on_phase_end(self, event: ProgressEvent) -> None:
        self.latest[event.chain] = event
        self.monitor.on_phase_end(event)

    def on_warning(self, warning: SamplingWarning) -> None:
        self.warnings.append(warning)
        self.monitor.on_warning(warning)

    def on_finish(self, report: RunReport) -> None:
        self.monitor.on_finish(report)


def _versions() -> dict[str, str]:
    import pytensor

    import pymc

    return {"pymc": pymc.__version__, "pytensor": pytensor.__version__}


class InlineRunHandle(RunHandle):
    """Drives each chain's generator in turn, in the calling thread, whenever someone waits.

    Nothing runs until ``result`` or ``wait_async`` is called. When every chain is done, the
    handle builds the report, then finalizes the storage, tells the monitor and calls the done
    callbacks. A failure, or a ``KeyboardInterrupt`` (which cancels the run), writes each
    chain's open batch, finalizes the storage with what it holds, and is raised again.
    """

    def __init__(
        self,
        chains: Mapping[int, tuple[Generator[Any, Any, None], ChainRecorder]],
        *,
        storage: Storage,
        log: RunLog,
        info: RunInfo,
        capabilities: SamplerCapabilities,
    ):
        self._chains = dict(chains)
        self._active = list(self._chains)
        self._storage = storage
        self._log = log
        self._info = info
        self._capabilities = capabilities
        self._status: RunStatus = "pending"
        self._callbacks: list[Callable[[RunHandle], None]] = []
        self._sampling_time = 0.0
        self._error: BaseException | None = None

    @property
    def status(self) -> RunStatus:
        return self._status

    @property
    def capabilities(self) -> SamplerCapabilities:
        return self._capabilities

    def progress(self) -> Mapping[int, ProgressEvent]:
        return dict(self._log.latest)

    def add_done_callback(self, fn: Callable[[RunHandle], None]) -> None:
        if self._done:
            fn(self)
        else:
            self._callbacks.append(fn)

    @property
    def _done(self) -> bool:
        return self._status in ("finished", "stopped", "cancelled", "failed")

    def result(self, timeout: float | None = None) -> DataTree:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._done:
            self._drive_round()
            if deadline is not None and not self._done and time.monotonic() > deadline:
                raise TimeoutError("The run isn't done; calling result() again goes on with it")
        return self._finished_result()

    async def wait_async(self) -> DataTree:
        while not self._done:
            self._drive_round()
            await asyncio.sleep(0)  # let other tasks run between rounds
        return self._finished_result()

    def _finished_result(self) -> DataTree:
        if self._error is not None:
            raise self._error
        return self._storage.result()

    def _drive_round(self) -> None:
        """One iteration of every chain that hasn't ended."""
        if self._status == "pending":
            self._status = "running"
            self._log.on_start(self._info)
        started = time.perf_counter()
        try:
            for chain in list(self._active):
                generator, _ = self._chains[chain]
                try:
                    next(generator)
                except StopIteration:
                    self._active.remove(chain)
        except KeyboardInterrupt as error:
            self._sampling_time += time.perf_counter() - started
            self._end("cancelled", error)
            raise
        except Exception as error:
            self._sampling_time += time.perf_counter() - started
            self._end("failed", error)
            raise
        self._sampling_time += time.perf_counter() - started
        if not self._active:
            self._end("finished", None)

    def _end(self, status: RunStatus, error: BaseException | None) -> None:
        for chain in self._active:
            generator, recorder = self._chains[chain]
            generator.close()
            recorder.flush()
        self._active = []
        report = RunReport(
            status=status,  # type: ignore[arg-type]
            draws={
                chain: dict(recorder.iterations) for chain, (_, recorder) in self._chains.items()
            },
            sampling_time=self._sampling_time,
            warnings=tuple(self._log.warnings),
            convergence=None,
            versions=_versions(),
        )
        self._storage.finalize(report)
        self._status = status
        self._error = error
        self._log.on_finish(report)
        for fn in self._callbacks:
            fn(self)
