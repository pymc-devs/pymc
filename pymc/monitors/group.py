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

"""Several monitors behind one."""

from __future__ import annotations

import logging
import time

from collections.abc import Sequence
from typing import Any

from pymc.monitors.base import (
    Monitor,
    ProgressEvent,
    RunInfo,
    RunReport,
    SamplingWarning,
)

__all__ = ["MonitorGroup"]

_log = logging.getLogger(__name__)


class MonitorGroup(Monitor):
    """Sends every event to each of its monitors, in order.

    Each monitor gets progress events at most every ``progress_interval`` seconds of its own,
    per chain. A monitor that raises can't stop the run: the error is logged and kept in
    ``errors``, at the monitor's position, and the monitor gets no more events. It stays in
    ``monitors``, and ``revive`` sends it events again.
    """

    def __init__(self, monitors: Sequence[Monitor] = ()):
        self.monitors = tuple(monitors)
        # What each monitor raised, at its position; None while it gets events
        self.errors: list[Exception | None] = [None] * len(self.monitors)
        self.progress_interval = min(
            (monitor.progress_interval for monitor in self.monitors), default=0.1
        )
        self._last_progress: dict[tuple[int, int], float] = {}  # (monitor, chain) → time

    def revive(self) -> None:
        """Send events to every monitor again; one that raised has missed the events since."""
        self.errors = [None] * len(self.monitors)

    def _call(self, i: int, method: str, *args: Any) -> None:
        if self.errors[i] is not None:
            return
        monitor = self.monitors[i]
        try:
            getattr(monitor, method)(*args)
        except Exception as error:
            _log.exception("The monitor %r failed in %s; it gets no more events", monitor, method)
            self.errors[i] = error

    def _all(self, method: str, *args: Any) -> None:
        for i in range(len(self.monitors)):
            self._call(i, method, *args)

    def on_start(self, info: RunInfo) -> None:
        self._all("on_start", info)

    def on_progress(self, event: ProgressEvent) -> None:
        now = time.monotonic()
        for i, monitor in enumerate(self.monitors):
            key = (i, event.chain)
            if now - self._last_progress.get(key, -float("inf")) >= monitor.progress_interval:
                self._last_progress[key] = now
                self._call(i, "on_progress", event)

    def on_phase_end(self, event: ProgressEvent) -> None:
        self._all("on_phase_end", event)

    def on_warning(self, warning: SamplingWarning) -> None:
        self._all("on_warning", warning)

    def on_finish(self, report: RunReport) -> None:
        self._all("on_finish", report)
