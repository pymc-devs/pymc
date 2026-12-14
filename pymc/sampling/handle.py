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

"""The run handle: the user's view of a running sampler."""

from __future__ import annotations

import logging
import warnings

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, Literal, Self, TypeAlias

from pymc.exceptions import UnsupportedControl
from pymc.monitors.base import ProgressEvent
from pymc.sampling.spec import SamplerCapabilities

if TYPE_CHECKING:
    from types import TracebackType

    from xarray import DataTree

__all__ = ["RunHandle", "RunStatus"]


RunStatus: TypeAlias = Literal[
    "pending", "running", "paused", "stopping", "finished", "stopped", "cancelled", "failed"
]

# A run is done once its status is one of these
_FINAL: Final = frozenset({"finished", "stopped", "cancelled", "failed"})

_log = logging.getLogger(__name__)


class RunHandle(ABC):
    """What ``Sampler.start`` returns: the run's status, progress, controls and result.

    The controls act at each chain's next control point. Each raises ``UnsupportedControl``
    unless the sampler's ``capabilities.controls`` lists it and the handle overrides it.
    """

    @property
    @abstractmethod
    def status(self) -> RunStatus: ...

    @property
    @abstractmethod
    def capabilities(self) -> SamplerCapabilities: ...

    # Controls

    def pause(self) -> None:
        raise UnsupportedControl("pause")

    def resume(self) -> None:
        raise UnsupportedControl("resume")

    def stop(self) -> None:
        """Checkpoint every chain, then end the run; it can be resumed."""
        raise UnsupportedControl("stop")

    def cancel(self) -> None:
        """End the run at once; a resume starts from the last checkpoint."""
        raise UnsupportedControl("cancel")

    def checkpoint(self, timeout: float | None = None) -> None:
        """Return once every chain has saved a checkpoint."""
        raise UnsupportedControl("checkpoint")

    # Watching the run

    @abstractmethod
    def progress(self) -> Mapping[int, ProgressEvent]:
        """Each chain's latest progress event."""

    @abstractmethod
    def add_done_callback(self, fn: Callable[[RunHandle], None]) -> None:
        """Call ``fn(handle)`` once the run is done."""

    # The result

    @abstractmethod
    def result(self, timeout: float | None = None) -> DataTree:
        """Wait until the run is done, and return the storage's result."""

    @abstractmethod
    async def wait_async(self) -> DataTree:
        """``result()`` for asyncio code."""

    # Scoping the run to a with block

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """End a run that is still going, and wait until it has ended.

        The run is stopped, so it can be resumed, or cancelled when its sampler can cancel but
        not stop. One that can do neither is left to finish, with a warning, and isn't waited
        for. An exception raised in the block always propagates: an error while ending the run
        is logged, and raised only when the block raised nothing.
        """
        if self.status in _FINAL:
            return
        controls = self.capabilities.controls
        try:
            if "stop" in controls:
                self.stop()
            elif "cancel" in controls:
                self.cancel()
            else:
                warnings.warn(
                    "The run can be neither stopped nor cancelled, so it goes on after its "
                    "with block",
                    stacklevel=2,
                )
                return
            self.result()  # stop and cancel return at once; this waits until the run has ended
        except Exception:
            if exc is None:
                raise
            _log.exception("Ending the run after an error in its with block failed")
