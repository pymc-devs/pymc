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

"""The storage contract: where draws and checkpoints go.

The :class:`Storage` object stays in the calling process and runs the run's lifecycle. Each
chain writes through its own :class:`ChainWriter`, in the chain's worker or in the calling
process. The details are finalized with PyMC's storages (M3).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pymc.bundles.base import DrawBatch
from pymc.exceptions import UnsupportedControl
from pymc.monitors.base import RunReport
from pymc.sampling.checkpoint import Encoded, RunRecord
from pymc.sampling.spec import RunSpec
from pymc.tuning.schedule import PhaseProgress

if TYPE_CHECKING:
    from xarray import DataTree

__all__ = [
    "ChainWriter",
    "CheckpointRecord",
    "Storage",
    "StorageCapabilities",
    "StoredRun",
]


@dataclass(frozen=True)
class StorageCapabilities:
    durable: bool  # outlives the process: needed to resume after a crash
    variable_shapes: bool  # can store draws whose shapes change during a run
    worker_writes: bool  # worker processes write to it directly


@dataclass(frozen=True)
class CheckpointRecord:
    """A checkpoint as stored: a header storage reads, and a payload only the codec decodes."""

    chains: tuple[int, ...]  # the chains it holds: one, or a shard's
    draw: int  # draws stored before it, in each of its chains; resume drops later ones
    progress: PhaseProgress  # the checkpoint's ChainCheckpoint fields, copied by the recorder
    boundary: Literal["phase_end", "end"] | None
    format: str  # the sampler's codec, when the checkpoint was saved
    payload: Encoded


@dataclass(frozen=True)
class StoredRun:
    """What ``Storage.resume`` returns: still encoded."""

    run: RunRecord
    chains: Mapping[int, CheckpointRecord]  # each chain's latest; a shard's chains share one
    allow_pickle: bool = False  # set by the storage's opt-in; only legacy steps need it


class Storage(ABC):
    """Where a run's draws and checkpoints go."""

    draws_per_batch: int  # a full batch, for each chain
    checkpoint_every: int | None  # draws between checkpoints; None: only the required ones

    @property
    @abstractmethod
    def capabilities(self) -> StorageCapabilities:
        """Per instance: the same storage type can differ, e.g. zarr on disk and in memory."""

    # In the calling process, during setup

    @abstractmethod
    def begin(self, spec: RunSpec, run: RunRecord) -> None:
        """Prepare a new run."""

    @abstractmethod
    def resume(self) -> StoredRun | None:
        """The run it already holds; ``None`` if it holds none.

        Raises ``UnsupportedControl`` for a run whose sampler saves no checkpoints, before it
        drops any draw.
        """

    # In the calling process, to extend a finished run

    def reopen(self) -> StoredRun:
        """The finished run it holds; raises otherwise."""
        raise UnsupportedControl("reopen", type(self).__name__)

    def extend(self, spec: RunSpec, run: RunRecord) -> None:
        """Grow the arrays for appended phases, and rewrite the run record."""
        raise UnsupportedControl("extend", type(self).__name__)

    @abstractmethod
    def chain_writer(self, chain: int) -> ChainWriter: ...

    # In the calling process, at the end, and for reading

    @abstractmethod
    def finalize(self, report: RunReport) -> None:
        """Flush, store the report, write the final status and release the lock."""

    @abstractmethod
    def to_datatree(self) -> DataTree:
        """Every batch written so far."""

    def result(self) -> DataTree:
        """What ``pymc.sample`` returns."""
        return self.to_datatree()


class ChainWriter(ABC):
    """Writes one chain's draws and checkpoints; picklable when ``worker_writes``."""

    @abstractmethod
    def write(self, batch: DrawBatch) -> None: ...

    @abstractmethod
    def save_checkpoint(self, record: CheckpointRecord) -> None:
        """Save a checkpoint; the draws before it are already written."""

    def close(self) -> None:
        """Flush, when the chain ends."""
        return None
