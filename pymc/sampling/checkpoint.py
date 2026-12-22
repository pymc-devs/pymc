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

"""Checkpoints, run records, and the encoded form storage writes them in.

Nothing that storage keeps is pickled: every record is an :class:`Encoded`, arrays plus JSON.
Each sampler's checkpoint extends :class:`ChainCheckpoint`, and its codec turns it into an
:class:`Encoded` record and back.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeAlias, TypeVar

import numpy as np

from pymc.tuning.schedule import PhaseProgress

__all__ = [
    "ChainCheckpoint",
    "Checkpoint",
    "CheckpointCodec",
    "CkptT",
    "Encoded",
    "JSONValue",
    "OpaqueCheckpoint",
    "RunRecord",
]


JSONValue: TypeAlias = "None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]"


@dataclass(frozen=True)
class Encoded:
    """What storage writes natively: a zarr group, a DataTree node."""

    arrays: Mapping[str, np.ndarray]  # by path, e.g. "state/params/inverse_mass_matrix/diag"
    attrs: Mapping[
        str, JSONValue
    ]  # builtin types, arguments and scalars; an array appears as its path


@dataclass(frozen=True)
class RunRecord:
    """What ``Storage.begin`` stores once, for a resume."""

    sampler_name: str
    fingerprint: str  # the bundle's
    spec: Encoded  # the spec, as the sampler records it
    checkpoint_format: str | None  # its codec's format; None: the sampler saves no checkpoints


@dataclass(frozen=True, kw_only=True)
class ChainCheckpoint:
    """The base of every sampler's checkpoint; PyMC reads only these fields."""

    progress: PhaseProgress  # where the chain is in the schedule
    boundary: Literal["phase_end", "end"] | None = None  # set at a phase end and the chain's end


@dataclass(frozen=True, kw_only=True)
class OpaqueCheckpoint(ChainCheckpoint):
    """A checkpoint in a library's own binary format."""

    data: bytes  # PyMC stores it as one uint8 array and never reads it


CkptT = TypeVar("CkptT", bound=ChainCheckpoint)  # what one chain's checkpoint holds


class CheckpointCodec(Protocol[CkptT]):
    """How a sampler's checkpoints are stored."""

    format: str  # family and version, e.g. "pymc/1", "nutpie/1"

    def encode(self, payload: CkptT) -> Encoded: ...

    def decode(self, encoded: Encoded, format: str) -> CkptT:
        """Decode a checkpoint; raises for a version it can't read."""
        ...


@dataclass(frozen=True)
class Checkpoint(Generic[CkptT]):
    """What ``Sampler.resume`` receives, decoded by the sampler's codec."""

    run: RunRecord
    chains: Mapping[int, CkptT]  # each chain's latest; a shard's chains share one payload
