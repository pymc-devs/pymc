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

"""The comm of a group with a single shard: every collective returns its input."""

from __future__ import annotations

from typing import Final, Literal

import numpy as np

from pymc.comm.base import Comm

__all__ = ["IDENTITY", "IdentityComm"]


class IdentityComm(Comm):
    """One shard holds the whole group, so collectives have nothing to combine."""

    @property
    def rank(self) -> int:
        return 0

    @property
    def size(self) -> int:
        return 1

    def allreduce(self, x: np.ndarray, op: Literal["sum", "max", "min"] = "sum") -> np.ndarray:
        if op not in ("sum", "max", "min"):
            raise ValueError(f"Unknown reduction {op!r}")
        return x

    def allgather(self, x: np.ndarray) -> np.ndarray:
        return x

    def __repr__(self) -> str:
        return "IDENTITY"


IDENTITY: Final = IdentityComm()
