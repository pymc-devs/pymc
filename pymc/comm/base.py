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

"""The contract of cross-chain communication.

Population steps and adapters that pool across chains follow the SPMD model: every shard runs
the same code on its own slice of the members, and combines values with the others only
through collectives. A collective is a call where every shard contributes a value, waits for the
others, and gets the combined result.

Rules:

1. Every shard calls the same collectives in the same order.
2. A comm is passed as an argument, and never stored.
3. Results agree across shard counts up to floating-point rounding.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

__all__ = ["Comm"]


class Comm(ABC):
    """Joins the shards of one group of chains."""

    @property
    @abstractmethod
    def rank(self) -> int:
        """The position of this shard among the group's shards."""

    @property
    @abstractmethod
    def size(self) -> int:
        """The number of shards in the group."""

    @abstractmethod
    def allreduce(self, x: np.ndarray, op: Literal["sum", "max", "min"] = "sum") -> np.ndarray:
        """``x`` combined elementwise over every shard."""

    @abstractmethod
    def allgather(self, x: np.ndarray) -> np.ndarray:
        """Every shard's ``x``, concatenated along the first (member) axis in rank order."""
