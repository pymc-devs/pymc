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

"""The covariance contract, shared by initialization's approximations and by adaptation.

HMC's inverse mass matrix is a covariance: momentum is drawn from N(0, M), and tuning sets
M⁻¹ to an estimate of the posterior covariance. Concrete structures (diagonal, dense,
low rank plus diagonal, ...) subclass :class:`Covariance`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from pymc.registry import register

__all__ = ["Covariance"]


class Covariance(ABC):
    """A covariance matrix Σ, with the operations steps and adapters need."""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        register(cls)  # recorded in adapter states, params and approximations

    @abstractmethod
    def __matmul__(self, v: np.ndarray) -> np.ndarray:
        """Σ v."""

    @abstractmethod
    def diag(self) -> np.ndarray:
        """The diagonal of Σ."""

    @abstractmethod
    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """X ~ N(0, Σ)."""

    @abstractmethod
    def draw_inverse(self, rng: np.random.Generator) -> np.ndarray:
        """X ~ N(0, Σ⁻¹)."""
