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

"""PyMC's adapters for proposal scales."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pymc.initial_point.base import InitResult
from pymc.registry import recordable
from pymc.step_methods.params import Signal, SignalRef
from pymc.tuning.adaptation import Adapter

if TYPE_CHECKING:
    from pymc.comm.base import Comm

__all__ = [
    "AcceptanceScale",
    "AcceptanceScaleState",
    "MetropolisTune",
    "MetropolisTuneState",
    "metropolis_tune_factor",
]


def metropolis_tune_factor(acc_rate: np.ndarray) -> np.ndarray:
    """The factor legacy Metropolis multiplies its scaling by, from the acceptance rates.

    ======== ========
    Rate     Factor
    ======== ========
    < 0.001  0.1
    < 0.05   0.5
    < 0.2    0.9
    > 0.95   10
    > 0.75   2
    > 0.5    1.1
    ======== ========

    Otherwise the scaling doesn't change.
    """
    return np.where(
        acc_rate < 0.001,
        0.1,
        np.where(
            acc_rate < 0.05,
            0.5,
            np.where(
                acc_rate < 0.2,
                0.9,
                np.where(
                    acc_rate > 0.95,
                    10.0,
                    np.where(acc_rate > 0.75, 2.0, np.where(acc_rate > 0.5, 1.1, 1.0)),
                ),
            ),
        ),
    )


@recordable
@dataclass(frozen=True)
class MetropolisTuneState:
    scaling: np.ndarray  # the scaling in effect
    accepted: np.ndarray  # acceptances per coordinate since the last tuning
    count: int  # iterations since the last tuning


class MetropolisTune(Adapter[np.ndarray, np.ndarray, MetropolisTuneState]):
    """Legacy Metropolis's tuning: every ``interval`` iterations, scale by the acceptance rate.

    The timing is legacy's. After iterations ``k * interval``, the scaling is multiplied by
    ``metropolis_tune_factor`` of each coordinate's acceptance rate over the last ``interval``
    iterations, and the new value is used from the next iteration on. A tuning that falls due
    after the phase's last iteration is never applied, so ``final`` is the scaling in effect.
    """

    accepted: SignalRef[Any, np.ndarray]  # whether each coordinate's proposal was accepted
    interval: int = 100

    def read(self, signals: Signal) -> np.ndarray:
        return self.accepted.get(signals)

    def init(self, current: np.ndarray, init_result: InitResult | None) -> MetropolisTuneState:
        return MetropolisTuneState(
            scaling=np.asarray(current), accepted=np.zeros((), dtype=int), count=0
        )

    def _tuned(self, a: MetropolisTuneState) -> np.ndarray:
        return a.scaling * metropolis_tune_factor(a.accepted / float(self.interval))

    def update(self, a: MetropolisTuneState, inputs: np.ndarray, comm: Comm) -> MetropolisTuneState:
        if a.count == self.interval:  # the iteration just done used the tuned scaling
            a = MetropolisTuneState(self._tuned(a), np.zeros((), dtype=int), 0)
        return MetropolisTuneState(a.scaling, a.accepted + inputs, a.count + 1)

    def propose(self, a: MetropolisTuneState) -> np.ndarray:
        return self._tuned(a) if a.count == self.interval else a.scaling

    def final(self, a: MetropolisTuneState) -> np.ndarray:
        return a.scaling


@recordable
@dataclass(frozen=True)
class AcceptanceScaleState:
    log_scale: np.ndarray
    t: int  # iterations so far


class AcceptanceScale(Adapter[np.ndarray, float, AcceptanceScaleState]):
    """Robbins–Monro on the log scale, toward an acceptance rate: ``log s += t^-0.6 (α - target)``.

    Its steps shrink, so the adaptation diminishes and it can run while draws are kept.
    """

    validity = "diminishing"

    accept: SignalRef[Any, float]  # the acceptance probability of the iteration
    target_rate: float = 0.234

    def read(self, signals: Signal) -> float:
        return float(self.accept.get(signals))

    def init(self, current: np.ndarray, init_result: InitResult | None) -> AcceptanceScaleState:
        return AcceptanceScaleState(np.log(np.asarray(current, dtype=float)), 0)

    def update(self, a: AcceptanceScaleState, inputs: float, comm: Comm) -> AcceptanceScaleState:
        t = a.t + 1
        return AcceptanceScaleState(a.log_scale + t**-0.6 * (inputs - self.target_rate), t)

    def propose(self, a: AcceptanceScaleState) -> np.ndarray:
        return np.exp(a.log_scale)

    def final(self, a: AcceptanceScaleState) -> np.ndarray:
        return np.exp(a.log_scale)
