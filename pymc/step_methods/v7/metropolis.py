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

"""Metropolis–Hastings, on the v7 step contract.

It is legacy :class:`pymc.step_methods.legacy.metropolis.Metropolis`'s algorithm, step for step,
so that both give the same draws from the same random stream; its tuning is the
:class:`~pymc.tuning.adapters.MetropolisTune` adapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from scipy import linalg, special

from pymc.bundles.model import LogpBundle
from pymc.pytensorf import floatX
from pymc.step_methods.base import Competence, Requirements, Stat, Step, StepState
from pymc.step_methods.params import Param, ParamField, Signal, SignalField
from pymc.tuning.adapters import MetropolisTune

if TYPE_CHECKING:
    from pytensor.graph.basic import Variable

    from pymc.initial_point.base import InitResult, InitStrategy
    from pymc.step_methods.base import Stats
    from pymc.tuning.adaptation import Adapter, OnBlock

__all__ = ["Metropolis", "MetropolisParams", "MetropolisSignals", "MetropolisState"]

Proposal = Literal["normal", "uniform", "cauchy", "laplace", "poisson"]
PROPOSALS = ("normal", "uniform", "cauchy", "laplace", "poisson")


class MetropolisParams(Param):
    # The proposal's scale factor: one per update; legacy starts it at shape (1,)
    scaling: ParamField[np.ndarray]


class MetropolisSignals(Signal):
    accepted: SignalField[np.ndarray]  # whether each update was accepted, shape (k,)
    accept_prob: SignalField[float]  # the iteration's mean acceptance probability


@dataclass(frozen=True)
class MetropolisState(StepState[MetropolisParams]):
    logp: float | None = None  # the log density at the position, in the bundle's dtype
    order: np.ndarray | None = None  # the order of the elementwise updates, shuffled each time


def _draw(proposal: str, S: np.ndarray, chol: np.ndarray | None, rng: np.random.Generator):
    """A zero-mean deviate, drawn as legacy's proposal distributions draw it."""
    if chol is not None:
        return np.dot(chol, rng.normal(size=chol.shape[0]))
    if proposal == "normal":
        return rng.normal(scale=S)
    if proposal == "uniform":
        return rng.uniform(low=-S, high=S, size=len(S))
    if proposal == "cauchy":
        return rng.standard_cauchy(size=np.size(S)) * S
    if proposal == "laplace":
        size = np.size(S)
        return (rng.standard_exponential(size=size) - rng.standard_exponential(size=size)) * S
    return rng.poisson(lam=S, size=np.size(S)) - S


def _logp(bundle: LogpBundle, x: np.ndarray) -> Any:
    """The log density, as a scalar of its own dtype.

    In float32, legacy's difference of two log densities is a float32 difference.
    """
    return np.asarray(bundle.logp(x))[()]


def _in_var_dtypes(x: np.ndarray, bundle: LogpBundle) -> np.ndarray:
    """Each coordinate rounded to its variable's dtype, as legacy's point dict rounds it.

    It matters when the block's raveled dtype is wider than a variable's, as for a float32
    variable next to an integer one. The log density doesn't change: its graph casts each
    variable to its dtype.
    """
    vars = bundle.space.vars
    if all(var.dtype == x.dtype for var in vars):
        return x
    rounded = x.copy()
    for var in vars:
        rounded[var.slice] = x[var.slice].astype(var.dtype)
    return rounded


def _accept(log_ratio: float, rng: np.random.Generator) -> bool:
    """Legacy's ``metrop_select``: a uniform is drawn only when the ratio is finite."""
    return bool(np.isfinite(log_ratio) and np.log(rng.uniform()) < log_ratio)


class Metropolis(Step[MetropolisState, LogpBundle, MetropolisParams, MetropolisSignals]):
    """Metropolis–Hastings with a random-walk proposal.

    Parameters
    ----------
    vars : list of Variable, optional
        The variables it samples; all the model's free variables by default.
    S : array, optional
        The proposal's standard deviations, one per coordinate (ones by default); a 2-D ``S`` is
        the covariance of a multivariate normal proposal.
    proposal : {"normal", "uniform", "cauchy", "laplace", "poisson"}
        The proposal distribution, for a 1-D ``S``.
    scaling : float or array
        The proposal's starting scale factor.
    tune : bool
        Whether the default schedule tunes ``scaling`` (with :class:`MetropolisTune`).
    tune_interval : int
        The iterations between two tunings.

    Notes
    -----
    Updates are elementwise, one coordinate at a time in a shuffled order, unless the block is a
    single scalar, or it holds a discrete variable and a multivariate one; then the whole block is
    updated at once. Proposals for discrete coordinates are rounded.
    """

    State, Bundle, Params, Signals = (
        MetropolisState,
        LogpBundle,
        MetropolisParams,
        MetropolisSignals,
    )
    stats = {
        "accept": Stat(np.float64, monitor="mean"),
        "accepted": Stat(np.float64),
        "scaling": Stat(np.float64, monitor="last"),
    }
    requirements = Requirements()
    adaptation_settings = ("tune", "tune_interval")
    default_tune = 1000

    def __init__(
        self,
        vars: Sequence[Variable] | None = None,
        *,
        S: np.ndarray | None = None,
        proposal: Proposal = "normal",
        scaling: float | np.ndarray = 1.0,
        tune: bool = True,
        tune_interval: int = 100,
    ):
        super().__init__(vars)
        if proposal not in PROPOSALS:
            raise ValueError(f"proposal must be one of {PROPOSALS}, not {proposal!r}")
        if S is not None:
            S = np.asarray(S)
            if S.ndim not in (1, 2):
                raise ValueError(f"Invalid rank for variance: {S.ndim}")
            if S.ndim == 2 and S.shape[0] != S.shape[1]:
                raise ValueError("Covariance matrix is not symmetric.")
        self.S = S
        self.proposal = proposal
        self.scaling = scaling
        self.tune = tune
        self.tune_interval = tune_interval
        self._chol = None if S is None or S.ndim == 1 else linalg.cholesky(S, lower=True)

    @classmethod
    def competence(cls, var: Variable, has_grad: bool) -> Competence:
        return Competence.COMPATIBLE

    def default_params(self, bundle: LogpBundle, init_result: InitResult) -> MetropolisParams:
        return MetropolisParams(scaling=np.atleast_1d(self.scaling).astype("d"))

    def default_init(self) -> InitStrategy:
        from pymc.initial_point.root import SupportPoint

        return SupportPoint()  # legacy starts the steps it is given without jitter

    def default_adapters(self) -> tuple[Adapter | OnBlock, ...]:
        if not self.tune:
            return ()
        tuner = MetropolisTune(
            MetropolisParams.scaling,
            accepted=MetropolisSignals.accepted,
            interval=self.tune_interval,
        )
        return (tuner,)

    @staticmethod
    def _elementwise(bundle: LogpBundle) -> bool:
        vars = bundle.space.vars
        scalar = len(vars) == 1 and vars[0].shape == ()
        discrete_multivariate = any(v.discrete for v in vars) and max(v.ndim_supp for v in vars) > 0
        return not (scalar or discrete_multivariate)

    def init(self, state: MetropolisState, bundle: LogpBundle) -> MetropolisState:
        changes: dict[str, Any] = {}
        if state.logp is None:
            changes["logp"] = _logp(bundle, state.position)
        if state.order is None:
            k = bundle.space.ndim if self._elementwise(bundle) else 1
            changes["order"] = np.arange(k, dtype=int)
        return state.replace(**changes) if changes else state

    def transition(
        self, state: MetropolisState, bundle: LogpBundle
    ) -> tuple[MetropolisState, Stats, MetropolisSignals]:
        assert state.logp is not None and state.order is not None, "init() completes the state"
        rng, scaling = state.rng, state.params.scaling
        S = self.S if self.S is not None else np.ones(bundle.space.ndim)
        delta = _draw(self.proposal, S, self._chol, rng) * scaling
        q0 = state.position
        discrete = np.concatenate(
            [np.full(v.size, v.discrete) for v in bundle.space.vars] or [np.zeros(0, bool)]
        )
        if discrete.any():
            if discrete.all():
                delta = np.round(delta, 0).astype("int64")
                q0 = q0.astype("int64")
                q = (q0 + delta).astype("int64")
            else:
                delta[discrete] = np.round(delta[discrete], 0)
                q = q0 + delta
        else:
            q = floatX(q0 + delta)

        logp = state.logp
        order = state.order
        k = len(order)
        log_ratios = np.zeros(k, dtype=float)
        accepted = np.zeros(k, dtype=bool)
        if k > 1:  # one coordinate at a time; with one, both ways are the same
            current = q0.copy()
            trial = q0.copy()
            order = order.copy()
            rng.shuffle(order)
            for i in order:
                trial[i] = q[i]
                trial_logp = _logp(bundle, trial)
                log_ratios[i] = trial_logp - logp
                accepted[i] = _accept(log_ratios[i], rng)
                if accepted[i]:
                    current[i] = trial[i]
                    logp = trial_logp
                else:
                    trial[i] = current[i]
            position = trial
        else:
            proposal_logp = _logp(bundle, q)
            log_ratios[0] = proposal_logp - logp
            accepted[0] = _accept(log_ratios[0], rng)
            position, logp = (q, proposal_logp) if accepted[0] else (q0, logp)

        accept = float(np.exp(special.logsumexp(np.minimum(log_ratios, 0)) - np.log(k)))
        stats = {
            "accept": accept,
            "accepted": float(np.mean(accepted)),
            "scaling": float(np.mean(scaling)),
        }
        new = state.replace(
            position=_in_var_dtypes(position, bundle),
            logp=logp,
            order=order,
            iteration=state.iteration + 1,
        )
        return new, stats, MetropolisSignals(accepted=accepted, accept_prob=accept)
