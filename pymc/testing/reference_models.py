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

"""Models whose posterior can be drawn from exactly, for the conformance kit.

Each is a prior-only model, so its posterior is known: the kit starts chains from exact draws
and checks that a step keeps them distributed as the posterior. Draws are in the bundle's space:
each free variable's value variable, raveled, in the model's order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from scipy import special

if TYPE_CHECKING:
    from pymc.model.core import Model
    from pymc.step_methods.base import Step

__all__ = ["REFERENCE_MODELS", "ReferenceModel", "for_step"]


@dataclass(frozen=True)
class ReferenceModel:
    """A model, its exact draws, and their mean and covariance, all in the bundle's space."""

    name: str
    build: Callable[[], Model]
    draw: Callable[[np.random.Generator, int], np.ndarray]  # (rng, n) → (n, ndim)
    mean: np.ndarray
    cov: np.ndarray
    discrete: bool = False


def _iid_normal() -> ReferenceModel:
    import pymc as pm

    mu, sigma = np.array([1.0, -2.0, 0.5]), np.array([1.0, 2.0, 0.5])

    def build() -> Model:
        with pm.Model() as model:
            pm.Normal("x", mu=mu, sigma=sigma)
        return model

    return ReferenceModel(
        "iid_normal",
        build,
        lambda rng, n: rng.normal(mu, sigma, size=(n, 3)),
        mean=mu,
        cov=np.diag(sigma**2),
    )


def _correlated_normal() -> ReferenceModel:
    """A normal whose covariance has condition number 10³."""
    import pymc as pm

    rotation = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    cov = rotation @ np.diag([1e-1, 1.0, 1e2]) @ rotation.T
    mu = np.array([0.5, -1.0, 2.0])
    chol = np.linalg.cholesky(cov)

    def build() -> Model:
        with pm.Model() as model:
            pm.MvNormal("x", mu=mu, cov=cov)
        return model

    return ReferenceModel(
        "correlated_normal",
        build,
        lambda rng, n: mu + rng.normal(size=(n, 3)) @ chol.T,
        mean=mu,
        cov=cov,
    )


def _gamma() -> ReferenceModel:
    """A positive variable, sampled on the log scale."""
    import pymc as pm

    alpha, beta = 3.0, 2.0

    def build() -> Model:
        with pm.Model() as model:
            pm.Gamma("g", alpha=alpha, beta=beta)
        return model

    return ReferenceModel(
        "gamma",
        build,
        lambda rng, n: np.log(rng.gamma(alpha, 1 / beta, size=(n, 1))),
        mean=np.array([special.digamma(alpha) - np.log(beta)]),
        cov=np.array([[special.polygamma(1, alpha)]]),
    )


def _poisson() -> ReferenceModel:
    import pymc as pm

    rate = 4.0

    def build() -> Model:
        with pm.Model() as model:
            pm.Poisson("n", rate, shape=2)
        return model

    return ReferenceModel(
        "poisson",
        build,
        lambda rng, n: rng.poisson(rate, size=(n, 2)),
        mean=np.full(2, rate),
        cov=np.diag(np.full(2, rate)),
        discrete=True,
    )


REFERENCE_MODELS: tuple[ReferenceModel, ...] = (
    _iid_normal(),
    _correlated_normal(),
    _gamma(),
    _poisson(),
)


def for_step(
    step: Step, models: Sequence[ReferenceModel] = REFERENCE_MODELS
) -> list[ReferenceModel]:
    """The reference models a step can sample, by its requirements and its competence."""
    from pymc.step_methods.legacy.compound import Competence

    requirements = step.requirements
    chosen = []
    for reference in models:
        if reference.discrete and (requirements.gradient or requirements.values == "continuous"):
            continue
        if not reference.discrete and requirements.values == "discrete":
            continue
        model = reference.build()
        if all(
            step.competence(rv, not reference.discrete) > Competence.INCOMPATIBLE
            for rv in model.free_RVs
        ):
            chosen.append(reference)
    return chosen
