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

"""Today's step methods, run in the canonical loop.

:class:`LegacyStep` wraps a legacy step object (``pymc.step_methods.legacy``), or the steps
``pm.sample`` would assign, so that every sampler runs them. Each chain runs its own copy of the
legacy object, as ``pm.sample`` runs one, so the two give the same draws from the same seed.
"""

from __future__ import annotations

import copy

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pymc.bundles.model import PyMCBundle
from pymc.sampling.codec import register_pickled
from pymc.step_methods.base import Requirements, Stat, Step, StepState
from pymc.step_methods.params import Param, ParamField, Signal
from pymc.tuning.adaptation import Adapter

if TYPE_CHECKING:
    from pymc.comm.base import Comm
    from pymc.initial_point.base import InitResult, InitStrategy
    from pymc.model.core import Model
    from pymc.sampling.base import SampleRequest
    from pymc.step_methods.base import Stats
    from pymc.tuning.adaptation import OnBlock
    from pymc.tuning.schedule import ResolvedPhase

__all__ = [
    "LegacyBundle",
    "LegacyParams",
    "LegacySignals",
    "LegacyState",
    "LegacyStep",
    "LegacyTuning",
]

# pm.sample's names in sample_stats, for the stats legacy steps name otherwise
ARVIZ_NAMES = {
    "model_logp": "lp",
    "mean_tree_accept": "acceptance_rate",
    "depth": "tree_depth",
    "tree_size": "n_steps",
}
_DROPPED = ("tune", "in_warmup")  # phases say which draws are warmup
# A stat that a legacy step's progress bar shows under another name: Metropolis's accept
_PROGRESSBAR_NAMES = {"accept_rate": "accept"}


class LegacyParams(Param):
    tune: ParamField[bool]  # whether the legacy step still tunes itself


class LegacySignals(Signal):
    """Legacy steps tune themselves, so they offer no signals."""


def _copy(obj: Any) -> Any:
    """An independent copy of a legacy object, or of a state that holds one.

    Not ``copy.deepcopy``: it keeps functions, such as the closure over the compiled logp in
    HMC's integrator, so the copy would still call the original's compiled function and read
    its shared variables. A pickle round trip copies them along with everything they reach.
    """
    import cloudpickle

    return cloudpickle.loads(cloudpickle.dumps(obj))


@dataclass(frozen=True)
class LegacyState(StepState[LegacyParams]):
    # The chain's own copy of the legacy object, which init makes; its RNG is the state's rng
    legacy: Any = None
    tuning_stopped: bool = False  # whether the legacy object's stop_tuning has run

    def snapshot(self) -> LegacyState:
        return _copy(self)  # the legacy object and the rng stay linked


class LegacyBundle(PyMCBundle):
    """Space and postprocessing only: legacy steps compile their own functions."""


class LegacyTuning(Adapter[bool, None, bool]):
    """Keeps a legacy step tuning through the phase, and stops its tuning when the phase ends."""

    def read(self, signals: Signal) -> None:
        return None

    def init(self, current: bool, init_result: InitResult | None) -> bool:
        return bool(current)

    def update(self, a: bool, inputs: None, comm: Comm) -> bool:
        return True

    def propose(self, a: bool) -> bool:
        return True

    def final(self, a: bool) -> bool:
        return False


def _shown(method: Any) -> set[str]:
    """The stats a legacy step method's progress bar shows in ``pm.sample``.

    A legacy step names them in the fields of its ``_progressbar_config``; steps without
    columns, such as ``BinaryMetropolis``, show none.
    """
    _, fields = method._progressbar_config(1)
    return {_PROGRESSBAR_NAMES.get(field, field) for field in fields}


def _check_not_population(step: Any) -> None:
    from pymc.step_methods.legacy.arraystep import PopulationArrayStepShared
    from pymc.step_methods.legacy.compound import flatten_steps

    for method in flatten_steps(step):
        if isinstance(method, PopulationArrayStepShared):
            raise NotImplementedError(
                f"{type(method).__name__} is a population step, which the canonical loop runs "
                "from M6 on"
            )


class LegacyStep(Step[LegacyState, LegacyBundle, LegacyParams, LegacySignals]):
    """A legacy step method, run as a v7 step.

    ``LegacyStep(step)`` wraps a legacy step the user built: a step, a ``CompoundStep``, or a
    list of steps, which runs as one ``CompoundStep`` as in ``pm.sample``. It must sample every
    free variable. ``LegacyStep.assign(model)`` picks the step methods ``pm.sample`` picks for
    ``step=None``, and builds them after initialization, as ``pm.sample`` does.

    Stats are merged as ``pm.sample`` merges a compound step's: a stat that one block declares
    keeps its name, and one that several blocks declare gets a last axis, one entry per block.
    The stats that a block's own progress bar shows in ``pm.sample``, such as NUTS's divergences,
    step size and tree size, are sent to the run's monitors: each progress event carries their
    latest values, as ``pm.sample``'s bar shows them.
    """

    State, Bundle, Params, Signals = LegacyState, LegacyBundle, LegacyParams, LegacySignals
    requirements = Requirements()

    def __init__(self, step: Any):
        from pymc.sampling.mcmc import get_default_tune_steps
        from pymc.step_methods.legacy.compound import CompoundStep

        if isinstance(step, Sequence):
            step = CompoundStep(list(step))
        _check_not_population(step)
        super().__init__(step.vars)
        self.step = step
        self.default_tune = get_default_tune_steps(step, None)
        self._assigned: Mapping[type, list[Any]] | None = None  # step classes, for assign()
        self._model: Model | None = None
        self._tune: int | None = None  # warmup and draw iterations, set by bind()
        self._draws: int | None = None
        self._set_stats()

    @classmethod
    def assign(cls, model: Model) -> LegacyStep:
        """The steps ``pm.sample(step=None)`` assigns; ``bind`` builds them."""
        from pymc.sampling.mcmc import assign_step_methods
        from pymc.step_methods import STEP_METHODS

        _, assigned = assign_step_methods(model, None, methods=STEP_METHODS)
        self = cls.__new__(cls)
        Step.__init__(self, None)
        self.step = None
        tunes = [getattr(step_cls, "default_tune_steps", None) for step_cls in assigned]
        self.default_tune = max((1000 if t is None else t for t in tunes), default=1000)
        self._assigned = assigned
        self._model = model
        self._tune = self._draws = None
        self.stats = {}
        return self

    def _set_stats(self) -> None:
        """Merge the legacy object's stats; see the class docstring."""
        from pymc.step_methods.legacy.compound import flatten_steps

        self._samplers: list[dict[str, Any]] = list(self.step.stats_dtypes)
        self._blocks: dict[str, list[int]] = {}  # stat → the blocks that declare it
        for i, sampler in enumerate(self._samplers):
            for name in sampler:
                if name not in _DROPPED:
                    self._blocks.setdefault(name, []).append(i)
        shown = set().union(*(_shown(method) for method in flatten_steps(self.step)))
        stats = {}
        for name, blocks in self._blocks.items():
            if name == "warning":
                stats[name] = Stat(object, warning=True)
                continue
            dtype = np.result_type(*(np.dtype(self._samplers[i][name]) for i in blocks))
            shape = () if len(blocks) == 1 else (len(blocks),)
            monitor: Literal["last"] | None = "last" if name in shown else None
            stats[name] = Stat(dtype, shape, arviz_name=ARVIZ_NAMES.get(name), monitor=monitor)
        self.stats = stats

    @property
    def _exclusive_nuts(self) -> bool:
        from pymc.step_methods.legacy.hmc.nuts import NUTS

        assigned = self._assigned or {}
        return len(assigned) == 1 and issubclass(next(iter(assigned)), NUTS)

    # Setup

    def check_request(self, request: SampleRequest) -> None:
        """Raise for what legacy steps can't do; before anything is compiled."""
        if request.model_transform is not None:
            raise ValueError(
                "Legacy steps compile their own functions from the model, so they can't run "
                "with a model_transform"
            )

    def bind(
        self,
        schedule: Sequence[ResolvedPhase],
        bundle: LegacyBundle,
        init_result: InitResult,
        seeds: Sequence[int],
        *,
        compile_kwargs: dict,
    ) -> LegacyStep:
        """A copy that knows the run's warmup and draws, with its legacy object built.

        The steps ``assign`` picked are built with the request's ``compile_kwargs``, as
        ``pm.sample`` builds them; a legacy object the user built is already compiled.
        """
        tune = draws = 0
        for resolved in schedule:
            bound = resolved.phase.until.max_iterations()
            assert bound is not None, "check_schedule rejects unbounded phases"
            if resolved.phase.warmup:
                tune += bound
            else:
                draws += bound
        bound_step = copy.copy(self)
        bound_step._tune, bound_step._draws = tune, draws
        if self.step is None:
            bound_step.step = self._build(bundle, init_result, seeds, compile_kwargs)
            bound_step._set_stats()
        return bound_step

    def _build(
        self,
        bundle: LegacyBundle,
        init_result: InitResult,
        seeds: Sequence[int],
        compile_kwargs: dict,
    ) -> Any:
        """Build the assigned steps as pm.sample does, from the first chain's starting point."""
        from pymc.sampling.mcmc import instantiate_steppers
        from pymc.step_methods.legacy.compound import CompoundStep
        from pymc.step_methods.legacy.hmc import quadpotential
        from pymc.step_methods.legacy.hmc.nuts import NUTS

        model = self._model
        assert model is not None and self._assigned is not None
        first = bundle.space.unravel(init_result.positions[0])
        if self._exclusive_nuts:  # init_nuts's jitter+adapt_diag
            logp_dlogp_func = model.logp_dlogp_function(ravel_inputs=True, **compile_kwargs)
            logp_dlogp_func.trust_input = True
            mean = np.mean(init_result.positions, axis=0)
            var = np.ones_like(mean)
            potential = quadpotential.QuadPotentialDiagAdapt(len(var), mean, var, 10, rng=seeds[0])
            return NUTS(
                potential=potential,
                model=model,
                rng=seeds[0],
                initial_point=first,
                logp_dlogp_func=logp_dlogp_func,
            )
        step = instantiate_steppers(
            model,
            steps=[],
            selected_steps=self._assigned,
            initial_point=first,
            compile_kwargs=compile_kwargs,
        )
        if isinstance(step, list):
            step = CompoundStep(step)
        _check_not_population(step)
        return step

    def default_params(self, bundle: LegacyBundle, init_result: InitResult) -> LegacyParams:
        return LegacyParams(tune=bool(self._tune))

    def default_init(self) -> InitStrategy:
        from pymc.initial_point.root import SupportPoint

        # pm.sample jitters only the starting points of the NUTS it assigns (init="auto")
        return SupportPoint(jitter=self._exclusive_nuts)

    def default_adapters(self) -> tuple[Adapter | OnBlock, ...]:
        return (LegacyTuning(LegacyParams.tune),)

    # Sampling

    def init(self, state: LegacyState, bundle: LegacyBundle) -> LegacyState:
        """Give the chain its own legacy object, set up as pm.sample sets it up for a chain."""
        if state.legacy is not None:
            return state
        if self.step is None or self._tune is None or self._draws is None:
            raise RuntimeError("bind() the LegacyStep before it runs")
        legacy = _copy(self.step)
        legacy.setup_chain(state.rng, self._tune, self._draws)
        legacy.tune = bool(self._tune)
        if hasattr(legacy, "reset_tuning"):
            legacy.reset_tuning()
        if hasattr(legacy, "iter_count"):
            legacy.iter_count = 0
        return state.replace(legacy=legacy)

    def transition(
        self, state: LegacyState, bundle: LegacyBundle
    ) -> tuple[LegacyState, Stats, LegacySignals]:
        legacy = state.legacy
        if not state.params.tune and not state.tuning_stopped:
            legacy.stop_tuning()
            state = state.replace(tuning_stopped=True)
        point, sampler_stats = legacy.step(bundle.space.unravel(state.position))
        position = bundle.space.ravel(point)
        new = state.replace(
            position=position.astype(state.position.dtype, copy=False),
            iteration=state.iteration + 1,
        )
        return new, self._merge(sampler_stats), LegacySignals()

    def _merge(self, sampler_stats: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for name, blocks in self._blocks.items():
            if name == "warning":
                warnings = [sampler_stats[i].get(name) for i in blocks]
                warnings = [w for w in warnings if w is not None]
                stats[name] = (
                    None if not warnings else warnings[0] if len(warnings) == 1 else tuple(warnings)
                )
                continue
            # A value a block leaves out is recorded as zero, as pm.sample's trace records it
            values = [
                np.asarray(sampler_stats[i].get(name, 0), dtype=self._samplers[i][name])
                for i in blocks
            ]
            stats[name] = values[0] if len(values) == 1 else np.stack(values, axis=-1)
        return stats


register_pickled(LegacyStep)  # legacy objects hold compiled functions
register_pickled(LegacyState)
