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

"""PyMC's MCMC sampler, :class:`StepSampler`: its spec, its checkpoint codec and its record.

A step sampler runs a :class:`~pymc.step_methods.base.Step` in the canonical loop
(:func:`~pymc.sampling.step.loop.run_chain`). Its runner decides where the chains run:
:class:`~pymc.sampling.runners.inline.InlineRunner` runs them in the calling thread.
"""

from __future__ import annotations

import dataclasses
import functools

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any, Self

from pymc.sampling.base import Sampler, SampleRequest
from pymc.sampling.checkpoint import Encoded
from pymc.sampling.codec import check_recordable, decode_value, encode_run_spec, encode_value
from pymc.sampling.spec import RunSpec
from pymc.sampling.step.loop import ControlPoint

if TYPE_CHECKING:
    from pymc.initial_point.base import InitStrategy
    from pymc.model.core import Model
    from pymc.monitors.base import Monitor
    from pymc.sampling.handle import RunHandle
    from pymc.sampling.runners.inline import InlineRunner
    from pymc.sampling.spec import SamplerCapabilities
    from pymc.step_methods.base import Step, StepState
    from pymc.storage.base import Storage
    from pymc.tuning.schedule import Schedule

__all__ = [
    "CoverageError",
    "StepCheckpointCodec",
    "StepRunSpec",
    "StepSampler",
    "decode_record",
]


class CoverageError(ValueError):
    """The step doesn't sample every free variable exactly once."""


@dataclass(frozen=True, kw_only=True)
class StepRunSpec(RunSpec):
    """A step sampler's spec: the step, and each chain's starting state."""

    step: Step
    states: Mapping[int, StepState] = field(default_factory=dict)  # chain → its starting state


class StepCheckpointCodec:
    """Step samplers' checkpoints, ``ControlPoint``s, recorded field by field.

    Arrays are stored as arrays and everything else as JSON, so nothing is pickled, unless a
    state's type registered a pickled encoder.
    """

    format = "pymc/1"

    def encode(self, payload: ControlPoint) -> Encoded:
        return encode_value(payload)

    def decode(self, encoded: Encoded, format: str, *, allow_pickle: bool = False) -> ControlPoint:
        if format != self.format:
            raise ValueError(f"{type(self).__name__} reads {self.format!r}, not {format!r}")
        return decode_value(encoded, allow_pickle=allow_pickle)


def decode_record(encoded: Encoded, model: Model, *, allow_pickle: bool = False) -> StepRunSpec:
    """The spec that :meth:`StepSampler.record` recorded, with its bundle compiled from ``model``.

    It raises when the bundle compiled from ``model`` has another fingerprint than the recorded
    one: the model changed since the run was recorded.
    """
    from pymc.bundles.model import ModelBundleCache

    run = decode_value(encoded, model=model, allow_pickle=allow_pickle)
    step = run["step"]
    bundle = ModelBundleCache(model).get(step.Bundle, step.vars)
    if bundle.fingerprint != run["fingerprint"]:
        raise ValueError(
            "The model isn't the one the run was recorded with: its bundle's fingerprint differs"
        )
    return StepRunSpec(
        description=run["description"],
        bundle=bundle,
        init_result=run["init_result"],
        schedule=run["schedule"],
        stats=run["stats"],
        seeds=run["seeds"],
        step=step,
        states=dict(enumerate(run["states"])),
    )


def _check_coverage(model: Model, step: Step) -> None:
    """Each free variable must be sampled exactly once."""
    from pymc.bundles.model import _value_var

    names = [var.name for var in model.value_vars]
    if step.vars is None:
        return
    covered = [str(_value_var(model, var).name) for var in step.vars]
    missing = [name for name in names if name not in covered]
    twice = sorted({name for name in covered if covered.count(name) > 1})
    if missing or twice:
        problems = []
        if missing:
            problems.append(f"{missing} aren't sampled by any step")
        if twice:
            problems.append(f"{twice} are sampled twice")
        raise CoverageError(
            f"{type(step).__name__} must sample every free variable once: " + "; ".join(problems)
        )


def describe(model: Model, step: Step, space_names: tuple[str, ...]) -> str:
    """``"Metropolis: [x, s]"``, as ``pymc.sample`` logs it: the step and its variables."""
    values = {var.name: var for var in model.value_vars}
    names = [
        str(model.values_to_rvs[values[name]].name) if name in values else name
        for name in space_names
    ]
    return f"{type(step).__name__}: [{', '.join(names)}]"


@dataclass(frozen=True, eq=False)
class StepSampler(Sampler[StepRunSpec, ControlPoint]):
    """PyMC's MCMC sampler: runs a step in the canonical loop, on a runner.

    Its settings are the algorithm's. The settings that every algorithm shares, such as
    ``draws``, ``tune`` and ``random_seed``, come with the request.

    Parameters
    ----------
    step : Step, optional
        The step, which must sample every free variable once. ``None``: ``default_step(model)``.
    init : InitStrategy, optional
        A stage, or a pipeline of them. ``None``: the step's ``default_init()``. A
        ``SupportPoint()`` root goes first when it has none; initial values are a setting of
        that root, ``SupportPoint(initvals=...)``.
    schedule : sequence of Phase, optional
        The phases and their adapters. ``None``: ``default_schedule(step, tune, draws)``. An
        explicit schedule raises when ``draws``, ``tune`` or one of the step's adaptation
        settings is also given, because those only shape the default schedule.
    runner : InlineRunner, optional
        Where the chains run. ``None``: ``for_run`` chooses one.
    """

    name = "pymc"
    accepts = frozenset(
        {
            "draws",
            "tune",
            "chains",
            "cores",
            "random_seed",
            "model_transform",
            "backend",
            "compile_kwargs",
        }
    )
    checkpoint_codec = StepCheckpointCodec()

    step: Step | None = None
    _: KW_ONLY
    init: InitStrategy | None = None
    schedule: Schedule | None = None
    runner: InlineRunner | None = None

    @property
    def capabilities(self) -> SamplerCapabilities:
        """Its runner's, because the controls depend on where the chains run."""
        if self.runner is None:
            raise ValueError("A StepSampler has capabilities once for_run has chosen its runner")
        return self.runner.capabilities

    def for_run(self, cores: int | None, chains: int) -> Self:
        """The sampler with a runner for ``chains`` chains on at most ``cores`` cores.

        Without a runner, it runs inline: there is no runner with worker processes yet. Running
        inline raises for more than one core with more than one chain.
        """
        from pymc.sampling.runners.inline import InlineRunner

        runner = self.runner if self.runner is not None else InlineRunner()
        runner.check(cores, chains)
        return self if runner is self.runner else dataclasses.replace(self, runner=runner)

    def default_step(self, model: Model) -> Step:
        """The step when none was given.

        Until the new steps replace the legacy ones, these are the legacy steps that
        ``pymc.sample`` assigns, run through ``LegacyStep``.
        """
        from pymc.step_methods.v7.legacy_interface import LegacyStep

        return LegacyStep.assign(model)

    def check_step(self, step: Step) -> None:
        """Raise for a step this sampler can't run; it runs every step."""

    def setup(self, model: Model, request: SampleRequest) -> StepRunSpec:
        """Validate everything before compiling, then compile, initialize and build the states."""
        from pymc.initial_point.root import with_root
        from pymc.sampling.prepare import prepare
        from pymc.step_methods.v7.legacy_interface import LegacyStep
        from pymc.tuning.schedule import default_schedule, resolve_blocks
        from pymc.tuning.validation import check_schedule, reject_schedule_conflicts

        step = self.step if self.step is not None else self.default_step(model)
        self.check_step(step)
        if isinstance(step, LegacyStep):
            step.check_request(request)
        _check_coverage(model, step)
        assert request.chains is not None  # set before setup
        init = with_root(
            self.init if self.init is not None else step.default_init(), chains=request.chains
        )
        if self.schedule is None:
            schedule = tuple(default_schedule(step, request.tune, request.draws))
        else:
            reject_schedule_conflicts(request, step)
            schedule = tuple(self.schedule)
        check_schedule(schedule, step, init, self.capabilities)
        check_recordable(step, schedule)
        resolved = resolve_blocks(schedule, step)

        prepared = prepare(
            model,
            request,
            Bundle=step.Bundle,
            vars=step.vars,
            requirements=step.requirements,
            init=init,
        )
        bundle: Any = prepared.bundle  # the step's Bundle
        init_result = prepared.init_result
        if isinstance(step, LegacyStep):  # it builds its legacy object from the starting points
            step = step.bind(
                resolved, bundle, init_result, prepared.seeds, compile_kwargs=request.compile_kwargs
            )
        states = {
            chain: step.State.new(
                init_result.positions[chain],
                step.default_params(bundle, init_result),
                prepared.rngs[chain],
            )
            for chain in range(len(prepared.seeds))
        }
        return StepRunSpec(
            description=describe(model, step, tuple(var.name for var in bundle.space.vars)),
            bundle=bundle,
            init_result=init_result,
            schedule=resolved,
            stats=dict(step.stats),
            seeds=prepared.seeds,
            step=step,
            states=states,
        )

    def record(self, spec: StepRunSpec) -> Encoded:
        """The base fields, plus the step and each chain's starting state, for a resume.

        A chain that has saved no checkpoint yet starts again from its starting state.
        """
        states = tuple(spec.states[chain] for chain in range(spec.chains))
        return encode_run_spec(spec, step=spec.step, states=states)

    def start(self, spec: StepRunSpec, storage: Storage, monitor: Monitor) -> RunHandle:
        """Hand each chain's loop to the runner, and return its handle."""
        from pymc.monitors.base import RunInfo
        from pymc.sampling.step.loop import run_chain

        if self.runner is None:
            raise ValueError("for_run chooses the runner before the run starts")
        starts = {chain: self._start_point(spec, chain) for chain in range(spec.chains)}
        info = RunInfo(
            sampler=self.name,
            capabilities=self.capabilities,
            description=spec.description,
            stats=spec.stats,
            schedule=spec.schedule,
            start={chain: point.progress for chain, point in starts.items()},
        )
        loops = {
            chain: functools.partial(
                run_chain, spec.step, spec.bundle, spec.schedule, spec.init_result, start=point
            )
            for chain, point in starts.items()
        }
        return self.runner.start(
            spec, loops, codec=self.checkpoint_codec, storage=storage, monitor=monitor, info=info
        )

    def _start_point(self, spec: StepRunSpec, chain: int) -> ControlPoint:
        if spec.checkpoint is not None and chain in spec.checkpoint.chains:
            return spec.checkpoint.chains[chain]
        return ControlPoint.fresh(spec.states[chain])
