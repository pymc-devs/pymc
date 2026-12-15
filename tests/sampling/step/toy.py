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
"""A toy step, bundle and recorder for testing the loop and the samplers without a model."""

from dataclasses import dataclass

import numpy as np

from pymc.bundles.base import (
    CompiledBundle,
    DrawBatch,
    ModelSpace,
    OutputLayout,
    VarLayout,
    VarSpace,
)
from pymc.initial_point.base import InitResult
from pymc.monitors.base import Monitor
from pymc.sampling.codec import decode_value, encode_value
from pymc.sampling.spec import RunSpec
from pymc.stats.convergence import SamplerWarning, WarningType
from pymc.step_methods.base import Requirements, Stat, Step, StepState
from pymc.step_methods.params import Param, ParamField, Signal, SignalField
from pymc.tuning.adapters import AcceptanceScale


class ToyParams(Param):
    scale: ParamField[np.ndarray]


class ToySignals(Signal):
    accept_prob: SignalField[float]


@dataclass(frozen=True)
class ToyState(StepState[ToyParams]):
    logp: float | None = None


def space(ndim: int) -> ModelSpace:
    var = VarSpace(
        name="x",
        shape=(ndim,),
        dtype=np.dtype("float64"),
        start=0,
        transform=None,
        constrained=False,
        discrete=False,
    )
    return ModelSpace(vars=(var,), jacobian=True)


@dataclass(frozen=True)
class NormalBundle(CompiledBundle):
    """A standard normal in ``ndim`` dimensions; its draws are recorded as ``x``."""

    space: ModelSpace
    fingerprint: str = "normal"

    @classmethod
    def of(cls, ndim: int = 2) -> "NormalBundle":
        return cls(space=space(ndim))

    def logp(self, x, cond=None):
        return -0.5 * float(x @ x)

    @classmethod
    def build(cls, model, vars=None, *, transform=None, compile_kwargs=None):
        raise NotImplementedError

    def postprocess(self, raw):
        return DrawBatch(
            chain=raw.chain,
            draw_start=raw.draw_start,
            phase=raw.phase,
            warmup=raw.warmup,
            structure=raw.structure,
            values={"x": raw.values["position"]},
            stats=raw.stats,
        )

    def output_layout(self):
        ndim = self.space.ndim
        return OutputLayout(
            vars={"x": VarLayout(shape=(ndim,), dtype=np.dtype("float64"), dims=("x_dim_0",))},
            coords={},
        )


class ToyStep(Step[ToyState, NormalBundle, ToyParams, ToySignals]):
    """Random-walk Metropolis that can be asked to finish after ``stop_after`` iterations."""

    State, Bundle, Params, Signals = ToyState, NormalBundle, ToyParams, ToySignals
    stats = {
        "accept_prob": Stat(np.float64, monitor="mean"),
        "accepted": Stat(np.bool_, monitor="sum"),
        "warning": Stat(object, warning=True),
    }
    requirements = Requirements()
    default_tune = 20

    def __init__(self, vars=None, *, stop_after=None, warn_at=None):
        super().__init__(vars)
        self.stop_after = stop_after
        self.warn_at = warn_at

    def default_params(self, bundle, init_result):
        return ToyParams(scale=np.ones(bundle.space.ndim))

    def default_init(self):
        from pymc.initial_point.root import SupportPoint

        return SupportPoint()

    def default_adapters(self):
        return (AcceptanceScale(ToyParams.scale, accept=ToySignals.accept_prob),)

    def init(self, state, bundle):
        return state.replace(logp=bundle.logp(state.position))

    def transition(self, state, bundle):
        proposal = state.position + state.params.scale * state.rng.standard_normal(
            state.position.shape
        )
        logp = bundle.logp(proposal)
        log_alpha = min(0.0, logp - state.logp)
        accepted = bool(np.log(state.rng.uniform()) < log_alpha)
        new = state.replace(position=proposal, logp=logp) if accepted else state
        new = new.replace(iteration=state.iteration + 1)
        warning = None
        if self.warn_at == state.iteration:
            warning = SamplerWarning(WarningType.BAD_PARAMS, "toy warning", "warn")
        accept_prob = float(np.exp(log_alpha))
        stats = {"accept_prob": accept_prob, "accepted": accepted, "warning": warning}
        return new, stats, ToySignals(accept_prob=accept_prob)

    def is_finished(self, state):
        return self.stop_after is not None and state.iteration >= self.stop_after


def fresh_state(seed=0, ndim=2):
    position = np.random.default_rng(seed + 100).normal(size=ndim)
    return ToyState.new(position, ToyParams(scale=np.ones(ndim)), np.random.default_rng(seed))


INIT_RESULT = InitResult(positions=np.zeros((1, 2)))


class ListRecorder:
    """Keeps what the loop sends it, encoded as it arrives, as a ChainRecorder would."""

    def __init__(self):
        self.records = []  # (phase name, encoded point, stats)
        self.checkpoints = []  # encoded points

    def record(self, phase, point, stats):
        self.records.append((phase.name, encode_value(point), dict(stats)))

    def checkpoint(self, payload):
        self.checkpoints.append(encode_value(payload))

    def points(self):
        return [decode_value(encoded) for _, encoded, _ in self.records]


class ValueCodec:
    """A checkpoint codec that records points with the generic value codec."""

    format = "test/1"

    def encode(self, checkpoint):
        return encode_value(checkpoint)

    def decode(self, encoded, format):
        return decode_value(encoded)


def make_spec(schedule, chains=2, ndim=2):
    return RunSpec(
        description="ToyStep: [x]",
        bundle=NormalBundle.of(ndim),
        init_result=InitResult(positions=np.zeros((chains, ndim))),
        schedule=tuple(schedule),
        stats=ToyStep.stats,
        seeds=tuple(range(chains)),
    )


class RecordingMonitor(Monitor):
    """Keeps every event it receives, in order."""

    progress_interval = 0.0

    def __init__(self):
        self.events = []

    def on_start(self, info):
        self.events.append(("start", info))

    def on_progress(self, event):
        self.events.append(("progress", event))

    def on_phase_end(self, event):
        self.events.append(("phase_end", event))

    def on_warning(self, warning):
        self.events.append(("warning", warning))

    def on_finish(self, report):
        self.events.append(("finish", report))

    def kinds(self):
        return [kind for kind, _ in self.events]


class LogpToyStep(ToyStep):
    """The toy step on a model's log density."""

    from pymc.bundles.model import LogpBundle as Bundle
