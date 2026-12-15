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

"""The conformance kit: tests that a step method follows PyMC's step contract.

A step method, a subclass of :class:`pymc.step_methods.base.Step`, must follow rules that PyMC's
samplers rely on but can't check while they sample. A step that breaks one still samples, but
goes wrong without an error: its chains take different draws in worker processes than in the
calling process, a resumed run differs from one that wasn't stopped, or its draws don't follow
the posterior. The kit tests each rule directly, so whoever writes a step, in PyMC or in another
library, finds such a bug in their own tests.

There are four checks. Each raises :class:`ConformanceError` at the first rule the step breaks:

- :func:`check_contract`: the step does what it declares. ``init`` and ``transition`` return
  the declared types and stats, and the step, its states and its bundle can be sent to worker
  processes and recorded in a run's checkpoints.
- :func:`check_purity`: ``init`` and ``transition`` depend only on the state and the bundle
  they are given. Nothing hidden, such as a counter kept on the step or NumPy's global random
  generator, changes what they return.
- :func:`check_resumability`: a chain stopped at a checkpoint and resumed from it takes the
  same draws, bitwise, as a chain that was never stopped.
- :func:`check_invariance`: the step leaves the posterior invariant. Chains started from exact
  posterior draws still follow the posterior after it moves them.

How the checks work:

- **They drive the step directly, without a sampler.** They build its states, and call its
  ``init`` and ``transition`` themselves, so a failure is the step's.
- **They run on reference models whose posterior is known exactly** (see
  :mod:`pymc.testing.reference_models`): independent normals, a correlated normal whose
  covariance has condition number 10³, a Gamma variable (sampled on the log scale) and a
  Poisson variable. Each check uses every one the step can sample, judged by its
  ``requirements`` and its ``competence``: a step that needs a gradient, or continuous values,
  gets no Poisson model. The kit chooses the variables, so construct the step without ``vars``.
- **They are deterministic.** Every random number comes from :attr:`Settings.seed`, so a check
  that passes once always passes, and the statistical check isn't flaky.
- **They test one step with fixed settings.** How well the step mixes, and how well its
  adapters tune it, are out of their scope.

Examples
--------
In a pytest suite, :func:`parametrize_with_checks` makes one test per step and check:

.. code-block:: python

    from pymc.step_methods.v7 import Metropolis
    from pymc.testing.conformance import parametrize_with_checks


    @parametrize_with_checks([Metropolis(), Metropolis(proposal="laplace")])
    def test_metropolis_conforms(step, check):
        check(step)

Elsewhere, ``check_step(Metropolis())`` runs every check, and raises at the first failure.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from scipy import stats as st

from pymc.initial_point.base import InitResult
from pymc.monitors.base import Monitor
from pymc.testing.reference_models import ReferenceModel, for_step

if TYPE_CHECKING:
    from pymc.bundles.base import CompiledBundle
    from pymc.step_methods.base import Step, StepState

__all__ = [
    "ConformanceError",
    "RecordingMonitor",
    "Settings",
    "check_contract",
    "check_invariance",
    "check_purity",
    "check_resumability",
    "check_step",
    "parametrize_with_checks",
]


class ConformanceError(AssertionError):
    """A step breaks the step contract.

    Its message names the step, the reference model it failed on (when the rule is checked on
    one), and what went wrong. It is an ``AssertionError``, so pytest reports a test failure.
    """


@dataclass(frozen=True)
class Settings:
    """The seed and the sizes the checks use. The defaults suit most steps.

    Attributes
    ----------
    seed : int
        The seed of every random number the checks use: the exact draws the chains start from,
        and each chain's random generator.
    chains : int
        For :func:`check_invariance`: how many chains start from exact posterior draws. More
        chains find smaller biases, and take longer.
    steps : int
        For :func:`check_invariance`: how many transitions each chain takes. More transitions
        let a small bias build up, so they find smaller biases too.
    alpha : float
        For :func:`check_invariance`: the largest fraction of seeds for which a correct step
        fails. Each of its statistical tests is held to ``alpha`` divided by their number.
    tune, draws : int
        The iterations of the default schedule's tuning and sampling phases: the schedule
        :func:`check_contract` records, and :func:`check_resumability` runs.
    """

    seed: int = 1234
    chains: int = 2000
    steps: int = 10
    alpha: float = 1e-3
    tune: int = 6
    draws: int = 6


DEFAULT = Settings()


class RecordingMonitor(Monitor):
    """A monitor that keeps every event it receives, for testing samplers.

    ``events`` holds ``(kind, payload)`` pairs, in the order they arrived. ``kind`` is
    ``"start"``, ``"progress"``, ``"phase_end"``, ``"warning"`` or ``"finish"``, and the payload is
    what the matching ``on_*`` method received. ``kinds()`` lists only the kinds. Its
    ``progress_interval`` is 0, so PyMC's samplers send it a progress event at every iteration.

    Examples
    --------
    .. code-block:: python

        monitor = RecordingMonitor()
        run_request(model, make_request(monitor=monitor)).result()
        assert monitor.kinds()[0] == "start" and monitor.kinds()[-1] == "finish"
    """

    progress_interval = 0.0

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def on_start(self, info: Any) -> None:
        self.events.append(("start", info))

    def on_progress(self, event: Any) -> None:
        self.events.append(("progress", event))

    def on_phase_end(self, event: Any) -> None:
        self.events.append(("phase_end", event))

    def on_warning(self, warning: Any) -> None:
        self.events.append(("warning", warning))

    def on_finish(self, report: Any) -> None:
        self.events.append(("finish", report))

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]


# Helpers


def _same(a: Any, b: Any) -> bool:
    """Equal values, arrays bitwise (NaNs included), generators by their state."""
    if isinstance(a, np.random.Generator) or isinstance(b, np.random.Generator):
        return (
            isinstance(a, np.random.Generator)
            and isinstance(b, np.random.Generator)
            and _same(a.bit_generator.state, b.bit_generator.state)
        )
    if isinstance(a, np.ndarray | np.generic) or isinstance(b, np.ndarray | np.generic):
        a, b = np.asarray(a), np.asarray(b)
        return (
            a.shape == b.shape
            and a.dtype == b.dtype
            and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
        )
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            _same(getattr(a, field.name), getattr(b, field.name)) for field in dataclasses.fields(a)
        )
    if isinstance(a, Mapping):
        return isinstance(b, Mapping) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _models(step: Step) -> list[ReferenceModel]:
    if step.vars is not None:
        raise ConformanceError(
            "The kit samples its own reference models: construct the step without vars"
        )
    models = for_step(step)
    if not models:
        raise ConformanceError(f"No reference model suits {type(step).__name__}")
    return models


def _bundle(step: Step, reference: ReferenceModel) -> CompiledBundle:
    from pymc.bundles.model import ModelBundleCache

    return ModelBundleCache(reference.build()).get(step.Bundle)


def _starts(
    step: Step, bundle: CompiledBundle, positions: np.ndarray, seed: int
) -> tuple[list[StepState], InitResult]:
    """States at the given positions, not yet completed by init, one RNG stream each."""
    dtype = np.result_type(*(var.dtype for var in bundle.space.vars))
    positions = np.asarray(positions).astype(dtype)
    init_result = InitResult(positions=positions)
    params = step.default_params(bundle, init_result)
    rngs = np.random.default_rng(seed).spawn(len(positions))
    states = [step.State.new(x, params, rng) for x, rng in zip(positions, rngs)]
    return states, init_result


def _pickles(obj: Any) -> None:
    """Workers receive steps, states and bundles with cloudpickle, as pm.sample's do."""
    import cloudpickle

    cloudpickle.loads(cloudpickle.dumps(obj))


def _fail(step: Step, reference: ReferenceModel | None, message: str) -> ConformanceError:
    where = f" on {reference.name}" if reference is not None else ""
    return ConformanceError(f"{type(step).__name__}{where}: {message}")


def _check_stats(step: Step, reference: ReferenceModel, stats: Mapping[str, Any]) -> None:
    if set(stats) != set(step.stats):
        missing, extra = set(step.stats) - set(stats), set(stats) - set(step.stats)
        raise _fail(
            step,
            reference,
            f"transition's stats differ from the declared ones: missing {sorted(missing)}, "
            f"undeclared {sorted(extra)}",
        )
    for name, stat in step.stats.items():
        if stat.dtype == np.dtype(object):
            continue
        value = np.asarray(stats[name])
        if not np.can_cast(value.dtype, stat.dtype, casting="same_kind"):
            raise _fail(
                step, reference, f"stat {name!r} is {value.dtype}, but is declared {stat.dtype}"
            )
        if value.ndim != len(stat.shape) or any(
            want is not None and want != got for want, got in zip(stat.shape, value.shape)
        ):
            raise _fail(
                step,
                reference,
                f"stat {name!r} has shape {value.shape}, but is declared {stat.shape}",
            )


# The checks


def check_contract(step: Step, settings: Settings = DEFAULT) -> None:
    """Check that the step does what it declares, and can be sent to workers and recorded.

    First, on the step itself:

    - **Its default adapters bind to it.** Each adapter that ``default_adapters()`` returns
      tunes a param, and reads signals, that the step declares, with matching types.
      Otherwise the default schedule can't run.
    - **It can be recorded.** The step, its ``State`` type and its default schedule can be
      written in a run's record, and the step comes back equal from it: the same class, with
      the same constructor arguments. A step's record is its constructor arguments, so it must
      keep each one as an attribute of the same name, as scikit-learn's estimators do.
    - **It pickles with cloudpickle**, which is how worker processes receive it.

    Then, on each reference model the step can sample, from one exact posterior draw:

    - ``init`` returns an instance of the step's ``State``.
    - Each of three ``transition`` calls returns a ``State``, the step's ``Signals``, and stats
      with exactly the declared names. Each stat has its declared shape (a ``None`` in the
      shape matches any length), and a dtype that casts to the declared one within its kind:
      a float32 value for a float64 stat passes, a float for an integer stat doesn't. Stats
      declared with an ``object`` dtype are checked by name only.
    - The state and the bundle pickle with cloudpickle.
    - The state comes back equal from its record: every field, arrays bitwise, and the random
      generator in the same state. A checkpoint is a record of the state.
    - If the step is ``extendable``, ``finalize`` returns the state unchanged, so that a
      finished run can go on from it.

    Parameters
    ----------
    step : Step
        The step to check, constructed without ``vars``.
    settings : Settings, optional
        Its ``seed`` picks the starting draw, and its ``tune`` and ``draws`` the default
        schedule that must be recordable.

    Raises
    ------
    ConformanceError
        At the first rule the step breaks.
    """
    from pymc.sampling.codec import (
        NotRecordableError,
        check_recordable,
        constructor_arguments,
        decode_value,
        encode_value,
    )
    from pymc.tuning.adaptation import OnBlock
    from pymc.tuning.schedule import default_schedule
    from pymc.tuning.validation import ScheduleError, check_binding

    for entry in step.default_adapters():
        adapter = entry.adapter if isinstance(entry, OnBlock) else entry
        try:
            check_binding(adapter, type(step))
        except ScheduleError as err:
            raise _fail(step, None, f"a default adapter doesn't bind: {err}") from err
    try:
        check_recordable(step, default_schedule(step, settings.tune, settings.draws))
        recorded = decode_value(encode_value(step))
    except NotRecordableError as err:
        raise _fail(step, None, f"it can't be recorded: {err}") from err
    if type(recorded) is not type(step) or not _same(
        constructor_arguments(recorded), constructor_arguments(step)
    ):
        raise _fail(step, None, "it doesn't come back equal from its record")
    _pickles(step)

    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        (state,), _ = _starts(step, bundle, reference.draw(rng, 1), settings.seed)
        state = step.init(state, bundle)
        if not isinstance(state, step.State):
            raise _fail(step, reference, f"init returned a {type(state).__name__}")
        for _ in range(3):
            state, stats, signals = step.transition(state, bundle)
            if not isinstance(state, step.State):
                raise _fail(step, reference, f"transition returned a {type(state).__name__}")
            if not isinstance(signals, step.Signals):
                raise _fail(step, reference, f"transition's signals are a {type(signals).__name__}")
            _check_stats(step, reference, stats)
        _pickles(state)
        _pickles(bundle)
        try:
            recorded_state = decode_value(encode_value(state))
        except NotRecordableError as err:
            raise _fail(step, reference, f"its state can't be recorded: {err}") from err
        if not _same(recorded_state, state):
            raise _fail(step, reference, "its state doesn't come back equal from its record")
        if step.extendable and not _same(step.finalize(state.snapshot(), bundle), state):
            raise _fail(step, reference, "it is extendable, but finalize changes the state")


def check_purity(step: Step, settings: Settings = DEFAULT) -> None:
    """Check that ``init`` and ``transition`` depend only on the state and bundle they're given.

    PyMC runs a chain's iterations wherever it chooses: in the calling process or in a worker,
    one chain at a time or interleaved with others, from the start or from a checkpoint. They
    take the same draws only if nothing outside the state carries over from one call to the
    next. What usually breaks this is a counter or a cache kept on the step, or random numbers
    drawn from anything but ``state.rng``, such as NumPy's global generator.

    On each reference model the step can sample, from one exact posterior draw:

    - **``init`` is idempotent:** calling it again, on a snapshot of its result, gives an equal
      state.
    - **Equal states take equal transitions:** after two transitions, the state is copied with
      ``snapshot()``, and the state and its copy take three more transitions each. Their states,
      stats and signals must be equal after each one, bitwise.
    - **A transition changes no other state:** a third copy, taken at the same time and never
      passed to ``transition``, must be unchanged at the end. It changes if ``snapshot()``
      shares an array or a random generator with the state, and ``transition`` changes it in
      place. A transition may change the state it is given: it consumes it.

    Parameters
    ----------
    step : Step
        The step to check, constructed without ``vars``.
    settings : Settings, optional
        Its ``seed`` picks the starting draw and the random generator.

    Raises
    ------
    ConformanceError
        At the first rule the step breaks.
    """
    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        (state,), _ = _starts(step, bundle, reference.draw(rng, 1), settings.seed)
        state = step.init(state, bundle)
        if not _same(step.init(state.snapshot(), bundle), state):
            raise _fail(step, reference, "init isn't idempotent")
        for _ in range(2):
            state, _, _ = step.transition(state, bundle)
        twin, bystander = state.snapshot(), state.snapshot()
        witness = bystander.snapshot()
        for _ in range(3):
            result = step.transition(state, bundle)
            twin_result = step.transition(twin, bundle)
            if not _same(result, twin_result):
                raise _fail(
                    step,
                    reference,
                    "a state and its snapshot gave different transitions: transition depends "
                    "on something besides (state, bundle), such as a counter kept on the step "
                    "or the global RNG",
                )
            state, twin = result[0], twin_result[0]
        if not _same(bystander, witness):
            raise _fail(step, reference, "transition changed a snapshot it wasn't given")


class _Recorder:
    """Keeps copies of what the loop records; ignores checkpoints."""

    def __init__(self) -> None:
        self.records: list[tuple[str, np.ndarray, dict[str, Any]]] = []

    def record(self, phase: Any, point: Any, stats: Mapping[str, Any]) -> None:
        self.records.append((phase.name, point.state.position.copy(), copy.deepcopy(dict(stats))))

    def checkpoint(self, payload: Any) -> None:
        pass


def check_resumability(step: Step, settings: Settings = DEFAULT) -> None:
    """Check that a chain resumed from a checkpoint takes the same draws as one never stopped.

    A run keeps each chain's latest checkpoint, so that it can stop and go on later, in another
    process. This check runs the step in PyMC's chain loop,
    :func:`pymc.sampling.step.loop.run_chain`, with its default schedule and adapters:
    ``settings.tune`` tuning iterations, then ``settings.draws`` sampling iterations.

    On each reference model the step can sample, from one exact posterior draw, it runs one
    chain without stopping. It then runs the chain twice more, stopping it halfway through
    tuning the first time, and halfway through sampling the second. Each time, the loop's last
    control point (its position in the schedule, the state and the adapters' states) is
    recorded with the codec PyMC's step samplers use, decoded, and the chain goes on from it.
    The draws and stats before the stop, followed by those after it, must equal the uninterrupted
    chain's, bitwise.

    It fails if the state leaves out something ``transition`` uses, or if recording the state
    loses something, such as a dtype or the random generator's state. It also fails if one of
    the step's default adapters keeps something outside its state.

    Parameters
    ----------
    step : Step
        The step to check, constructed without ``vars``.
    settings : Settings, optional
        Its ``tune`` and ``draws`` set the length of each phase, and its ``seed`` picks the
        starting draw and the random generator.

    Raises
    ------
    ConformanceError
        If a resumed chain differs from the uninterrupted one.
    """
    from pymc.sampling.step.loop import ControlPoint, run_chain
    from pymc.sampling.step.sampler import StepCheckpointCodec
    from pymc.tuning.schedule import default_schedule, resolve_blocks

    codec = StepCheckpointCodec()
    schedule = resolve_blocks(default_schedule(step, settings.tune, settings.draws), step)
    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        (start,), init_result = _starts(step, bundle, reference.draw(rng, 1), settings.seed)
        full = _Recorder()
        for _ in run_chain(
            step, bundle, schedule, init_result, full, ControlPoint.fresh(start.snapshot())
        ):
            pass
        for stop in (settings.tune // 2, settings.tune + settings.draws // 2):
            before = _Recorder()
            loop = run_chain(
                step, bundle, schedule, init_result, before, ControlPoint.fresh(start.snapshot())
            )
            for _ in range(stop):
                point = next(loop)
            encoded = codec.encode(point)
            loop.close()
            after = _Recorder()
            for _ in run_chain(
                step,
                bundle,
                schedule,
                init_result,
                after,
                codec.decode(encoded, codec.format),
            ):
                pass
            if not _same(before.records + after.records, full.records):
                raise _fail(
                    step,
                    reference,
                    f"a run resumed after iteration {stop} differs from an uninterrupted run",
                )


def _pvalue(y: np.ndarray) -> float:
    """Two-sided p-value of mean(y) = 0, from the normal approximation."""
    se = np.std(y, ddof=1) / np.sqrt(len(y))
    if se == 0:
        return 1.0 if np.all(y == 0) else 0.0
    return float(2 * st.norm.sf(abs(np.mean(y)) / se))


def check_invariance(step: Step, settings: Settings = DEFAULT) -> None:
    """Check that the step leaves the posterior invariant: chains at the posterior stay there.

    This is what makes a step's draws follow the posterior. When a correct step moves a chain
    whose position is an exact posterior draw, the new position is still an exact posterior
    draw, after any number of transitions. A wrong acceptance probability, a proposal density
    computed wrongly, or a transformation's Jacobian left out moves chains away from it.

    On each reference model the step can sample:

    1. ``settings.chains`` chains start from independent exact posterior draws, with the step's
       default params. No adapter runs, so the params stay fixed.
    2. Each chain takes ``settings.steps`` transitions.
    3. The chains' end points are compared with the posterior, coordinate by coordinate, in the
       space the step samples (a Gamma variable on the log scale, for example). For each
       coordinate, a two-sample Kolmogorov-Smirnov test compares them with as many fresh exact
       draws. Normal-approximation tests compare their mean and each covariance with the exact
       values.
    4. The check fails if any p-value is below ``settings.alpha`` divided by the number of
       tests (a Bonferroni correction), so a correct step fails for at most a fraction
       ``alpha`` of seeds.

    It is the slowest check: with the default settings, 20,000 transitions on each reference
    model. A bias too small to show in ``settings.chains`` draws passes it; more chains or more
    steps find smaller biases.

    Parameters
    ----------
    step : Step
        The step to check, constructed without ``vars``.
    settings : Settings, optional
        Its ``chains``, ``steps`` and ``alpha`` size the test, and its ``seed`` picks the draws
        and the random generators.

    Raises
    ------
    ConformanceError
        Naming every test whose p-value is too small.
    """
    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        starts, _ = _starts(step, bundle, reference.draw(rng, settings.chains), settings.seed + 1)
        ends = np.empty((settings.chains, bundle.space.ndim))
        for i, state in enumerate(starts):
            state = step.init(state, bundle)
            for _ in range(settings.steps):
                state, _, _ = step.transition(state, bundle)
            ends[i] = state.position
        exact = reference.draw(rng, settings.chains)
        deviations = ends - reference.mean
        pvalues = {}
        for j in range(ends.shape[1]):
            pvalues[f"distribution of x[{j}]"] = float(st.ks_2samp(ends[:, j], exact[:, j]).pvalue)
            pvalues[f"mean of x[{j}]"] = _pvalue(deviations[:, j])
            for k in range(j + 1):
                y = deviations[:, j] * deviations[:, k] - reference.cov[j, k]
                pvalues[f"covariance of x[{j}], x[{k}]"] = _pvalue(y)
        threshold = settings.alpha / len(pvalues)
        failed = {name: p for name, p in pvalues.items() if p < threshold}
        if failed:
            raise _fail(
                step,
                reference,
                f"after {settings.steps} steps from exact draws, the chains no longer follow the "
                f"posterior (p-values below {threshold:.1e}): {failed}",
            )


# Every check, in the order check_step runs them
CHECKS: tuple[Callable[..., None], ...] = (
    check_contract,
    check_purity,
    check_resumability,
    check_invariance,
)


def check_step(step: Step, settings: Settings = DEFAULT) -> None:
    """Run every check on the step: contract, purity, resumability, then invariance.

    It stops at the first failure. In a test suite, :func:`parametrize_with_checks` gives each
    check its own test instead, so that one failure doesn't hide the others.

    Parameters
    ----------
    step : Step
        The step to check, constructed without ``vars``.
    settings : Settings, optional
        Passed to every check.

    Raises
    ------
    ConformanceError
        At the first rule the step breaks.
    """
    for check in CHECKS:
        check(step, settings)


def parametrize_with_checks(steps: Sequence[Step], settings: Settings = DEFAULT) -> Any:
    """Parametrize a pytest test over each step and each check, making one test of each pair.

    The test takes the arguments ``step`` and ``check``, and calls ``check(step)``. Each test's
    id is the step's class and the check's name, such as ``Metropolis-check_purity``, so a
    failing test says what failed, and ``pytest -k check_purity`` runs one check.

    Parameters
    ----------
    steps : sequence of Step
        The steps to check, each constructed without ``vars``. Pass one for each configuration
        worth checking, such as each proposal distribution.
    settings : Settings, optional
        Passed to every check.

    Returns
    -------
    pytest.MarkDecorator
        The decorator for the test.

    Examples
    --------
    .. code-block:: python

        from pymc.step_methods.v7 import Metropolis
        from pymc.testing.conformance import parametrize_with_checks


        @parametrize_with_checks([Metropolis(), Metropolis(proposal="laplace")])
        def test_metropolis_conforms(step, check):
            check(step)
    """
    import pytest

    return pytest.mark.parametrize(
        "step, check",
        [
            pytest.param(
                step,
                functools.partial(check, settings=settings),
                id=f"{type(step).__name__}-{check.__name__}",
            )
            for step in steps
            for check in CHECKS
        ],
    )
