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
import asyncio

from unittest import mock

import numpy as np
import pytest

import pymc as pm

from pymc.initial_point.root import SupportPoint
from pymc.sampling.base import Sampler
from pymc.sampling.codec import decode_value
from pymc.sampling.run import (
    UnacceptedArgumentError,
    default_monitors,
    make_request,
    run_request,
)
from pymc.sampling.runners.inline import InlineRunner
from pymc.sampling.spec import SamplerCapabilities
from pymc.sampling.step.sampler import CoverageError, StepSampler, decode_record
from pymc.storage.memory import MemoryStorage
from pymc.tuning.schedule import Iterations, Phase
from pymc.tuning.validation import ScheduleError
from pymc.util import get_random_generator
from tests.sampling.step.toy import LogpToyStep, RecordingMonitor


@pytest.fixture
def model():
    with pm.Model(coords={"d": ["a", "b"]}) as model:
        pm.Normal("x", dims="d")
    return model


def start(model, step=None, **arguments):
    arguments = {
        "sampler": StepSampler(step if step is not None else LogpToyStep()),
        "draws": 5,
        "tune": 3,
        "chains": 2,
        "random_seed": 1,
        **arguments,
    }
    return run_request(model, make_request(**arguments))


def test_runs_and_reports_in_order(model):
    monitor, storage = RecordingMonitor(), MemoryStorage()
    handle = start(model, monitor=monitor, storage=storage)
    assert handle.status == "pending" and monitor.events == []
    # Until a chain's first checkpoint, the run record's starting state is where it resumes
    assert storage.resume().chains == {}
    done = []
    handle.add_done_callback(done.append)
    tree = handle.result()
    assert handle.status == "finished" and done == [handle]
    assert tree["posterior"]["x"].dims == ("chain", "draw", "d")
    assert tree["posterior"].sizes == {"chain": 2, "draw": 5, "d": 2}
    assert tree["warmup_posterior"].sizes["draw"] == 3
    kinds = monitor.kinds()
    assert kinds[0] == "start" and kinds[-1] == "finish"
    info = monitor.events[0][1]
    assert info.sampler == "pymc" and info.description == "LogpToyStep: [x]"
    report = monitor.events[-1][1]
    assert report.status == "finished" and report.draws == {
        0: {"tune": 3, "sample": 5},
        1: {"tune": 3, "sample": 5},
    }
    assert set(handle.progress()) == {0, 1}
    stored = storage.resume()
    assert {c: r.boundary for c, r in stored.chains.items()} == {0: "end", 1: "end"}
    states = [decode_value(r.payload).state for r in stored.chains.values()]
    assert [state.bundle_fingerprint for state in states] == [stored.run.fingerprint] * 2
    later = []
    handle.add_done_callback(later.append)
    assert later == [handle]


def test_a_run_draws_a_progress_bar_unless_progressbar_is_false(model, capsys):
    start(model).result()
    assert "Draw" in capsys.readouterr().out
    start(model, progressbar=False).result()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "progressbar, displays", [(True, ["split+stats"]), ("combined", ["combined"]), (False, [])]
)
def test_progressbar_chooses_the_default_monitors(progressbar, displays):
    assert [monitor.display for monitor in default_monitors(progressbar)] == displays


def test_progressbar_with_a_monitor_raises(model):
    with pytest.raises(ValueError, match="progressbar only shapes the default monitors"):
        start(model, monitor=RecordingMonitor(), progressbar=False)


def test_chains_do_not_depend_on_each_other(model):
    both = start(model).result()
    alone = start(model, chains=1).result()
    np.testing.assert_array_equal(
        both["posterior"]["x"].values[0], alone["posterior"]["x"].values[0]
    )


def test_wait_async(model):
    tree = asyncio.run(start(model).wait_async())
    assert tree["posterior"].sizes["draw"] == 5


def test_for_run_chooses_the_runner():
    sampler = StepSampler(LogpToyStep())
    with pytest.raises(ValueError, match="once for_run has chosen its runner"):
        sampler.capabilities
    inline = sampler.for_run(cores=None, chains=4)
    assert isinstance(inline.runner, InlineRunner) and inline.step is sampler.step
    assert inline.capabilities is InlineRunner.capabilities
    assert inline.for_run(cores=4, chains=1) is inline  # a single chain honours any cores
    with pytest.raises(ValueError, match="cores=4 for 2 chains"):
        inline.for_run(cores=4, chains=2)


class NoTune(StepSampler):
    accepts = StepSampler.accepts - {"tune"}


class Stoppable(StepSampler):
    checkpoint_codec = None
    capabilities = SamplerCapabilities(
        controls=frozenset({"stop"}), progress="per_draw", streaming_output=True, live_stats=True
    )


def test_rejected_before_anything_is_compiled(model):
    with mock.patch("pymc.sampling.prepare.prepare", side_effect=AssertionError("compiled")):
        with pytest.raises(UnacceptedArgumentError, match="doesn't take tune"):
            start(model, sampler=NoTune(LogpToyStep()))
        with pytest.raises(TypeError, match=r"no checkpoint_codec, so it can't offer \['stop'\]"):
            start(model, sampler=Stoppable(LogpToyStep()))
        adapters = LogpToyStep().default_adapters() * 2
        schedule = [Phase("t", adapters, Iterations(2))]
        with pytest.raises(ScheduleError, match="two adapters"):
            sampler = StepSampler(LogpToyStep(), schedule=schedule)
            run_request(model, make_request(sampler=sampler, chains=1))
        with pytest.raises(ScheduleError, match="draws, tune"):
            start(model, sampler=StepSampler(LogpToyStep(), schedule=schedule))
        with pytest.raises(ValueError, match="initval dicts"):
            initvals = [None, None, None]
            start(model, sampler=StepSampler(LogpToyStep(), init=SupportPoint(initvals=initvals)))
        with model:
            pm.Normal("y")
        with pytest.raises(CoverageError, match=r"\['y'\] aren't sampled"):
            start(model, step=LogpToyStep(vars=[model["x"]]))
        with pytest.raises(ValueError, match="cores=2"):
            start(model, cores=2)


ERRORS = {"RuntimeError": RuntimeError, "KeyboardInterrupt": KeyboardInterrupt}


class FailingStep(LogpToyStep):
    def __init__(self, vars=None, *, fail_at=4, error="RuntimeError"):
        super().__init__(vars)
        self.fail_at = fail_at
        self.error = error

    def transition(self, state, bundle):
        if state.iteration == self.fail_at:
            raise ERRORS[self.error]("boom")
        return super().transition(state, bundle)


@pytest.mark.parametrize(
    "error, status", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")]
)
def test_failure_and_cancel_leave_partial_output(model, error, status):
    monitor, storage = RecordingMonitor(), MemoryStorage(draws_per_batch=100)
    step = FailingStep(fail_at=5, error=error.__name__)
    handle = start(model, step=step, monitor=monitor, storage=storage)
    with pytest.raises(error, match="boom"):
        handle.result()
    assert handle.status == status
    assert monitor.events[-1][1].status == status
    tree = storage.result()
    # Chain 0 failed in its sixth iteration; chain 1 had run five, all flushed and trimmed
    assert tree["warmup_posterior"].sizes["draw"] == 3
    assert tree["posterior"].sizes["draw"] == 2
    with pytest.raises(error):
        handle.result()


def test_run_record_round_trip(model):
    storage = MemoryStorage()
    start(model, storage=storage)
    record = storage.resume().run
    assert record.sampler_name == "pymc" and record.checkpoint_format == "pymc/1"
    spec = decode_record(record.spec, model)
    assert type(spec.step) is LogpToyStep
    assert spec.seeds == tuple(int(r.integers(2**30)) for r in get_random_generator(1).spawn(2))
    np.testing.assert_array_equal(spec.init_result.positions, np.zeros((2, 2)))
    assert spec.description == "LogpToyStep: [x]"
    assert [p.phase.name for p in spec.schedule] == ["tune", "sample"]
    assert set(spec.stats) == set(LogpToyStep.stats)
    assert spec.bundle.fingerprint == record.fingerprint
    # Each chain's starting state, with its own random stream
    assert set(spec.states) == {0, 1}
    np.testing.assert_array_equal(spec.states[1].position, np.zeros(2))
    assert spec.states[0].rng.random() != spec.states[1].rng.random()
    with pm.Model(coords={"d": ["a", "b", "c"]}) as other:
        pm.Normal("x", dims="d")
    with pytest.raises(ValueError, match="fingerprint differs"):
        decode_record(record.spec, other)


def test_record_holds_the_base_fields_by_default(model):
    sampler = StepSampler(LogpToyStep()).for_run(cores=None, chains=2)
    spec = sampler.setup(model, make_request(draws=5, tune=3, chains=2, random_seed=1))
    base = decode_value(Sampler.record(sampler, spec), model=model)
    assert set(base) == {"description", "fingerprint", "init_result", "schedule", "stats", "seeds"}
    assert set(decode_value(sampler.record(spec), model=model)) == {*base, "step", "states"}
