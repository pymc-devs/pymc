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
import itertools

from typing import Any

import numpy as np
import pytest

from pymc.sampling.codec import decode_value, encode_value
from pymc.sampling.step.loop import ControlPoint, run_chain, with_params
from pymc.step_methods.params import SignalRef
from pymc.tuning.adaptation import Adapter
from pymc.tuning.adapters import AcceptanceScale
from pymc.tuning.schedule import Iterations, Phase, PhaseProgress, resolve_blocks
from tests.sampling.step.toy import (
    INIT_RESULT,
    ListRecorder,
    NormalBundle,
    ToyParams,
    ToySignals,
    ToyStep,
    fresh_state,
)

BUNDLE = NormalBundle.of(2)
SCALE = AcceptanceScale(ToyParams.scale, accept=ToySignals.accept_prob)


def schedule(tune=5, draws=3, adapters=(SCALE,)):
    return resolve_blocks(
        (
            Phase("tune", adapters, Iterations(tune)),
            Phase("sample", (), Iterations(draws), warmup=False),
        ),
        ToyStep(),
    )


def run(step=None, sched=None, start=None, recorder=None, bundle=BUNDLE):
    recorder = ListRecorder() if recorder is None else recorder
    loop = run_chain(
        step or ToyStep(),
        bundle,
        sched or schedule(),
        INIT_RESULT,
        recorder,
        start or ControlPoint.fresh(fresh_state()),
    )
    return loop, recorder


def test_phases_run_in_order_and_hand_over_their_values():
    loop, recorder = run()
    points = list(loop)
    assert [name for name, _, _ in recorder.records] == ["tune"] * 5 + ["sample"] * 3
    assert [p.progress.iteration for p in points] == [1, 2, 3, 4, 5, 1, 2, 3]
    assert [p.progress.phase_idx for p in points] == [0] * 5 + [1] * 3
    assert all(p.adapter_states == () for p in points[5:])  # a phase without adapters
    assert all(p.progress.elapsed > 0 for p in points)
    checkpoints = [decode_value(c) for c in recorder.checkpoints]
    assert [(c.boundary, c.progress.phase_idx, c.progress.iteration) for c in checkpoints] == [
        ("phase_end", 0, 5),
        ("phase_end", 1, 3),
        ("end", 1, 3),
    ]
    # The tune phase hands over its adapter's final value, which the sample phase keeps
    tuned = checkpoints[0].state.params.scale
    assert not np.array_equal(tuned, np.ones(2))
    np.testing.assert_array_equal(tuned, SCALE.final(points[4].adapter_states[0]))
    for point in recorder.points()[5:]:
        np.testing.assert_array_equal(point.state.params.scale, tuned)
    # Within the phase, each iteration uses the value proposed after the previous one
    recorded = recorder.points()
    for before, after in itertools.pairwise(recorded[:5]):
        np.testing.assert_array_equal(
            before.state.params.scale, SCALE.propose(before.adapter_states[0])
        )
        assert after.state.iteration == before.state.iteration + 1


class Probe(Adapter[np.ndarray, float, tuple]):
    """Records whether it received the init result, and keeps the value."""

    accept: SignalRef[Any, float]

    def read(self, signals):
        return signals.accept_prob

    def init(self, current, init_result):
        return (init_result is not None, current)

    def update(self, a, inputs, comm):
        return a

    def propose(self, a):
        return a[1]

    def final(self, a):
        return a[1]


def test_init_result_reaches_only_the_first_phase_that_tunes():
    probe = Probe(ToyParams.scale, accept=ToySignals.accept_prob)
    sched = resolve_blocks(
        (
            Phase("a", (), Iterations(1)),
            Phase("b", (probe,), Iterations(1)),
            Phase("c", (probe,), Iterations(1)),
        ),
        ToyStep(),
    )
    loop, _ = run(sched=sched)
    points = list(loop)
    assert points[0].adapter_states == ()
    assert points[1].adapter_states[0][0] is True
    assert points[2].adapter_states[0][0] is False


def test_end_phase_and_finished_steps():
    loop, recorder = run(sched=schedule(tune=10, draws=10))
    next(loop)
    next(loop)
    point = loop.send("end_phase")  # ends the tune phase after 2 iterations
    assert (point.progress.phase_idx, point.progress.iteration) == (1, 1)
    assert decode_value(recorder.checkpoints[0]).progress == PhaseProgress(
        0, 2, pytest.approx(0, abs=1)
    )
    loop, recorder = run(step=ToyStep(stop_after=4), sched=schedule(tune=3, draws=10))
    assert len(list(loop)) == 4  # 3 tuning iterations, then 1 draw
    assert decode_value(recorder.checkpoints[-1]).boundary == "end"


def comparable(point):
    """A point without its timing, encoded, for bitwise comparison."""
    point = decode_value(point) if not isinstance(point, ControlPoint) else point
    encoded = encode_value(
        (point.state, point.adapter_states, point.progress.phase_idx, point.progress.iteration)
    )
    return encoded.attrs, {k: v.tobytes() for k, v in encoded.arrays.items()}


@pytest.mark.parametrize(
    "stop_at, from_checkpoint",
    [
        (2, False),  # mid-phase
        (5, False),  # at the phase's last iteration, before its end
        (6, True),  # from the phase-end checkpoint
        (6, False),  # mid-phase, in the next phase
    ],
)
def test_resume_matches_an_uninterrupted_run(stop_at, from_checkpoint):
    loop, full = run()
    list(loop)
    # Interrupted after stop_at iterations; the chain goes on from an encoded point
    loop, first = run()
    for _ in range(stop_at):
        next(loop)
    loop.close()
    if from_checkpoint:
        resumed_from = decode_value(first.checkpoints[0])
        assert resumed_from.boundary == "phase_end"
        done = 5
    else:
        resumed_from = decode_value(first.records[-1][1])
        done = stop_at
    loop, rest = run(start=resumed_from)
    list(loop)
    expected = [comparable(encoded) for _, encoded, _ in full.records[done:]]
    assert [comparable(encoded) for _, encoded, _ in rest.records] == expected
    assert [stats for _, _, stats in rest.records] == [stats for _, _, stats in full.records[done:]]
    assert comparable(rest.checkpoints[-1]) == comparable(full.checkpoints[-1])
    # Within the phase it was resumed in, elapsed time adds to what the point had stored
    following = decode_value(rest.records[0][1]).progress
    if following.phase_idx == resumed_from.progress.phase_idx:
        assert following.elapsed > resumed_from.progress.elapsed


def test_resuming_an_ended_chain_runs_nothing():
    loop, recorder = run()
    list(loop)
    loop, rest = run(start=decode_value(recorder.checkpoints[-1]))
    assert list(loop) == [] and rest.records == [] and rest.checkpoints == []


def test_states_carry_the_bundle_fingerprint():
    loop, recorder = run()
    list(loop)
    saved = recorder.points() + [decode_value(c) for c in recorder.checkpoints]
    assert len(saved) == 8 + 3
    assert {point.state.bundle_fingerprint for point in saved} == {BUNDLE.fingerprint}


def test_resuming_with_another_bundle_raises():
    loop, recorder = run()
    list(loop)
    other = NormalBundle(space=BUNDLE.space, fingerprint="other")
    for encoded in (recorder.records[1][1], recorder.checkpoints[0]):  # mid-phase, phase end
        loop, rest = run(start=decode_value(encoded), bundle=other)
        with pytest.raises(ValueError, match="fingerprint differs"):
            next(loop)
        assert rest.records == [] and rest.checkpoints == []


def test_with_params():
    state = fresh_state()
    assert with_params(state, {}) is state
    new = with_params(state, {(None, "scale"): np.array([2.0, 3.0])})
    np.testing.assert_array_equal(new.params.scale, [2.0, 3.0])
    np.testing.assert_array_equal(state.params.scale, [1.0, 1.0])
    with pytest.raises(NotImplementedError):
        with_params(state, {(0, "scale"): 1.0})


def test_progress_advance_is_pure():
    progress = PhaseProgress(1, 2, 0.5)
    assert progress.advance(0.25) == PhaseProgress(1, 3, 0.75)
    assert progress == PhaseProgress(1, 2, 0.5)
