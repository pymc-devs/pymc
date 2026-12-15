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
import numpy as np
import pytest

from pymc.sampling.recorder import ChainRecorder, RecorderError
from pymc.sampling.step.loop import ControlPoint, run_chain
from pymc.storage.base import ChainWriter
from pymc.tuning.adapters import AcceptanceScale
from pymc.tuning.schedule import Iterations, Phase, PhaseProgress, resolve_blocks
from tests.sampling.step.toy import (
    INIT_RESULT,
    NormalBundle,
    RecordingMonitor,
    ToyParams,
    ToySignals,
    ToyStep,
    ValueCodec,
    fresh_state,
    make_spec,
)

SCALE = AcceptanceScale(ToyParams.scale, accept=ToySignals.accept_prob)


class ListWriter(ChainWriter):
    def __init__(self):
        self.batches, self.checkpoints, self.closed = [], [], False

    def write(self, batch):
        self.batches.append(batch)

    def save_checkpoint(self, record):
        self.checkpoints.append(record)

    def close(self):
        self.closed = True


def phases(tune=5, draws=4, record_tune=True):
    return resolve_blocks(
        (
            Phase("tune", (SCALE,), Iterations(tune), record=record_tune),
            Phase("sample", (), Iterations(draws), warmup=False),
        ),
        ToyStep(),
    )


def run(step=None, schedule=None, codec=ValueCodec(), draws_per_batch=3):
    schedule = schedule or phases()
    writer, monitor = ListWriter(), RecordingMonitor()
    recorder = ChainRecorder(0, make_spec(schedule), codec, writer, monitor, draws_per_batch)
    loop = run_chain(
        step or ToyStep(),
        NormalBundle.of(2),
        schedule,
        INIT_RESULT,
        recorder,
        ControlPoint.fresh(fresh_state()),
    )
    points = [point.state.position.copy() for point in loop]
    return points, recorder, writer, monitor


def test_batches_by_phase_and_size():
    points, recorder, writer, _ = run()
    layout = [(b.draw_start, b.phase, b.warmup, len(b.values["x"])) for b in writer.batches]
    assert layout == [
        (0, "tune", True, 3),
        (3, "tune", True, 2),
        (5, "sample", False, 3),
        (8, "sample", False, 1),
    ]
    np.testing.assert_array_equal(np.concatenate([b.values["x"] for b in writer.batches]), points)
    assert writer.batches[0].stats["accept_prob"].dtype == np.float64
    assert writer.batches[0].stats["accepted"].dtype == np.bool_
    assert recorder.draws == 9 and recorder.iterations == {"tune": 5, "sample": 4}
    # Checkpoints at each phase end and at the chain's end, after the draws before them
    assert [(c.boundary, c.draw, c.format) for c in writer.checkpoints] == [
        ("phase_end", 5, "test/1"),
        ("phase_end", 9, "test/1"),
        ("end", 9, "test/1"),
    ]
    assert writer.closed and recorder.ended


def test_unrecorded_phases_are_not_stored():
    _, recorder, writer, _ = run(schedule=phases(record_tune=False))
    assert [b.phase for b in writer.batches] == ["sample", "sample"]
    assert writer.batches[0].draw_start == 0
    assert recorder.iterations == {"tune": 5, "sample": 4}


def test_events_summaries_and_warnings():
    _, recorder, writer, monitor = run(step=ToyStep(warn_at=2))
    kinds = monitor.kinds()
    # A warning comes before its iteration's progress event; each phase end, then the chain's last
    assert kinds == [
        *["progress", "progress", "warning", "progress", "progress", "progress", "phase_end"],
        *(["progress"] * 4 + ["phase_end", "progress"]),
    ]
    phase_end = monitor.events[6][1]
    assert phase_end.progress.phase_idx == 0 and phase_end.progress.iteration == 5
    tune_stats = [b.stats for b in writer.batches if b.phase == "tune"]
    accept = np.concatenate([s["accept_prob"] for s in tune_stats])
    accepted = np.concatenate([s["accepted"] for s in tune_stats])
    np.testing.assert_allclose(phase_end.stats["accept_prob"], accept.mean())
    assert phase_end.stats["accepted"] == accepted.sum()
    (warning,) = recorder.warnings
    assert warning.chain == 0 and warning.progress == PhaseProgress(0, 3, warning.progress.elapsed)
    assert warning.warning.message == "toy warning"


def test_progress_is_throttled():
    _, _, _, monitor = run()
    assert monitor.kinds().count("progress") == 10
    schedule = phases()
    writer, slow = ListWriter(), RecordingMonitor()
    slow.progress_interval = 3600.0
    recorder = ChainRecorder(0, make_spec(schedule), ValueCodec(), writer, slow, 3)
    loop = run_chain(
        ToyStep(),
        NormalBundle.of(2),
        schedule,
        INIT_RESULT,
        recorder,
        ControlPoint.fresh(fresh_state()),
    )
    list(loop)
    assert slow.kinds().count("progress") == 2  # the first, and the chain's last


def test_out_of_order_calls_raise():
    schedule = phases()
    recorder = ChainRecorder(
        0, make_spec(schedule), ValueCodec(), ListWriter(), RecordingMonitor(), 3
    )
    phase = schedule[0].phase
    state = fresh_state()
    point = ControlPoint(progress=PhaseProgress(0, 1), state=state)
    stats = {"accept_prob": 1.0, "accepted": True, "warning": None}
    recorder.record(phase, point, stats)
    with pytest.raises(RecorderError, match="doesn't follow"):
        recorder.record(phase, ControlPoint(progress=PhaseProgress(0, 3), state=state), stats)
    with pytest.raises(RecorderError, match="isn't at the last draw"):
        recorder.checkpoint(ControlPoint(progress=PhaseProgress(0, 2), state=state))
    recorder.checkpoint(ControlPoint(progress=PhaseProgress(0, 1), state=state, boundary="end"))
    with pytest.raises(RecorderError, match="has ended"):
        recorder.record(phase, ControlPoint(progress=PhaseProgress(0, 2), state=state), stats)


def test_checkpoint_without_a_codec_raises():
    schedule = phases()
    recorder = ChainRecorder(0, make_spec(schedule), None, ListWriter(), RecordingMonitor(), 3)
    point = ControlPoint(progress=PhaseProgress(0, 1), state=fresh_state())
    recorder.record(
        schedule[0].phase, point, {"accept_prob": 1.0, "accepted": True, "warning": None}
    )
    with pytest.raises(RecorderError, match="no checkpoint codec"):
        recorder.checkpoint(point)
