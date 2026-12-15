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
import logging

from pymc.monitors.base import ProgressEvent
from pymc.monitors.group import MonitorGroup
from pymc.tuning.schedule import PhaseProgress
from tests.sampling.step.toy import RecordingMonitor


class Failing(RecordingMonitor):
    def on_phase_end(self, event):
        raise RuntimeError("broken")


def event(chain=0):
    return ProgressEvent(chain, PhaseProgress(0, 1), {})


def test_fans_out_in_order_and_stops_calling_a_failing_monitor(caplog):
    first, failing, last = RecordingMonitor(), Failing(), RecordingMonitor()
    group = MonitorGroup([first, failing, last])
    with caplog.at_level(logging.ERROR):
        group.on_phase_end(event())
    assert "failed in on_phase_end" in caplog.text
    group.on_warning("w")
    assert first.kinds() == last.kinds() == ["phase_end", "warning"]
    assert failing.kinds() == []
    assert group.monitors == (first, failing, last)
    assert group.errors[0] is None and group.errors[2] is None
    assert str(group.errors[1]) == "broken"
    group.revive()
    group.on_warning("w")
    assert group.errors == [None, None, None] and failing.kinds() == ["warning"]


def test_progress_is_throttled_per_monitor_and_chain():
    fast, slow = RecordingMonitor(), RecordingMonitor()
    slow.progress_interval = 3600.0
    group = MonitorGroup([fast, slow])
    assert group.progress_interval == 0.0
    for _ in range(3):
        group.on_progress(event(0))
        group.on_progress(event(1))
    assert fast.kinds().count("progress") == 6
    assert [e.chain for _, e in slow.events] == [0, 1]
    assert MonitorGroup().progress_interval == 0.1
