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

import numpy as np
import pytest

from pymc.exceptions import UnsupportedControl
from pymc.initial_point.base import InitResult
from pymc.sampling.base import Sampler
from pymc.sampling.handle import RunHandle
from pymc.sampling.spec import RunSpec, SamplerCapabilities

CAPABILITIES = SamplerCapabilities(
    controls=frozenset(), progress="end_only", streaming_output=False, live_stats=False
)


class MinimalSampler(Sampler):
    name = "minimal"
    capabilities = CAPABILITIES
    accepts = frozenset({"draws", "chains"})

    def setup(self, model, request):
        raise NotImplementedError

    def start(self, spec, storage, monitor):
        raise NotImplementedError


class MinimalHandle(RunHandle):
    status = "pending"
    capabilities = CAPABILITIES

    def progress(self):
        return {}

    def add_done_callback(self, fn):
        pass

    def result(self, timeout=None):
        raise NotImplementedError

    async def wait_async(self):
        raise NotImplementedError


def test_run_spec_chains():
    spec = RunSpec(
        description="test",
        bundle=None,
        init_result=InitResult(positions=np.zeros((3, 1))),
        schedule=(),
        stats={},
        seeds=(1, 2, 3),
    )
    assert spec.chains == 3
    assert spec.checkpoint is None


def test_sampler_optional_methods():
    sampler = MinimalSampler()
    with pytest.raises(UnsupportedControl, match="'resume' is not supported by 'minimal'"):
        sampler.resume(None, None)
    with pytest.raises(UnsupportedControl, match="'extend'"):
        sampler.extend(None, [])
    assert sampler.default_chains(cores=6) == 6
    assert sampler.default_chains(cores=1) == 2
    assert sampler.default_chains(cores=None) >= 2
    assert sampler.for_run(cores=4, chains=4) is sampler
    assert sampler.capabilities is CAPABILITIES


def test_sampler_subclass_checks():
    class NoCapabilities(Sampler):
        name = "none"
        accepts = frozenset()
        setup = start = MinimalSampler.setup

    with pytest.raises(TypeError, match=r"abstract.*capabilities"):
        NoCapabilities()
    with pytest.raises(TypeError, match=r"names \['step'\], which aren't arguments"):

        class Typo(MinimalSampler):
            accepts = frozenset({"draws", "step"})

    with pytest.raises(TypeError, match="no checkpoint_codec, so it can't resume"):

        class Resumes(MinimalSampler):
            def resume(self, model, checkpoint):
                raise NotImplementedError


@pytest.mark.parametrize("control", ["pause", "resume", "stop", "cancel", "checkpoint"])
def test_run_handle_controls_default_to_unsupported(control):
    handle = MinimalHandle()
    with pytest.raises(UnsupportedControl) as exc:
        getattr(handle, control)()
    assert exc.value.control == control


def test_abstract_contracts_cannot_be_instantiated():
    with pytest.raises(TypeError, match="abstract"):
        Sampler()
    with pytest.raises(TypeError, match="abstract"):
        RunHandle()


class ScopedHandle(MinimalHandle):
    """A handle whose run ends when it is stopped or cancelled, or fails to end."""

    def __init__(self, controls, status="running", error=None):
        self.capabilities = SamplerCapabilities(
            controls=frozenset(controls),
            progress="end_only",
            streaming_output=False,
            live_stats=False,
        )
        self.status = status
        self.error = error
        self.calls = []

    def stop(self):
        self.calls.append("stop")
        self.status = "stopped"

    def cancel(self):
        self.calls.append("cancel")
        self.status = "cancelled"

    def result(self, timeout=None):
        self.calls.append("result")
        if self.error is not None:
            raise self.error
        return "datatree"


def test_with_block_stops_or_cancels_the_run_and_waits():
    with ScopedHandle({"stop", "cancel"}) as handle:
        pass
    assert handle.calls == ["stop", "result"]
    with ScopedHandle({"cancel"}) as handle:
        pass
    assert handle.calls == ["cancel", "result"]
    with ScopedHandle({"stop"}, status="finished") as handle:
        pass
    assert handle.calls == []
    with pytest.warns(UserWarning, match="neither stopped nor cancelled"):
        with ScopedHandle(()) as handle:
            pass
    assert handle.calls == []


def test_with_block_never_hides_the_block_error(caplog):
    handle = ScopedHandle({"stop"}, error=RuntimeError("worker died"))
    with caplog.at_level(logging.ERROR, logger="pymc.sampling.handle"):
        with pytest.raises(ValueError, match="in the block"):
            with handle:
                raise ValueError("in the block")
    assert "worker died" in caplog.text
    with pytest.raises(RuntimeError, match="worker died"):
        with ScopedHandle({"stop"}, error=RuntimeError("worker died")):
            pass
