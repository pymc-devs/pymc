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
import dataclasses

import numpy as np
import pytest

from pymc.exceptions import UnsupportedControl
from pymc.monitors.base import RunReport
from pymc.sampling.checkpoint import Encoded, RunRecord
from pymc.sampling.recorder import ChainRecorder
from pymc.sampling.step.loop import ControlPoint, run_chain
from pymc.storage.memory import MemoryStorage, StorageError
from pymc.tuning.schedule import Iterations, Phase, PhaseProgress, resolve_blocks
from tests.sampling.step.toy import (
    INIT_RESULT,
    RecordingMonitor,
    ToyStep,
    ValueCodec,
    fresh_state,
    make_spec,
)

RUN = RunRecord(
    sampler_name="test",
    fingerprint="normal",
    spec=Encoded(arrays={}, attrs={}),
    checkpoint_format="test/1",
)


def report(time=1.5):
    return RunReport(
        status="finished", draws={}, sampling_time=time, warnings=(), convergence=None, versions={}
    )


def sample(storage, chains=2, tune=4, draws=3, steps=None):
    schedule = resolve_blocks(
        (
            Phase("tune", ToyStep().default_adapters(), Iterations(tune)),
            Phase("sample", (), Iterations(draws), warmup=False),
        ),
        ToyStep(),
    )
    spec = make_spec(schedule, chains=chains)
    storage.begin(spec, RUN)
    monitor = RecordingMonitor()
    loops, recorders = [], []
    for chain in range(chains):
        recorder = ChainRecorder(
            chain, spec, ValueCodec(), storage.chain_writer(chain), monitor, storage.draws_per_batch
        )
        recorders.append(recorder)
        loops.append(
            run_chain(
                ToyStep(),
                spec.bundle,
                schedule,
                INIT_RESULT,
                recorder,
                ControlPoint.fresh(fresh_state(seed=chain)),
            )
        )
    positions = {chain: [] for chain in range(chains)}
    for chain, loop in enumerate(loops):
        for i, point in enumerate(loop):
            if steps is not None and i >= steps[chain]:
                loop.close()  # cancelled: the runner writes the open batch
                recorders[chain].flush()
                break
            positions[chain].append(point.state.position.copy())
    return positions


def test_groups_as_pm_sample_builds_them():
    storage = MemoryStorage(draws_per_batch=2)
    positions = sample(storage)
    storage.finalize(report())
    tree = storage.result()
    assert list(tree.children) == [
        "warmup_posterior",
        "posterior",
        "warmup_sample_stats",
        "sample_stats",
    ]
    assert tree["posterior"]["x"].dims == ("chain", "draw", "x_dim_0")
    for chain in range(2):
        np.testing.assert_array_equal(
            tree["warmup_posterior"]["x"].values[chain], positions[chain][:4]
        )
        np.testing.assert_array_equal(tree["posterior"]["x"].values[chain], positions[chain][4:])
    stats = tree["sample_stats"].to_dataset()
    assert set(stats.data_vars) == {"accept_prob", "accepted"}  # the warning stat is left out
    assert stats["accepted"].dtype == np.bool_
    for group in tree.children.values():
        assert group.attrs["sampling_time"] == 1.5 and group.attrs["tuning_steps"] == 4
        assert group.attrs["inference_library"] == "pymc"


def test_without_warmup_and_partial_runs():
    storage = MemoryStorage(save_warmup=False)
    sample(storage, steps={0: 6, 1: 5})  # cancelled after 7 and 6 iterations (4 of tuning)
    assert "posterior" in storage.to_datatree().children  # before finalize, without attrs
    storage.finalize(report())
    tree = storage.result()
    assert list(tree.children) == ["posterior", "sample_stats"]
    assert tree["posterior"].sizes["draw"] == 2  # trimmed to what every chain has
    assert tree["posterior"].attrs["tuning_steps"] == 4


def test_checkpoints_and_resume():
    storage = MemoryStorage()
    assert storage.resume() is None
    sample(storage)
    stored = storage.resume()
    assert stored.run is RUN
    assert {chain: record.boundary for chain, record in stored.chains.items()} == {
        0: "end",
        1: "end",
    }
    assert stored.chains[0].progress.phase_idx == 1
    no_checkpoints = MemoryStorage()
    no_checkpoints.begin(storage._spec, dataclasses.replace(RUN, checkpoint_format=None))
    with pytest.raises(UnsupportedControl, match="'resume' is not supported by 'test'"):
        no_checkpoints.resume()


def test_writes_out_of_order_or_after_finalize_raise():
    storage = MemoryStorage()
    sample(storage)
    writer = storage.chain_writer(0)
    batch = storage._spec.bundle.postprocess
    with pytest.raises(StorageError, match="starts at draw 0"):
        from pymc.bundles.base import RawDraws

        writer.write(
            batch(
                RawDraws(
                    chain=0,
                    draw_start=0,
                    phase="sample",
                    warmup=False,
                    structure=None,
                    space="unconstrained_raveled",
                    values={"position": np.zeros((1, 2))},
                    stats={},
                )
            )
        )
    storage.finalize(report())
    with pytest.raises(StorageError, match="finalized"):
        writer.save_checkpoint(storage.resume().chains[0])
    with pytest.raises(StorageError, match="already holds a run"):
        storage.begin(storage._spec, RUN)
    assert PhaseProgress(0).iteration == 0
