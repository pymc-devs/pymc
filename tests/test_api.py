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
import importlib
import pickle
import runpy

from pathlib import Path

import numpy as np
import pytest

import pymc

from pymc import api
from pymc.exceptions import UnsupportedControl
from pymc.sampling.checkpoint import Encoded, RunRecord
from pymc.storage import Storage, StorageCapabilities
from pymc.tuning.schedule import PhaseProgress

# The modules that define what pymc.api re-exports: all their __all__, or the names given
HOME_MODULES: dict[str, tuple[str, ...] | None] = {
    "pymc.bundles.base": None,
    "pymc.bundles.model": ("GradBundle", "LogpBundle", "ModelBundle", "PriorLikelihoodBundle"),
    "pymc.comm.base": None,
    "pymc.comm.identity": None,
    "pymc.exceptions": ("UnsupportedControl",),
    "pymc.initial_point.base": None,
    "pymc.monitors.base": None,
    "pymc.registry": ("recordable", "registry_key"),
    "pymc.sampling.base": None,
    "pymc.sampling.checkpoint": None,
    "pymc.sampling.handle": None,
    "pymc.sampling.prepare": None,
    "pymc.sampling.recorder": None,
    "pymc.sampling.spec": None,
    "pymc.sampling.step.loop": ("ControlPoint", "Recorder", "run_chain"),
    "pymc.sampling.step.sampler": (
        "CoverageError",
        "StepCheckpointCodec",
        "StepRunSpec",
        "StepSampler",
    ),
    "pymc.step_methods.base": None,
    "pymc.step_methods.covariance": None,
    "pymc.step_methods.params": None,
    "pymc.storage.base": None,
    "pymc.tuning.adaptation": None,
    "pymc.tuning.schedule": None,
    "pymc.tuning.validation": ("ScheduleError", "check_binding", "check_schedule"),
}


def test_api_version():
    assert pymc.api is api
    assert api.API_VERSION == 0


def test_api_reexports_every_contract_of_its_home_modules():
    exported = set(api.__all__) - {"API_VERSION"}
    defined = {}
    for module_name, names in HOME_MODULES.items():
        module = importlib.import_module(module_name)
        if names is None:
            names = module.__all__
        else:
            assert set(names) <= set(getattr(module, "__all__", names)), module_name
        for name in names:
            defined[name] = getattr(module, name)
    assert exported == set(defined)
    for name, obj in defined.items():
        assert getattr(api, name) is obj, name


@pytest.mark.parametrize(
    "cls",
    [
        api.Storage,
        api.ChainWriter,
        api.Sampler,
        api.RunHandle,
        api.CompiledBundle,
        api.BundleCache,
        api.InitStrategy,
        api.InitialDistribution,
        api.Covariance,
        api.Comm,
        api.Step,
        api.StopCondition,
    ],
)
def test_abstract_contracts(cls):
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_monitor_defaults_do_nothing():
    monitor = api.Monitor()
    assert monitor.progress_interval == 0.1
    for method in ("on_start", "on_progress", "on_phase_end", "on_warning", "on_finish"):
        assert getattr(monitor, method)(None) is None


def test_records_are_frozen():
    record = RunRecord(
        sampler_name="s",
        fingerprint="f",
        spec=Encoded(arrays={}, attrs={}),
        checkpoint_format=None,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.fingerprint = "g"
    checkpoint = api.OpaqueCheckpoint(progress=PhaseProgress(phase_idx=0), data=b"\x00")
    assert checkpoint.boundary is None
    assert api.InitResult(positions=np.zeros((2, 3))).approximation is None


class InMemory(Storage):
    draws_per_batch = 10
    checkpoint_every = None
    capabilities = StorageCapabilities(durable=False, variable_shapes=False, worker_writes=False)

    def begin(self, spec, run):
        pass

    def resume(self):
        return None

    def chain_writer(self, chain):
        raise NotImplementedError

    def finalize(self, report):
        pass

    def to_datatree(self):
        return "datatree"


def test_storage_defaults():
    storage = InMemory()
    assert storage.result() == "datatree"
    with pytest.raises(UnsupportedControl, match="'reopen' is not supported by 'InMemory'"):
        storage.reopen()
    with pytest.raises(UnsupportedControl, match="'extend'"):
        storage.extend(None, None)


def test_unsupported_control_pickles():
    exc = pickle.loads(pickle.dumps(UnsupportedControl("pause", "nutpie")))
    assert (exc.control, exc.sampler) == ("pause", "nutpie")
    assert isinstance(exc, NotImplementedError)


def test_build_reads_api_version_from_the_api_module():
    # setup.py writes the pymc.api entry point from this value; running it with another name
    # than "__main__" defines its helpers without building anything.
    setup_py = Path(pymc.__file__).parents[1] / "setup.py"
    if not setup_py.exists():
        pytest.skip("Not a source checkout")
    assert runpy.run_path(str(setup_py), run_name="pymc_setup")["api_version"]() == api.API_VERSION
