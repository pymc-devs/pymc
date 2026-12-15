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

"""The extension API: the contracts that steps, samplers, storages and monitors implement.

Every contract is defined in the module it belongs to and re-exported here, so extension
libraries can import everything from one place. :data:`API_VERSION` is bumped only when these
contracts change, so a library can dispatch on it instead of on PyMC's version.

Version 0 is the first draft of the contracts and may still change.
"""

from typing import Final

from pymc.bundles.base import (
    BundleCache,
    BundleT,
    CompiledBundle,
    DrawBatch,
    ModelSpace,
    OutputLayout,
    RawDraws,
    VarLayout,
    VarSpace,
)
from pymc.comm.base import Comm
from pymc.exceptions import UnsupportedControl
from pymc.initial_point.base import (
    Approximation,
    InitialDistribution,
    InitPipeline,
    InitResult,
    InitStrategy,
    upstream_seed,
)
from pymc.monitors.base import (
    ConvergenceReport,
    Monitor,
    ProgressEvent,
    RunInfo,
    RunReport,
    SamplingWarning,
)
from pymc.sampling.base import Sampler, SampleRequest
from pymc.sampling.checkpoint import (
    ChainCheckpoint,
    Checkpoint,
    CheckpointCodec,
    CkptT,
    Encoded,
    JSONValue,
    OpaqueCheckpoint,
    RunRecord,
)
from pymc.sampling.handle import RunHandle, RunStatus
from pymc.sampling.spec import RunSpec, SamplerCapabilities, SpecT
from pymc.step_methods.base import (
    ParamsT,
    Requirements,
    SignalsT,
    SpaceMismatchError,
    Stat,
    StateT,
    Stats,
    Step,
    StepState,
    check_space,
)
from pymc.step_methods.covariance import Covariance
from pymc.step_methods.params import (
    Param,
    ParamField,
    ParamRef,
    Signal,
    SignalField,
    SignalRef,
    param_field,
    signal_field,
)
from pymc.storage.base import (
    ChainWriter,
    CheckpointRecord,
    Storage,
    StorageCapabilities,
    StoredRun,
)
from pymc.tuning.adaptation import Adapter, AdaptStateT, InputsT, OnBlock, ValueT
from pymc.tuning.schedule import (
    AdapterSlot,
    AllOf,
    AnyOf,
    Iterations,
    Phase,
    PhaseProgress,
    ResolvedPhase,
    ResolvedSchedule,
    RunView,
    Schedule,
    StopCondition,
    default_schedule,
    resolve_blocks,
)

# The only place the number is written: the build copies it into the package's metadata, as
# the name of the `pymc.api` entry point (see setup.py), so it can be read without importing pymc.
API_VERSION: Final = 0

__all__ = [
    "API_VERSION",
    "AdaptStateT",
    "Adapter",
    "AdapterSlot",
    "AllOf",
    "AnyOf",
    "Approximation",
    "BundleCache",
    "BundleT",
    "ChainCheckpoint",
    "ChainWriter",
    "Checkpoint",
    "CheckpointCodec",
    "CheckpointRecord",
    "CkptT",
    "Comm",
    "CompiledBundle",
    "ConvergenceReport",
    "Covariance",
    "DrawBatch",
    "Encoded",
    "InitPipeline",
    "InitResult",
    "InitStrategy",
    "InitialDistribution",
    "InputsT",
    "Iterations",
    "JSONValue",
    "ModelSpace",
    "Monitor",
    "OnBlock",
    "OpaqueCheckpoint",
    "OutputLayout",
    "Param",
    "ParamField",
    "ParamRef",
    "ParamsT",
    "Phase",
    "PhaseProgress",
    "ProgressEvent",
    "RawDraws",
    "Requirements",
    "ResolvedPhase",
    "ResolvedSchedule",
    "RunHandle",
    "RunInfo",
    "RunRecord",
    "RunReport",
    "RunSpec",
    "RunStatus",
    "RunView",
    "SampleRequest",
    "Sampler",
    "SamplerCapabilities",
    "SamplingWarning",
    "Schedule",
    "Signal",
    "SignalField",
    "SignalRef",
    "SignalsT",
    "SpaceMismatchError",
    "SpecT",
    "Stat",
    "StateT",
    "Stats",
    "Step",
    "StepState",
    "StopCondition",
    "Storage",
    "StorageCapabilities",
    "StoredRun",
    "UnsupportedControl",
    "ValueT",
    "VarLayout",
    "VarSpace",
    "check_space",
    "default_schedule",
    "param_field",
    "resolve_blocks",
    "signal_field",
    "upstream_seed",
]
