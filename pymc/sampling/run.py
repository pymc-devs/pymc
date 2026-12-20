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

"""Running a request: the part of ``start_sampling`` after the arguments are translated."""

from __future__ import annotations

import dataclasses

from typing import TYPE_CHECKING, Any

from pymc.sampling.base import Sampler, SampleRequest

if TYPE_CHECKING:
    from pymc.model.core import Model
    from pymc.monitors.base import Monitor
    from pymc.progress_bar.progress import ProgressBarOptions
    from pymc.sampling.checkpoint import RunRecord
    from pymc.sampling.handle import RunHandle
    from pymc.sampling.spec import RunSpec

__all__ = [
    "UnacceptedArgumentError",
    "default_monitors",
    "make_request",
    "reject_unaccepted",
    "run_record",
    "run_request",
]

# Arguments every sampler takes, because they are resolved before it is called
_ALWAYS_ACCEPTED = frozenset({"sampler", "storage", "monitor", "progressbar"})


class UnacceptedArgumentError(TypeError):
    """An argument the chosen sampler doesn't use."""


_DEFAULTS: dict[str, Any] = {
    "draws": 1000,
    "tune": None,
    "chains": None,
    "cores": None,
    "random_seed": None,
    "model_transform": None,
    "backend": None,
    "compile_kwargs": {},
    "sampler": None,
    "storage": None,
    "monitor": None,
    "progressbar": True,
}


def make_request(**arguments: Any) -> SampleRequest:
    """A request with the given arguments, and defaults for the others.

    The arguments are recorded in ``given``. ``backend`` is folded into ``compile_kwargs`` as its
    ``"mode"``, as ``pymc.sample`` folds it, so giving both raises. Until ``start_sampling``
    translates ``pymc.sample``'s arguments (M4), this is how a request is written.
    """
    from pymc.pytensorf import resolve_backend_compile_kwargs

    unknown = set(arguments) - set(_DEFAULTS)
    if unknown:
        raise TypeError(f"Unknown sampling arguments: {sorted(unknown)}")
    values = {**_DEFAULTS, **arguments}
    values["compile_kwargs"] = resolve_backend_compile_kwargs(
        values["backend"], values["compile_kwargs"]
    )
    return SampleRequest(**values, given=frozenset(arguments))


def reject_unaccepted(request: SampleRequest, sampler: Sampler) -> None:
    """Raise for every argument the user passed that the sampler doesn't use."""
    unaccepted = sorted(request.given - _ALWAYS_ACCEPTED - sampler.accepts)
    if unaccepted:
        raise UnacceptedArgumentError(
            f"The {sampler.name!r} sampler doesn't take {', '.join(unaccepted)}"
        )


def default_monitors(progressbar: bool | ProgressBarOptions) -> list[Monitor]:
    """The monitors of a run that names none: a progress bar, unless ``progressbar`` is False.

    A string, such as ``"combined"``, is the bar's display.
    """
    from pymc.monitors.progress_bar import ProgressBarMonitor

    # TODO: in a non-interactive session, such as a batch job, a progress file instead of the bar
    if progressbar is False:
        return []
    if progressbar is True:
        return [ProgressBarMonitor()]
    return [ProgressBarMonitor(display=progressbar)]


def run_record(sampler: Sampler, spec: RunSpec) -> RunRecord:
    """What ``storage.begin`` stores once, for a resume."""
    from pymc.sampling.checkpoint import RunRecord

    codec = sampler.checkpoint_codec
    return RunRecord(
        sampler_name=sampler.name,
        fingerprint=spec.bundle.fingerprint,
        spec=sampler.record(spec),
        checkpoint_format=codec.format if codec is not None else None,
    )


def _check_capabilities(sampler: Sampler) -> None:
    """A sampler without a checkpoint codec saves no checkpoints, so it can't offer them."""
    needs_codec = {"checkpoint", "stop"} & sampler.capabilities.controls
    if sampler.checkpoint_codec is None and needs_codec:
        raise TypeError(
            f"The {sampler.name!r} sampler has no checkpoint_codec, so it can't offer "
            f"{sorted(needs_codec)}"
        )


def run_request(model: Model, request: SampleRequest) -> RunHandle:
    """Set up and start a run; an inline run advances only while its result is waited for.

    The sampler is ``request.sampler``, or ``StepSampler()``; the storage is
    ``request.storage``, or ``MemoryStorage()``; the monitors are ``request.monitor``, or
    ``default_monitors(request.progressbar)``. ``progressbar`` only shapes the default monitors,
    so it can't be given with ``monitor``.
    """
    from pymc.monitors.base import Monitor
    from pymc.monitors.group import MonitorGroup
    from pymc.sampling.step.sampler import StepSampler
    from pymc.storage.memory import MemoryStorage

    if request.sampler is None:
        sampler: Sampler = StepSampler()
    elif isinstance(request.sampler, Sampler):
        sampler = request.sampler
    else:
        raise NotImplementedError("Samplers chosen by name come with the plugin registry (M5)")
    reject_unaccepted(request, sampler)
    if request.monitor is not None and "progressbar" in request.given:
        raise ValueError(
            "progressbar only shapes the default monitors, so it can't be given with monitor="
        )
    if request.chains is None:
        request = dataclasses.replace(request, chains=sampler.default_chains(request.cores))
    assert request.chains is not None
    sampler = sampler.for_run(request.cores, request.chains)
    _check_capabilities(sampler)
    spec = sampler.setup(model, request)

    storage = request.storage if request.storage is not None else MemoryStorage()
    storage.begin(spec, run_record(sampler, spec))
    if request.monitor is None:
        monitor: Monitor = MonitorGroup(default_monitors(request.progressbar))
    elif isinstance(request.monitor, Monitor):
        monitor = request.monitor
    else:
        monitor = MonitorGroup(request.monitor)
    return sampler.start(spec, storage, monitor)
