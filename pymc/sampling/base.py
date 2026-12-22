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

"""The sampler contract.

A sampler holds an algorithm with every one of its settings, and handles a run in two steps:
``setup`` prepares it in the calling process and returns a ``RunSpec`` (:mod:`pymc.sampling.spec`);
``start`` runs it and returns a ``RunHandle`` at once. It is one contract for every sampler:
PyMC's step sampler, which runs ``Step``s in the canonical loop, and samplers that run a whole
loop of their own, such as SMC's or an external library's.
"""

from __future__ import annotations

import dataclasses
import os

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self

from pymc.exceptions import UnsupportedControl
from pymc.monitors.base import Monitor
from pymc.sampling.checkpoint import Checkpoint, CheckpointCodec, CkptT, Encoded
from pymc.sampling.handle import RunHandle
from pymc.sampling.spec import SamplerCapabilities, SpecT
from pymc.storage.base import Storage
from pymc.tuning.schedule import Schedule

if TYPE_CHECKING:
    # Legacy modules, used in annotations only: importing them here would load the model
    # machinery whenever pymc.api is imported.
    from pymc.model.core import Model
    from pymc.progress_bar import ProgressBarOptions
    from pymc.util import RandomState

__all__ = ["SampleRequest", "Sampler"]


@dataclass(frozen=True, kw_only=True)
class SampleRequest:
    """``pymc.sample``'s arguments after translation; nothing resolved yet.

    It holds the settings that every algorithm may share, and the output. The settings of the
    algorithm itself, such as a step sampler's step, initialization and schedule, are the
    sampler's.
    """

    draws: int
    tune: int | None
    chains: int | None  # chains=, else sampler.default_chains(cores), set before setup
    cores: int | None  # chooses PyMC's runner, or goes to a library's sampler
    random_seed: RandomState
    model_transform: Callable[[Model], Model] | None
    backend: str | None  # for samplers that compile the model themselves
    compile_kwargs: dict  # backend= already folded in, as its "mode"
    sampler: Sampler | str | None  # the algorithm, with all its settings
    storage: Storage | None
    monitor: Monitor | Sequence[Monitor] | None
    progressbar: bool | ProgressBarOptions
    given: frozenset[str]  # the arguments the user passed


class Sampler(ABC, Generic[SpecT, CkptT]):
    """An algorithm with all its settings: it sets up a run and runs its loop.

    ``SpecT`` is the spec its ``setup`` returns and its ``start`` receives; ``CkptT`` is what one
    chain's checkpoint holds, which its loop saves and its ``resume`` reads back. Subclasses take
    every setting of their algorithm as typed, immutable constructor arguments.
    """

    name: ClassVar[str]  # its name in the plugin registry and in checkpoints
    accepts: ClassVar[frozenset[str]]  # the arguments of pymc.sample it uses; the others raise
    # How its checkpoints are stored; None: it saves none, so its runs can't be resumed.
    # Not a ClassVar: a ClassVar can't hold a type variable.
    checkpoint_codec: CheckpointCodec[CkptT] | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        accepts = cls.__dict__.get("accepts")
        if accepts is not None and (
            unknown := set(accepts) - {f.name for f in dataclasses.fields(SampleRequest)}
        ):
            raise TypeError(
                f"{cls.__qualname__}.accepts names {sorted(unknown)}, which aren't arguments "
                "of a SampleRequest"
            )
        if getattr(cls, "checkpoint_codec", None) is None and cls.resume is not Sampler.resume:
            raise TypeError(f"{cls.__qualname__} has no checkpoint_codec, so it can't resume")

    @property
    @abstractmethod
    def capabilities(self) -> SamplerCapabilities:
        """What the sampler allows; read after ``for_run``.

        A class attribute is enough for most samplers. PyMC's take their runner's, because the
        controls depend on where the chains run.
        """

    # In the calling process, before any chain starts

    def for_run(self, cores: int | None, chains: int) -> Self:
        """The sampler that runs ``chains`` chains on at most ``cores`` cores.

        Called before ``setup`` or ``resume``. PyMC's samplers choose their runner here, when
        none was given.
        """
        return self

    @abstractmethod
    def setup(self, model: Model, request: SampleRequest) -> SpecT:
        """Validate, compile, initialize and build the starting states."""

    def record(self, spec: SpecT) -> Encoded:
        """What ``storage.begin`` stores for a resume: by default, the spec's base fields.

        A sampler that resumes adds the fields it needs to rebuild its spec.
        """
        from pymc.sampling.codec import encode_run_spec

        return encode_run_spec(spec)

    def resume(self, model: Model, checkpoint: Checkpoint[CkptT]) -> SpecT:
        """Rebuild the spec of a stored run, from its run record and checkpoints."""
        raise UnsupportedControl("resume", self.name)

    def extend(self, spec: SpecT, phases: Schedule) -> SpecT:
        """Append phases to a resumed, finished run."""
        raise UnsupportedControl("extend", self.name)

    @abstractmethod
    def start(self, spec: SpecT, storage: Storage, monitor: Monitor) -> RunHandle:
        """Start the run and return its handle at once."""

    def default_chains(self, cores: int | None) -> int:
        """The number of chains when the user passes none; ``cores`` if the user passed it."""
        return max(2, cores or min(4, os.cpu_count() or 1))
