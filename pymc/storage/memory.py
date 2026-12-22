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

"""In-memory storage: the draws as numpy arrays, from which it builds ``pymc.sample``'s DataTree."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from pymc.exceptions import UnsupportedControl
from pymc.storage.base import (
    ChainWriter,
    CheckpointRecord,
    Storage,
    StorageCapabilities,
    StoredRun,
)

if TYPE_CHECKING:
    from xarray import DataTree

    from pymc.bundles.base import DrawBatch
    from pymc.monitors.base import RunReport
    from pymc.sampling.checkpoint import RunRecord
    from pymc.sampling.spec import RunSpec

__all__ = ["MemoryStorage", "StorageError"]

# group of draws → group of their stats
_STATS_GROUP = {"posterior": "sample_stats", "warmup_posterior": "warmup_sample_stats"}


class StorageError(RuntimeError):
    """A write the storage can't take."""


class MemoryStorage(Storage):
    """Keeps the draws in numpy arrays, and builds the DataTree from them as ``pymc.sample`` does.

    The groups are those of PyMC's ``DataTreeConverter``, built with the same helpers:
    ``warmup_posterior`` and ``posterior`` (draws of phases with ``warmup=True`` and
    ``warmup=False``), ``warmup_sample_stats`` and ``sample_stats``, then ``observed_data`` and
    ``constant_data``. Stats are named by their ``arviz_name``, and warning stats are left out.
    Once finalized, the arrays are trimmed to the draws every chain has, and each group gets the
    ``sampling_time`` and ``tuning_steps`` attributes.

    It keeps the run record and each chain's latest checkpoint for ``resume``, in memory only:
    they aren't in the DataTree it builds, and they don't outlive the process.
    """

    def __init__(self, draws_per_batch: int = 100, save_warmup: bool = True):
        self.draws_per_batch = draws_per_batch
        self.checkpoint_every: int | None = None
        self.save_warmup = save_warmup
        self._spec: RunSpec | None = None
        self._run: RunRecord | None = None
        self.report: RunReport | None = None

    @property
    def capabilities(self) -> StorageCapabilities:
        return StorageCapabilities(durable=False, variable_shapes=False, worker_writes=False)

    def begin(self, spec: RunSpec, run: RunRecord) -> None:
        if self._spec is not None:
            raise StorageError("This storage already holds a run")
        self._spec, self._run = spec, run
        chains = spec.chains
        # The most draws each group can get, from the phases' bounds
        self._capacity = {"posterior": 0, "warmup_posterior": 0}
        for resolved in spec.schedule:
            phase = resolved.phase
            bound = phase.until.max_iterations()
            if phase.record and bound is not None:
                self._capacity["warmup_posterior" if phase.warmup else "posterior"] += bound
        self._arrays: dict[str, dict[str, np.ndarray]] = {
            group: {} for group in (*_STATS_GROUP, *_STATS_GROUP.values())
        }
        self._counts = {group: np.zeros(chains, dtype=int) for group in _STATS_GROUP}
        self._draws = np.zeros(chains, dtype=int)  # draws received, per chain
        self._stat_names = {
            name: stat.arviz_name or name for name, stat in spec.stats.items() if not stat.warning
        }
        self._checkpoints: dict[int, CheckpointRecord] = {}

    def resume(self) -> StoredRun | None:
        if self._run is None:
            return None
        if self._run.checkpoint_format is None:
            raise UnsupportedControl("resume", sampler=self._run.sampler_name)
        return StoredRun(run=self._run, chains=dict(self._checkpoints))

    def chain_writer(self, chain: int) -> ChainWriter:
        if self._spec is None:
            raise StorageError("begin() comes before chain_writer()")
        return _Writer(self, chain)

    def _write(self, chain: int, batch: DrawBatch) -> None:
        if self.report is not None:
            raise StorageError("The run is finalized")
        if batch.draw_start != self._draws[chain]:
            raise StorageError(
                f"Chain {chain}: the batch starts at draw {batch.draw_start}, but "
                f"{self._draws[chain]} are stored"
            )
        n = next(iter(batch.values.values())).shape[0] if batch.values else 0
        self._draws[chain] += n
        group = "warmup_posterior" if batch.warmup else "posterior"
        start = self._counts[group][chain]
        self._counts[group][chain] += n
        if batch.warmup and not self.save_warmup:
            return
        self._put(group, chain, start, batch.values)
        stats = {self._stat_names[k]: v for k, v in batch.stats.items() if k in self._stat_names}
        self._put(_STATS_GROUP[group], chain, start, stats)

    def _put(self, group: str, chain: int, start: int, values: Mapping[str, np.ndarray]) -> None:
        arrays = self._arrays[group]
        capacity = self._capacity[group if group in self._capacity else _draws_group(group)]
        for name, value in values.items():
            if name not in arrays:
                assert self._spec is not None
                shape = (self._spec.chains, capacity, *value.shape[1:])
                arrays[name] = np.zeros(shape, dtype=value.dtype)
            arrays[name][chain, start : start + len(value)] = value

    def _save_checkpoint(self, record: CheckpointRecord) -> None:
        if self.report is not None:
            raise StorageError("The run is finalized")
        for chain in record.chains:
            self._checkpoints[chain] = record

    def finalize(self, report: RunReport) -> None:
        self.report = report

    def to_datatree(self) -> DataTree:
        from xarray import DataTree

        import pymc

        from pymc.backends.arviz import dict_to_dataset

        if self._spec is None:
            raise StorageError("The storage holds no run")
        layout = self._spec.bundle.output_layout()
        coords = dict(layout.coords)
        dims = {name: list(d) for name, d in layout.dims.items()}
        attrs = None
        if self.report is not None:
            attrs = {
                "sampling_time": self.report.sampling_time,
                "tuning_steps": int(self._counts["warmup_posterior"].min()),
            }
        groups: dict[str, Any] = {}
        draws_groups = ("warmup_posterior", "posterior") if self.save_warmup else ("posterior",)
        for group in draws_groups:
            if (n := int(self._counts[group].min())) > 0:
                data = {name: values[:, :n] for name, values in self._arrays[group].items()}
                groups[group] = dict_to_dataset(
                    data, inference_library=pymc, coords=coords, dims=dims, attrs=attrs
                )
        for group in draws_groups:
            if (n := int(self._counts[group].min())) > 0:
                stats_group = _STATS_GROUP[group]
                data = {name: values[:, :n] for name, values in self._arrays[stats_group].items()}
                groups[stats_group] = dict_to_dataset(
                    data, inference_library=pymc, dims=None, coords=coords, attrs=attrs
                )
        observed = layout.data.get("observed_data")
        if observed is not None:
            groups["observed_data"] = dict_to_dataset(
                observed, inference_library=pymc, coords=coords, dims=dims, sample_dims=[]
            )
        constant = layout.data.get("constant_data")
        if constant:
            dataset = dict_to_dataset(
                constant, inference_library=pymc, coords=coords, dims=dims, sample_dims=[]
            )
            for name, value in constant.items():  # as DataTreeConverter: scalars stay scalars
                if np.ndim(value) == 0 and f"{name}_dim_0" in dataset.sizes:
                    dataset = dataset.squeeze(f"{name}_dim_0", drop=True)
            groups["constant_data"] = dataset
        # Groups are ordered by draws then stats, as DataTreeConverter orders them
        order = ["warmup_posterior", "posterior", "warmup_sample_stats", "sample_stats"]
        ordered = {name: groups[name] for name in order if name in groups}
        ordered.update({k: v for k, v in groups.items() if k not in ordered})
        return DataTree.from_dict({f"/{name}": dataset for name, dataset in ordered.items()})


def _draws_group(stats_group: str) -> str:
    return next(group for group, stats in _STATS_GROUP.items() if stats == stats_group)


class _Writer(ChainWriter):
    def __init__(self, storage: MemoryStorage, chain: int):
        self.storage = storage
        self.chain = chain

    def write(self, batch: DrawBatch) -> None:
        self.storage._write(self.chain, batch)

    def save_checkpoint(self, record: CheckpointRecord) -> None:
        self.storage._save_checkpoint(record)
