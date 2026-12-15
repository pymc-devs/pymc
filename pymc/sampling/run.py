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

from typing import Any

from pymc.sampling.base import SampleRequest

__all__ = ["make_request"]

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
    "progressbar": False,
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
