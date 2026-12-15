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

"""The registry of recordable classes.

A record (a checkpoint, a run record) names each class it holds by its registry key,
``(module, name)``, and decoding it looks the class up here. Nothing in a record is imported or
executed: a class must already be registered, by importing the module that defines it.

- **The key** is ``(cls.__module__, name)``, where ``name`` is the class's own ``registry_name``
  if it declares one, and its ``__qualname__`` otherwise. Classes from different modules never
  clash.
- **Re-defining a class replaces its entry**, so re-running a notebook cell, reloading a module
  or defining a class inside a function all work.
- **PyMC's own entries can't be replaced**: registering another class under a key whose module
  is ``pymc`` or ``pymc.*`` raises.
- **There is one registry for every kind of class.** The key is unique on its own, and a record
  knows what kind of class each of its entries holds, so :func:`lookup` checks the kind with
  ``base``.

The contracts register their subclasses as they are defined (``Step``, ``StepState``,
``Param``, ``Signal``, ``Adapter``, ``StopCondition``, ``Covariance``); other recordable
classes use the :func:`recordable` decorator.

This module imports nothing from PyMC, so the contract modules can import it.
"""

from __future__ import annotations

from typing import Final, TypeVar

__all__ = [
    "MOVED_MODULES",
    "RegistryKey",
    "lookup",
    "recordable",
    "register",
    "registry_key",
]


RegistryKey = tuple[str, str]  # (module, name)

TypeT = TypeVar("TypeT", bound=type)

_REGISTRY: dict[RegistryKey, type] = {}

# Modules of PyMC's that moved, old path → new path, so that records written before a move
# still decode. Empty until the first move (the v7 steps' switch-over).
MOVED_MODULES: Final[dict[str, str]] = {}


def registry_key(cls: type) -> RegistryKey:
    """The key ``cls`` is recorded under: its module, and its own ``registry_name`` or qualname."""
    name = cls.__dict__.get("registry_name")
    return (cls.__module__, cls.__qualname__ if name is None else name)


def _is_protected(key: RegistryKey) -> bool:
    module, name = key
    # A class defined inside a function is redefined at every call, and can't be found again
    # anyway; only module-level classes of PyMC's are protected.
    return (module == "pymc" or module.startswith("pymc.")) and "<locals>" not in name


def register(cls: TypeT) -> TypeT:
    """Register ``cls`` under :func:`registry_key`; returns ``cls``.

    Registering the same class again does nothing. Another class under the same key replaces
    the entry, unless the key belongs to PyMC.
    """
    key = registry_key(cls)
    existing = _REGISTRY.get(key)
    if existing is not None and existing is not cls and _is_protected(key):
        raise ValueError(
            f"{key[1]!r} in {key[0]!r} is already registered by PyMC; "
            "a class of your own needs a module or a registry_name of its own"
        )
    _REGISTRY[key] = cls
    return cls


def recordable(cls: TypeT) -> TypeT:
    """Class decorator: make ``cls`` recordable, by registering it."""
    return register(cls)


def lookup(module: str, name: str, base: type | None = None) -> type:
    """The class registered under ``(module, name)``.

    Parameters
    ----------
    module : str
        The name of the module. Used as the first entry in the lookup key tuple.
    name : str
        The name of the type. Used as the second entry in the lookup key tuple.
    base : type | None
        If not None, it is used to check that the registered type is a subclass
        of the requested base. An error is raised if not.

    Returns
    -------
    entry : type
        The type that is stored under the ``(module, name)`` key.

    Raises
    ------
    LookupError
        If no type if found in the registry with the request key.
    TypeError
        If the type that is stored in the registry is not a subclass of ``base``.
    """
    cls = _REGISTRY.get((module, name))
    if cls is None and module in MOVED_MODULES:
        cls = _REGISTRY.get((MOVED_MODULES[module], name))
    if cls is None:
        raise LookupError(
            f"No class is registered as {name!r} from module {module!r}. Import {module!r} "
            "before decoding, so that its classes are registered."
        )
    if base is not None and not (isinstance(cls, type) and issubclass(cls, base)):
        raise TypeError(f"{name!r} from {module!r} is a {cls!r}, not a {base.__qualname__}")
    return cls
