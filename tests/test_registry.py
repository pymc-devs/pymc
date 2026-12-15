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
import pytest

from pymc.registry import MOVED_MODULES, lookup, register, registry_key
from pymc.step_methods.params import Param, ParamField
from pymc.tuning.schedule import Iterations, PhaseProgress, StopCondition


def make_class(module, qualname, base=object, **namespace):
    cls = type(qualname.rpartition(".")[2], (base,), {"__module__": module, **namespace})
    cls.__qualname__ = qualname
    return cls


def test_key_is_module_and_qualname():
    assert registry_key(PhaseProgress) == ("pymc.tuning.schedule", "PhaseProgress")
    assert lookup("pymc.tuning.schedule", "Iterations") is Iterations


def test_same_qualname_in_two_modules_gives_two_entries():
    a = register(make_class("notebook_a", "Thing"))
    b = register(make_class("notebook_b", "Thing"))
    assert lookup("notebook_a", "Thing") is a
    assert lookup("notebook_b", "Thing") is b


def test_redefining_a_class_replaces_its_entry():
    first = register(make_class("__main__", "MyStep"))
    second = register(make_class("__main__", "MyStep"))
    assert first is not second
    assert lookup("__main__", "MyStep") is second


def test_pymc_keys_cant_be_replaced():
    impostor = make_class("pymc.tuning.schedule", "Iterations")
    with pytest.raises(ValueError, match="already registered by PyMC"):
        register(impostor)
    assert lookup("pymc.tuning.schedule", "Iterations") is Iterations
    # Registering the same class again is fine
    assert register(Iterations) is Iterations


def test_pymc_classes_defined_in_functions_can_be_replaced():
    register(make_class("pymc.something", "factory.<locals>.Made"))
    replacement = register(make_class("pymc.something", "factory.<locals>.Made"))
    assert lookup("pymc.something", "factory.<locals>.Made") is replacement


def test_registry_name_overrides_qualname_and_is_not_inherited():
    named = register(make_class("plugin_mod", "Impl", registry_name="fancy"))
    assert registry_key(named) == ("plugin_mod", "fancy")
    assert lookup("plugin_mod", "fancy") is named
    child = make_class("plugin_mod", "Child", base=named)
    assert registry_key(child) == ("plugin_mod", "Child")


def test_subclasses_of_contracts_register_themselves():
    class LocalParams(Param):
        scale: ParamField[float]

    assert lookup(*registry_key(LocalParams)) is LocalParams


def test_lookup_errors():
    with pytest.raises(LookupError, match="Import 'nowhere'"):
        lookup("nowhere", "Nothing")
    with pytest.raises(TypeError, match="not a StopCondition"):
        lookup("pymc.tuning.schedule", "PhaseProgress", base=StopCondition)
    assert lookup("pymc.tuning.schedule", "Iterations", base=StopCondition) is Iterations


def test_moved_modules(monkeypatch):
    monkeypatch.setitem(MOVED_MODULES, "pymc.old_home", "pymc.tuning.schedule")
    assert lookup("pymc.old_home", "Iterations") is Iterations
