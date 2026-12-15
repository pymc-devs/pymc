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
import importlib
import pickle

from unittest import mock

import pytest

import pymc as pm

OLD_TO_LEGACY = {
    f"pymc.step_methods.{name}": f"pymc.step_methods.legacy.{name}"
    for name in (
        "arraystep",
        "compound",
        "metropolis",
        "slicer",
        "state",
        "step_sizes",
        "hmc",
        "hmc.base_hmc",
        "hmc.hmc",
        "hmc.integration",
        "hmc.nuts",
        "hmc.quadpotential",
    )
}


@pytest.mark.parametrize(("old", "legacy"), OLD_TO_LEGACY.items())
def test_old_path_is_the_legacy_module(old, legacy):
    assert importlib.import_module(old) is importlib.import_module(legacy)


def test_old_paths_are_attributes_of_the_package():
    assert pm.step_methods.metropolis.Metropolis is pm.Metropolis
    assert pm.step_methods.hmc.nuts.NUTS is pm.NUTS
    assert pm.step_methods.hmc.quadpotential is importlib.import_module(
        "pymc.step_methods.legacy.hmc.quadpotential"
    )


def test_private_names_through_old_path():
    from pymc.step_methods.metropolis import tune

    assert tune is importlib.import_module("pymc.step_methods.legacy.metropolis").tune


def test_patching_old_path_patches_legacy_module():
    legacy = importlib.import_module("pymc.step_methods.legacy.metropolis")
    with mock.patch("pymc.step_methods.metropolis.tune") as patched:
        assert legacy.tune is patched
    assert legacy.tune is not patched


def test_pickles_with_old_class_paths_load():
    # A protocol 0 pickle of the class, as written before the move
    old_pickle = b"cpymc.step_methods.metropolis\nMetropolis\n."
    assert pickle.loads(old_pickle) is pm.Metropolis
    old_pickle = b"cpymc.step_methods.hmc.quadpotential\nQuadPotentialDiagAdapt\n."
    assert pickle.loads(old_pickle) is pm.step_methods.hmc.quadpotential.QuadPotentialDiagAdapt
