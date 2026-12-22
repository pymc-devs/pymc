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

"""Step methods.

Today's step methods live in :mod:`pymc.step_methods.legacy`, and the v7 steps in
:mod:`pymc.step_methods.v7`. The old module paths, such as ``pymc.step_methods.metropolis``,
are the legacy module objects themselves, so imports, ``mock.patch`` targets and pickled class
paths keep working.
"""

# The old module paths, imported so that attribute access such as
# ``pm.step_methods.hmc.quadpotential`` keeps working.
from pymc.step_methods import (
    arraystep,
    compound,
    hmc,
    metropolis,
    slicer,
    state,
    step_sizes,
)
from pymc.step_methods.legacy.compound import BlockedStep, CompoundStep
from pymc.step_methods.legacy.hmc import NUTS, HamiltonianMC
from pymc.step_methods.legacy.metropolis import (
    BinaryGibbsMetropolis,
    BinaryMetropolis,
    CategoricalGibbsMetropolis,
    CauchyProposal,
    DEMetropolis,
    DEMetropolisZ,
    LaplaceProposal,
    Metropolis,
    MultivariateNormalProposal,
    NormalProposal,
    PoissonProposal,
    UniformProposal,
)
from pymc.step_methods.legacy.slicer import Slice

# Other step methods can be added by appending to this list
STEP_METHODS: list[type[BlockedStep]] = [
    NUTS,
    HamiltonianMC,
    Metropolis,
    BinaryMetropolis,
    BinaryGibbsMetropolis,
    Slice,
    CategoricalGibbsMetropolis,
]

# Names intentionally excluded from the root pymc namespace: BlockedStep (base
# class), CompoundStep (internal combinator), STEP_METHODS (internal registry),
# and the *Proposal classes (Metropolis implementation detail). They remain
# accessible via pymc.step_methods.<name>.
__all__ = (
    "NUTS",
    "BinaryGibbsMetropolis",
    "BinaryMetropolis",
    "CategoricalGibbsMetropolis",
    "DEMetropolis",
    "DEMetropolisZ",
    "HamiltonianMC",
    "Metropolis",
    "Slice",
)
