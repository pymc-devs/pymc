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

"""Old path of :mod:`pymc.step_methods.legacy.hmc`; it is the same module object.

The submodules are aliased first, so that ``import pymc.step_methods.hmc.nuts`` finds the
legacy module instead of loading a second copy of it from the legacy package's path.
"""

import importlib
import sys

from pymc.step_methods.legacy import hmc as _module
from pymc.step_methods.legacy.hmc import *

for _name in ("base_hmc", "hmc", "integration", "nuts", "quadpotential"):
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(f"{_module.__name__}.{_name}")

sys.modules[__name__] = _module
