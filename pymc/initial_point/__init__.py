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

"""Initial points: where each chain starts.

The functions that compute a model's initial point live in :mod:`pymc.initial_point.points` and
are re-exported here, so ``from pymc.initial_point import make_initial_point_fn`` keeps working.
The initialization contracts (``InitStrategy`` and the pipeline built from it) are in
:mod:`pymc.initial_point.base`; strategies that implement them go in this subpackage.

The contracts are not re-exported here. ``pymc.model.core`` imports this package, and the
contracts import ``Covariance`` from ``pymc.step_methods``, whose ``__init__`` imports the step
methods and, through them, ``pymc.model.core``: loading the contracts from here would make that a
cycle.
"""

from pymc.initial_point.points import (
    InitialPoint,
    PointType,
    StartDict,
    convert_str_to_rv_dict,
    initial_point_basic_query,
    initial_point_op,
    initial_point_rewrites_db,
    make_initial_point_expression,
    make_initial_point_fn,
    make_initial_point_fns_per_chain,
    non_support_point_ancestors,
)

__all__ = [
    "InitialPoint",
    "PointType",
    "StartDict",
    "convert_str_to_rv_dict",
    "initial_point_basic_query",
    "initial_point_op",
    "initial_point_rewrites_db",
    "make_initial_point_expression",
    "make_initial_point_fn",
    "make_initial_point_fns_per_chain",
    "non_support_point_ancestors",
]
