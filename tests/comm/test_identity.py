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
import numpy as np
import pytest

from pymc.comm import IDENTITY, Comm, IdentityComm


def test_identity_comm():
    assert isinstance(IDENTITY, IdentityComm) and isinstance(IDENTITY, Comm)
    assert (IDENTITY.rank, IDENTITY.size) == (0, 1)
    x = np.arange(3.0)
    for op in ("sum", "max", "min"):
        np.testing.assert_array_equal(IDENTITY.allreduce(x, op), x)
    np.testing.assert_array_equal(IDENTITY.allgather(x), x)
    with pytest.raises(ValueError, match="Unknown reduction"):
        IDENTITY.allreduce(x, "prod")
