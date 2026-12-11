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

import io
import typing
import urllib.request

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from typing import Any, Union, cast

import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
import xarray as xr

from pytensor.compile.builders import OpFromGraph
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Constant, Variable
from pytensor.raise_op import Assert
from pytensor.tensor.random.basic import IntegersRV
from pytensor.tensor.variable import TensorConstant, TensorVariable

from pymc.exceptions import ShapeError
from pymc.pytensorf import convert_data, rvs_in_graph
from pymc.vartypes import isgenerator

if typing.TYPE_CHECKING:
    from pymc.model.core import BaseModel

__all__ = [
    "Data",
    "ImputedData",
    "Minibatch",
    "get_data",
    "impute_nan",
]
BASE_URL = "https://raw.githubusercontent.com/pymc-devs/pymc-examples/main/examples/data/{filename}"


def get_data(filename):
    """Return a BytesIO object for a package data file.

    Parameters
    ----------
    filename: str
        file to load

    Returns
    -------
    BytesIO of the data
    """
    with urllib.request.urlopen(BASE_URL.format(filename=filename)) as handle:
        content = handle.read()
    return io.BytesIO(content)


class GenTensorVariable(TensorVariable):
    def __init__(self, op, type, name=None):
        super().__init__(type=type, owner=None, name=name)
        self.op = op

    def set_gen(self, gen):
        self.op.set_gen(gen)

    def set_default(self, value):
        self.op.set_default(value)

    def clone(self):
        cp = self.__class__(self.op, self.type, self.name)
        cp.tag = copy(self.tag)
        return cp


class MinibatchIndexRV(IntegersRV):
    _print_name = ("minibatch_index", r"\operatorname{minibatch\_index}")


minibatch_index = MinibatchIndexRV()


class MinibatchOp(OpFromGraph):
    """Encapsulate Minibatch random draws in an opaque OFG."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, inline=True)

    def __str__(self):
        return "Minibatch"


@dataclass(frozen=True)
class ImputedData:
    """Container marking observed data for explicit missing-value imputation."""

    data: Any
    mask: Any | None = None

    @property
    def shape(self):
        return np.shape(self.data) if not hasattr(self.data, "shape") else self.data.shape


def impute_nan(data, *, mask=None) -> ImputedData:
    """Mark observed data for explicit missing-value imputation.

    Parameters
    ----------
    data : array_like, xarray.DataArray, numpy.ma.MaskedArray, or Data variable
        Observed data array or ``Data`` / ``pymc.dims.Data`` container.
    mask : array_like or Data variable of bool, optional
        Boolean mask where ``True`` indicates missing (unobserved) entries and
        ``False`` indicates observed entries. If ``None``, missingness is inferred
        from ``NaN`` / null entries or ``MaskedArray.mask`` on static data.
        Providing an explicit boolean ``mask`` is required when dynamically
        controlling missingness on ``Data`` containers or when keeping integer
        dtypes on discrete distributions without ``NaN`` upcasting.

    Returns
    -------
    ImputedData
        Explicit imputation wrapper recognized by ``observed=...`` and
        :func:`pymc.observe`.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        import xarray as xr
        import pymc as pm
        import pymc.dims as pmd

        Y = xr.DataArray([[1.0, 2.0], [np.nan, 3.0]], dims=("a", "b"))
        with pm.Model(coords={"a": [0, 1], "b": [0, 1]}) as m:
            a = pmd.Normal("a", 0, 1, dims="a")
            pmd.Normal("obs", a, 1.0, observed=pm.impute_nan(Y), dims=("a", "b"))
    """
    if isinstance(data, ImputedData):
        if mask is None:
            return data
        return ImputedData(data=data.data, mask=mask)
    return ImputedData(data=data, mask=mask)


def _assert_no_missing_observed(observed, *, name: str | None = None) -> None:
    """Raise ValueError if observed data contains missing values without explicit imputation."""
    has_missing = False
    if isinstance(observed, xr.DataArray):
        has_missing = bool(observed.isnull().any())
    elif isinstance(observed, np.ma.MaskedArray):
        has_missing = bool(np.ma.is_masked(observed) and np.any(observed.mask)) or (
            np.issubdtype(observed.data.dtype, np.floating) and bool(np.isnan(observed.data).any())
        )
    elif isinstance(observed, Constant):
        if np.issubdtype(observed.data.dtype, np.floating):
            has_missing = bool(np.isnan(observed.data).any())
    elif isinstance(observed, SharedVariable):
        val = observed.get_value()
        if np.issubdtype(val.dtype, np.floating):
            has_missing = bool(np.isnan(val).any())
    elif hasattr(observed, "isnull") and hasattr(observed, "to_numpy"):
        nulls = observed.isnull()
        has_missing = bool(nulls.to_numpy().any() if hasattr(nulls, "to_numpy") else np.any(nulls))
    elif not isinstance(observed, Variable):
        arr = np.asarray(observed)
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
            has_missing = bool(np.isnan(arr).any())

    if has_missing:
        var_label = f"`{name}`" if name else "this variable"
        raise ValueError(
            f"Observed data for {var_label} contains missing (NaN/masked) values. "
            "Wrap the observed data with `pm.impute_nan(observed)` or pass "
            "`impute_missing=True` / `missing_masks=...` to `pm.observe(...)`."
        )


def is_valid_observed(v) -> bool:
    if isinstance(v, ImputedData):
        return is_valid_observed(v.data) and (v.mask is None or is_valid_observed(v.mask))

    if not isinstance(v, Variable):
        # Non-symbolic constant
        return True

    if v.owner is None:
        # Symbolic root variable (constant or not)
        return True

    return (
        not rvs_in_graph(v)
        # Or Minibatch
        or (
            isinstance(v.owner.op, MinibatchOp)
            and all(is_valid_observed(inp) for inp in v.owner.inputs)
        )
    )


def Minibatch(variable: TensorVariable, *variables: TensorVariable, batch_size: int):
    """Get random slices from variables from the leading dimension.

    Parameters
    ----------
    variable: TensorVariable
    variables: TensorVariable
    batch_size: int

    Examples
    --------
    >>> data1 = np.random.randn(100, 10)
    >>> data2 = np.random.randn(100, 20)
    >>> mdata1, mdata2 = Minibatch(data1, data2, batch_size=10)
    """
    if not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")

    tensors = tuple(map(pt.as_tensor, (variable, *variables)))
    for i, v in enumerate(tensors):
        if not is_valid_observed(v):
            raise ValueError(
                f"{i}: {v} is not valid for Minibatch, only non-random variables are allowed"
            )

    upper = tensors[0].shape[0]
    if len(tensors) > 1:
        upper = Assert(
            "All variables shape[0] in Minibatch should be equal, check your Minibatch(data1, data2, ...) code"
        )(upper, pt.all([pt.eq(upper, other_tensor.shape[0]) for other_tensor in tensors[1:]]))

    rng = pt.random.shared_rng(seed=None)
    rng_update, mb_indices = minibatch_index(
        0, upper, size=batch_size, rng=rng, return_next_rng=True
    )
    mb_tensors = [tensor[mb_indices] for tensor in tensors]

    # Wrap graph in OFG so it's easily identifiable and not rewritten accidentally
    *mb_tensors, _ = MinibatchOp([*tensors, rng], [*mb_tensors, rng_update])(*tensors, rng)  # type: ignore[misc]
    for i, r in enumerate(mb_tensors[:-1]):
        r.name = f"minibatch.{i}"

    return mb_tensors if len(variables) else mb_tensors[0]


def determine_coords(
    model,
    value: pd.DataFrame | pd.Series | xr.DataArray,
    dims: Sequence[str] | None = None,
    coords: dict[str, Sequence | np.ndarray] | None = None,
) -> tuple[dict[str, Sequence | np.ndarray], Sequence[str] | Sequence[None]]:
    """Determine coordinate values from data or the model (via ``dims``)."""
    if coords is None:
        coords = {}

    dim_name = None
    # If value is a df or a series, we interpret the index as coords:
    if hasattr(value, "index"):
        if dims is not None:
            dim_name = dims[0]
        if dim_name is None and value.index.name is not None:
            dim_name = value.index.name
        if dim_name is not None:
            coords[dim_name] = value.index

    # If value is a df, we also interpret the columns as coords:
    if hasattr(value, "columns"):
        if dims is not None:
            dim_name = dims[1]
        if dim_name is None and value.columns.name is not None:
            dim_name = value.columns.name
        if dim_name is not None:
            coords[dim_name] = value.columns

    if isinstance(value, xr.DataArray):
        if dims is not None:
            for dim in dims:
                dim_name = dim
                # str is applied because dim entries may be None
                coords[str(dim_name)] = cast(xr.DataArray, value[dim]).to_numpy()

    if isinstance(value, np.ndarray) and dims is not None:
        if len(dims) != value.ndim:
            raise ShapeError(
                "Invalid data shape. The rank of the dataset must match the length of `dims`.",
                actual=value.shape,
                expected=value.ndim,
            )
        for size, dim in zip(value.shape, dims):
            coord = model.coords.get(dim, None)
            if coord is None and dim is not None:
                coords[dim] = range(size)

    if dims is None:
        # TODO: Also determine dim names from the index
        new_dims: Sequence[str] | Sequence[None] = [None] * np.ndim(value)
    else:
        new_dims = dims
    return coords, new_dims


def Data(
    name: str,
    value,
    *,
    dims: Sequence[str] | None = None,
    coords: dict[str, Sequence | np.ndarray] | None = None,
    infer_dims_and_coords=False,
    model: Union["BaseModel", None] = None,
    **kwargs,
) -> SharedVariable | TensorConstant:
    """Create a data container that registers a data variable with the model.

    Depending on the ``mutable`` setting (default: True), the variable
    is registered as a :class:`~pytensor.compile.sharedvalue.SharedVariable`,
    enabling it to be altered in value and shape, but NOT in dimensionality using
    :func:`pymc.set_data`.

    To set the value of the data container variable, check out
    :meth:`pymc.Model.set_data`.

    When making predictions or doing posterior predictive sampling, the shape of the
    registered data variable will most likely need to be changed.  If you encounter an
    PyTensor shape mismatch error, refer to the documentation for
    :meth:`pymc.model.set_data`.

    For more information, read the notebook :ref:`nb:data_container`.

    Parameters
    ----------
    name : str
        The name for this variable.
    value : array_like or pandas.Series, pandas.Dataframe
        A value to associate with this variable.
    dims : str, tuple of str or tuple of None, optional
        Dimension names of the random variables (as opposed to the shapes of these
        random variables). Use this when ``value`` is a pandas Series or DataFrame. The
        ``dims`` will then be the name of the Series / DataFrame's columns. See ArviZ
        documentation for more information about dimensions and coordinates:
        :doc:`arviz_base:tutorial/WorkingWithDataTree`.
        If this parameter is not specified, the random variables will not have dimension
        names.
    coords : dict, optional
        Coordinate values to set for new dimensions introduced by this ``Data`` variable.
    infer_dims_and_coords : bool, default=False
        If True, the ``Data`` container will try to infer what the coordinates
        and dimension names should be if there is an index in ``value``.
    model : Model, optional
        Model in which to register the container. Defaults to the current context.
    **kwargs : dict, optional
        Extra arguments passed to :func:`pytensor.shared`, including ``shape``.

    Notes
    -----
    By default, the lengths of a data container's dimensions are not statically
    fixed. A dimension whose current length happens to be 1 cannot broadcast
    against a longer dimension unless its static shape is also 1. To allow this:

    * Pass ``shape=(1, None)`` for a matrix whose first dimension should broadcast.
      The second dimension can still be resized with :func:`pymc.set_data`, while
      the first must keep length 1.
    * Leave the dimension out of ``value`` and add it afterwards, e.g. ``x[None]``.
    * Apply ``pt.specify_shape(x, (1, None))`` to the container downstream.

    Examples
    --------
    >>> import pymc as pm
    >>> import numpy as np
    >>> # We generate 10 datasets
    >>> true_mu = [np.random.randn() for _ in range(10)]
    >>> observed_data = [mu + np.random.randn(20) for mu in true_mu]

    >>> with pm.Model() as model:
    ...     data = pm.Data("data", observed_data[0])
    ...     mu = pm.Normal("mu", 0, 10)
    ...     pm.Normal("y", mu=mu, sigma=1, observed=data)

    >>> # Generate one trace for each dataset
    >>> idatas = []
    >>> for data_vals in observed_data:
    ...     with model:
    ...         # Switch out the observed dataset
    ...         model.set_data("data", data_vals)
    ...         idatas.append(pm.sample())
    """
    from pymc.model.core import Model, modelcontext

    if coords is None:
        coords = {}

    if isinstance(value, list):
        value = np.array(value)

    # Add data container to the named variables of the model.
    try:
        model = modelcontext(model)
    except TypeError:
        raise TypeError(
            "No model on context stack, which is needed to instantiate a data container. "
            "Add variable inside a 'with model:' block."
        )
    if not isinstance(model, Model):
        raise TypeError(f"Cannot add new data to an immutable {type(model).__name__}.")
    name = model.name_for(name)

    # Transform `value` it to something digestible for PyTensor.
    if isgenerator(value):
        raise NotImplementedError(
            "Generator type data is no longer supported with pm.Data.",
            # It messes up InferenceData and can't be the input to a SharedVariable.
        )
    else:
        arr = convert_data(value)

    if isinstance(arr, np.ma.MaskedArray):
        raise NotImplementedError(
            "Masked arrays or arrays with `nan` entries are not supported. "
            "Pass them directly to `observed` if you want to trigger auto-imputation"
        )

    x = pytensor.shared(arr, name, **kwargs)

    if isinstance(dims, str):
        dims = (dims,)
    if not (dims is None or len(dims) == x.ndim):
        raise ShapeError(
            "Length of `dims` must match the dimensions of the dataset.",
            actual=len(dims),
            expected=x.ndim,
        )

    new_dims: Sequence[str] | Sequence[None] | None
    if infer_dims_and_coords:
        coords, new_dims = determine_coords(model, value, dims)
    else:
        new_dims = dims

    if new_dims:
        xshape = x.shape
        # Register new dimension lengths
        for d, dname in enumerate(new_dims):
            if dname not in model.dim_lengths and dname is not None:
                model.add_coord(
                    name=dname,
                    # Note: Coordinate values can't be taken from
                    # the value, because it could be N-dimensional.
                    values=coords.get(dname, None),
                    length=xshape[d],
                )

    model.register_data_var(x, dims=new_dims)

    return x
