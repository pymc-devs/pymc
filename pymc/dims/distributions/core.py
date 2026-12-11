#   Copyright 2025 - present The PyMC Developers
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
from collections.abc import Callable, Mapping, Sequence
from itertools import chain
from typing import Any, cast

import numpy as np
import pytensor.tensor as pt
import xarray as xr

from pytensor.compile import SharedVariable
from pytensor.compile.builders import OpFromGraph
from pytensor.graph import node_rewriter, rewrite_graph
from pytensor.graph.basic import Constant, Variable
from pytensor.graph.replace import clone_replace, graph_replace
from pytensor.graph.rewriting.basic import in2out
from pytensor.graph.traversal import ancestors
from pytensor.tensor import TensorVariable, as_tensor
from pytensor.tensor import expand_dims as pt_expand_dims
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.random.basic import MultinomialRV
from pytensor.tensor.random.op import RandomVariable, RNGConsumerOp
from pytensor.tensor.random.type import RandomType
from pytensor.tensor.rewriting.ofg import inline_ofg_node
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.basic import TensorFromXTensor, XTensorFromTensor, xtensor_from_tensor
from pytensor.xtensor.random import shared_rng
from pytensor.xtensor.shape import Transpose
from pytensor.xtensor.type import XTensorConstant, XTensorVariable
from pytensor.xtensor.vectorization import XRV

from pymc import SymbolicRandomVariable, modelcontext
from pymc.data import ImputedData, _assert_no_missing_observed
from pymc.dims.distributions.transforms import (
    CircularTransform,
    DimTransform,
    IntervalTransform,
    LogOddsTransform,
    LogTransform,
    log_odds_transform,
    log_transform,
)
from pymc.distributions import transforms as tensor_transforms
from pymc.distributions.distribution import (
    PartialObservedRV,
    _support_point,
    create_partial_observed_rv,
    support_point,
)
from pymc.distributions.multivariate import SimplexContinuous, ZeroSumNormalRV
from pymc.distributions.shape_utils import DimsWithEllipsis, convert_dims_with_ellipsis
from pymc.logprob.abstract import MeasurableOp, _icdf, _logccdf, _logcdf, _logprob
from pymc.logprob.rewriting import logprob_rewrites_db, measurable_ir_rewrites_db
from pymc.logprob.tensor import MeasurableDimShuffle
from pymc.logprob.utils import filter_measurable_variables
from pymc.model.core import Deterministic as RegularDeterministic
from pymc.model.core import _unwrap_model_named
from pymc.pytensorf import NotConstantValueError, constant_fold
from pymc.util import UNSET


class DimSymbolicRandomVariable(MeasurableOp, RNGConsumerOp, OpFromGraph):
    """Base class for dims distributions defined by an inner xtensor graph.

    The xtensor counterpart of :class:`~pymc.distributions.distribution.SymbolicRandomVariable`,
    for dims distributions that need an Op to dispatch logp/logcdf/support_point
    on, such as CustomDist and factory distributions like Censored or Truncated.

    It operates on XTensorVariables with named dims. Like a RandomVariable, the
    Op has a single RNG input (the last input) and its outputs are the random
    variable and the final RNG state. The inner graph must pipe the RNG through
    its random operations, or pass it through unchanged if it has none.

    The Op is inlined away wherever the demarcation is not needed: at compile
    time (``is_inline``) and during logprob inference when the logp is derived
    automatically from the inner graph (``inline_logprob``).
    """

    inline_logprob = False
    rv_op: Callable | None = None
    """Constructor of the variable, with signature (*params, extra_dims, rng),
    that returns (next_rng, rv) like the pytensor XRV constructors.

    Like in SymbolicRandomVariable, it is defined on the Op subclass: as a
    classmethod, or as a staticmethod closure on dynamically created subclasses
    when it requires build-time state (as in CustomDist).
    """

    def __init__(self, *args, extra_dims: Sequence[str] = (), **kwargs):
        # The inputs must be (*params, *extra_dim_lengths, rng)
        self.extra_dims = tuple(extra_dims)
        kwargs.setdefault("inline", True)
        kwargs.setdefault("on_unused_input", "ignore")
        super().__init__(*args, **kwargs)
        rng_inputs = [inp for inp in self.inner_inputs if isinstance(inp.type, RandomType)]
        if len(rng_inputs) != 1 or self.inner_inputs[-1] is not rng_inputs[0]:
            raise ValueError(f"{type(self).__name__} requires a single RNG as the last input")
        if len(self.inner_outputs) != 2 or not isinstance(self.inner_outputs[-1].type, RandomType):
            raise ValueError(f"{type(self).__name__} requires (rv, next_rng) as outputs")

    @property
    def n_params(self) -> int:
        return len(self.inner_inputs) - len(self.extra_dims) - 1

    def update(self, node) -> dict[Variable, Variable]:
        [rng_input] = [inp for inp in node.inputs if isinstance(inp.type, RandomType)]
        return {rng_input: node.outputs[1]}

    def rebuild_with_extra_dims(self, node, extra_dims: dict[str, Any]) -> XTensorVariable:
        """Recreate the variable of this node with additional extra batch dims.

        Used by `expand_dist_dims` when factory distributions need to add dims
        to their components. A fresh RNG is used, so the new and old variables
        are not correlated.
        """
        if self.rv_op is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not define rv_op and cannot be rebuilt"
            )
        n_params = self.n_params
        params = node.inputs[:n_params]
        old_extra_dims = dict(
            zip(self.extra_dims, node.inputs[n_params : n_params + len(self.extra_dims)])
        )
        _next_rng, rv = self.rv_op(*params, extra_dims={**extra_dims, **old_extra_dims})
        return rv


@node_rewriter([DimSymbolicRandomVariable])
def inline_dim_symbolic_rv(fgraph, node):
    """Expand a DimSymbolicRandomVariable when obtaining the logp graph if `inline_logprob` is True."""
    if not node.op.inline_logprob:
        return None
    return inline_ofg_node(node)


# Registered before pre-canonicalization, like inline_SymbolicRandomVariable
logprob_rewrites_db.register(
    "inline_DimSymbolicRandomVariable",
    in2out(inline_dim_symbolic_rv),
    "basic",
    position=-20,
)


@_support_point.register(DimShuffle)
def dimshuffle_support_point(ds_op, _, rv):
    # We implement support point for DimShuffle because
    # DimDistribution can register a transposed version of a variable.

    return ds_op(support_point(rv))


@_support_point.register(XTensorFromTensor)
def xtensor_from_tensor_support_point(xtensor_op, _, rv):
    # We remove the xtensor_from_tensor operation, so initial_point doesn't have to do a further lowering
    return xtensor_op(support_point(rv))


class MeasurableXTensorFromTensor(MeasurableOp, XTensorFromTensor):
    __props__ = ("dims", "core_dims")  # type: ignore[assignment]

    def __init__(self, dims, core_dims):
        super().__init__(dims=dims)
        self.core_dims = tuple(core_dims) if core_dims is not None else None


@node_rewriter([XTensorFromTensor])
def find_measurable_xtensor_from_tensor(fgraph, node) -> list[XTensorVariable] | None:
    if isinstance(node.op, MeasurableXTensorFromTensor):
        return None

    xs = filter_measurable_variables(node.inputs)

    if not xs:
        # Check if we have a transposition instead
        # The rewrite that introduces measurable tranpsoses refuses to apply to multivariate RVs
        # So we have a chance of inferring the core dims!
        [ds] = node.inputs
        ds_node = ds.owner
        if not (
            ds_node is not None
            and isinstance(ds_node.op, DimShuffle)
            and ds_node.op.is_transpose
            and filter_measurable_variables(ds_node.inputs)
        ):
            return None
        [x] = ds_node.inputs
        if not (
            x.owner is not None and isinstance(x.owner.op, RandomVariable | SymbolicRandomVariable)
        ):
            return None

        measurable_x = MeasurableDimShuffle(**ds_node.op._props_dict())(x)  # type: ignore[attr-defined]

        ndim_supp = x.owner.op.ndim_supp
        if ndim_supp:
            inverse_transpose = np.argsort(ds_node.op.shuffle)
            dims = node.op.dims
            dims_before_transpose = tuple(dims[i] for i in inverse_transpose)
            core_dims = dims_before_transpose[-ndim_supp:]
        else:
            core_dims = ()

        new_out = MeasurableXTensorFromTensor(dims=node.op.dims, core_dims=core_dims)(measurable_x)
    else:
        # If this happens we know there's no measurable transpose in between and we can
        # safely infer the core_dims positionally when the inner logp is returned
        new_out = MeasurableXTensorFromTensor(dims=node.op.dims, core_dims=None)(*node.inputs)
    return [cast(XTensorVariable, new_out)]


def _to_tensor(op: MeasurableXTensorFromTensor, value: XTensorVariable) -> TensorVariable:
    # Align dims that are shared between value and op to the right
    value_dims_set = set(value.dims)
    shared_dims = [dim for dim in op.dims if dim in value_dims_set]
    value = value.transpose(..., *shared_dims)
    # Add dummy broadcastable dimensions for dimensions present in the op but missing in the value
    n_value_unique_dims = len(value_dims_set) - len(shared_dims)
    missing_axis = [
        i for i, dim in enumerate(op.dims, start=n_value_unique_dims) if dim not in value_dims_set
    ]
    return pt_expand_dims(value.values, axis=missing_axis)


def _to_xtensor(
    op: MeasurableXTensorFromTensor, value: XTensorVariable, var: TensorVariable
) -> XTensorVariable:
    extra_value_dims = [dim for dim in value.dims if dim not in op.dims]
    # Dims that are unique to the value and not present in the op, are placed on the left by _align_value_dims
    all_dims = (*extra_value_dims, *op.dims)
    # core_dims are not present in the generated variable, exclude them
    if op.core_dims is None:
        # The core_dims of the inner rv are on the right
        var_dims = all_dims[: var.ndim]
    else:
        # We inferred where the core_dims are!
        var_dims = tuple(d for d in all_dims if d not in op.core_dims)
    return xtensor_from_tensor(var, dims=var_dims)


@_logprob.register(MeasurableXTensorFromTensor)
def measurable_xtensor_from_tensor_logprob(op, values, rv, **kwargs):
    tensor_values = tuple(_to_tensor(op, v) for v in values)
    rv_logps_tensor = _logprob(rv.owner.op, tensor_values, *rv.owner.inputs, **kwargs)
    if not isinstance(rv_logps_tensor, tuple | list):
        rv_logps_tensor = (rv_logps_tensor,)
    rv_logps = tuple(
        _to_xtensor(op, value, rv_logp)
        for value, rv_logp in zip(values, rv_logps_tensor, strict=True)
    )
    return rv_logps[0] if len(rv_logps) == 1 else rv_logps


@_logcdf.register(MeasurableXTensorFromTensor)
def measurable_xtensor_from_tensor_logcdf(op, value, rv):
    tensor_value = _to_tensor(op, value)
    rv_logcdf = _logcdf(rv.owner.op, tensor_value, *rv.owner.inputs)
    return _to_xtensor(op, value, rv_logcdf)


@_logccdf.register(MeasurableXTensorFromTensor)
def measurable_xtensor_from_tensor_logccdf(op, value, rv):
    tensor_value = _to_tensor(op, value)
    rv_logcdf = _logccdf(rv.owner.op, tensor_value, *rv.owner.inputs)
    return _to_xtensor(op, value, rv_logcdf)


@_icdf.register(MeasurableXTensorFromTensor)
def measurable_xtensor_from_tensor_icdf(op, value, rv):
    tensor_value = _to_tensor(op, value)
    icdf = _icdf(rv.owner.op, tensor_value, *rv.owner.inputs)
    return _to_xtensor(op, value, icdf)


measurable_ir_rewrites_db.register(
    "measurable_xtensor_from_tensor", find_measurable_xtensor_from_tensor, "basic", "xtensor"
)


class MeasurableTensorFromXTensor(MeasurableOp, TensorFromXTensor):
    """Bridge that lets tensor-level measurable machinery see through the type boundary.

    Needed when a measurable xtensor variable (e.g. a DimSymbolicRandomVariable
    that is not inlined) is consumed by lowered tensor operations, like the clip
    of a Censored distribution.
    """

    # Some logprob implementations use the name of the base RV Op
    name = None


@node_rewriter([TensorFromXTensor])
def find_measurable_tensor_from_xtensor(fgraph, node) -> list[TensorVariable] | None:
    if isinstance(node.op, MeasurableTensorFromXTensor):
        return None
    if not filter_measurable_variables(node.inputs):
        return None
    return [cast(TensorVariable, MeasurableTensorFromXTensor()(*node.inputs))]


def _lower_logp_term(term, x_dims: tuple[str, ...]) -> TensorVariable:
    # Order the xtensor logp term by the positional layout of the value
    if isinstance(term, XTensorVariable):
        term = term.transpose(*(dim for dim in x_dims if dim in term.type.dims)).values
    return term


@_logprob.register(MeasurableTensorFromXTensor)
def measurable_tensor_from_xtensor_logprob(op, values, x, **kwargs):
    [value] = values
    value_xt = xtensor_from_tensor(value, dims=x.type.dims)
    logp = _logprob(x.owner.op, (value_xt,), *x.owner.inputs, **kwargs)
    if isinstance(logp, tuple | list):
        [logp] = logp
    return _lower_logp_term(logp, x.type.dims)


@_logcdf.register(MeasurableTensorFromXTensor)
def measurable_tensor_from_xtensor_logcdf(op, value, x, **kwargs):
    value_xt = xtensor_from_tensor(value, dims=x.type.dims)
    logcdf = _logcdf(x.owner.op, value_xt, *x.owner.inputs, **kwargs)
    return _lower_logp_term(logcdf, x.type.dims)


@_logccdf.register(MeasurableTensorFromXTensor)
def measurable_tensor_from_xtensor_logccdf(op, value, x, **kwargs):
    value_xt = xtensor_from_tensor(value, dims=x.type.dims)
    logccdf = _logccdf(x.owner.op, value_xt, *x.owner.inputs, **kwargs)
    return _lower_logp_term(logccdf, x.type.dims)


@_icdf.register(MeasurableTensorFromXTensor)
def measurable_tensor_from_xtensor_icdf(op, value, x, **kwargs):
    value_xt = xtensor_from_tensor(value, dims=x.type.dims)
    icdf = _icdf(x.owner.op, value_xt, *x.owner.inputs, **kwargs)
    return _lower_logp_term(icdf, x.type.dims)


measurable_ir_rewrites_db.register(
    "measurable_tensor_from_xtensor", find_measurable_tensor_from_xtensor, "basic", "xtensor"
)


def copy_docstring(regular_cls):
    # Copy docstring from regular distribution class to dims class
    def get_regular_docstring(dims_cls):
        if regular_cls and regular_cls.__doc__ and dims_cls.__doc__ is None:
            dims_cls.__doc__ = regular_cls.__doc__.replace("tensor_like", "xtensor_like")
        return dims_cls

    return get_regular_docstring


def _dim_transform_to_tensor_transform(dim_transform: DimTransform):
    """Map a DimTransform to an equivalent tensor Transform for flattened unobserved RVs."""
    if isinstance(dim_transform, LogTransform):
        return tensor_transforms.log
    if isinstance(dim_transform, LogOddsTransform):
        return tensor_transforms.logodds
    if isinstance(dim_transform, CircularTransform):
        return tensor_transforms.circular
    if isinstance(dim_transform, IntervalTransform):
        if dim_transform.lower.data.ndim == 0 and dim_transform.upper.data.ndim == 0:
            return tensor_transforms.Interval(
                lower=dim_transform.lower.data,
                upper=dim_transform.upper.data,
            )
    raise NotImplementedError(
        f"Transform {dim_transform} is not supported for partially observed `pymc.dims` distributions."
    )


def _lower_single_xtensor_rv(
    rv: XTensorVariable,
    *,
    shield_vars: Sequence[Variable] = (),
) -> TensorVariable:
    """Lower a single XTensorVariable RV to a TensorVariable without lowering upstream model vars."""
    shield_set = {v for v in shield_vars if v is not rv}
    stubs: dict[Variable, Variable] = {}
    for var in ancestors([rv]):
        if var is rv:
            continue
        is_model_var = var.owner is not None and var.owner.op.__class__.__name__.startswith("Model")
        if var in shield_set or is_model_var:
            stubs[var] = var.type()

    rv_stub: XTensorVariable
    if stubs:
        [cloned] = clone_replace([rv], replace=stubs, rebuild_strict=False)
        rv_stub = cast(XTensorVariable, cloned)
    else:
        rv_stub = rv

    lowered_list = cast(
        list[Variable],
        rewrite_graph([rv_stub.values], include=("lower_xtensor", "canonicalize")),
    )
    [lowered] = lowered_list
    if stubs:
        inverse_stubs = {stub: orig for orig, stub in stubs.items()}
        [lowered] = graph_replace([lowered], replace=inverse_stubs, strict=False)
    return cast(TensorVariable, lowered)


def _align_data_and_mask_to_dims(
    observed_data: Any,
    mask: Any | None,
    base_dims: tuple[str, ...],
    rv_dtype: str,
    model_dim_lengths: Mapping[str, Any],
    as_xtensor_fn: Callable[[Any], XTensorVariable],
) -> tuple[bool, np.ndarray | None, XTensorVariable | None, Any, bool]:
    """Align observed data and optional boolean mask to ``base_dims`` without casting NaNs to int."""
    obs_is_symbolic = False
    obs_raw_arr: np.ndarray | None = None
    obs_sym: XTensorVariable | None = None
    inferred_mask: np.ndarray | None = None

    if isinstance(observed_data, xr.DataArray):
        if set(observed_data.dims) != set(base_dims):
            raise ValueError(
                f"Observed DataArray dims {observed_data.dims} do not match RV dims {base_dims}."
            )
        obs_aligned = observed_data.transpose(*base_dims)
        obs_raw_arr = obs_aligned.to_numpy()
        if mask is None:
            inferred_mask = obs_aligned.isnull().to_numpy()
    elif isinstance(observed_data, np.ma.MaskedArray):
        if len(base_dims) > 0:
            raise ValueError(
                f"Variable {observed_data} must have dims associated with it.\n"
                "Wrap MaskedArray values in an `xarray.DataArray` with explicit `dims`."
            )
        obs_raw_arr = np.asarray(observed_data.data)
        if mask is None:
            inferred_mask = np.asarray(np.ma.getmaskarray(observed_data), dtype=bool)
    elif isinstance(observed_data, XTensorConstant):
        if set(observed_data.type.dims) != set(base_dims):
            raise ValueError(
                f"Observed dims {observed_data.type.dims} do not match RV dims {base_dims}."
            )
        if observed_data.type.dims != base_dims:
            perm = [observed_data.type.dims.index(d) for d in base_dims]
            obs_raw_arr = np.transpose(observed_data.data, perm)
        else:
            obs_raw_arr = observed_data.data
        if mask is None:
            inferred_mask = (
                np.isnan(obs_raw_arr)
                if np.issubdtype(obs_raw_arr.dtype, np.floating)
                else np.zeros(obs_raw_arr.shape, dtype=bool)
            )
    elif isinstance(observed_data, XTensorVariable):
        if set(observed_data.type.dims) != set(base_dims):
            raise ValueError(
                f"Observed dims {observed_data.type.dims} do not match RV dims {base_dims}."
            )
        obs_sym = (
            observed_data.transpose(*base_dims)
            if observed_data.type.dims != base_dims
            else observed_data
        )
        obs_is_symbolic = True
        if mask is None:
            unwrapped = _unwrap_model_named(observed_data)
            if isinstance(unwrapped, SharedVariable):
                val = unwrapped.get_value()
                if observed_data.type.dims != base_dims:
                    perm = [observed_data.type.dims.index(d) for d in base_dims]
                    val = np.transpose(val, perm)
                inferred_mask = (
                    np.isnan(val)
                    if np.issubdtype(val.dtype, np.floating)
                    else np.zeros(val.shape, dtype=bool)
                )
            else:
                raise ValueError(
                    "Cannot infer missing mask from symbolic observed Variable without an explicit boolean mask."
                )
    else:
        obs_xt = as_xtensor_fn(observed_data)
        if set(obs_xt.type.dims) != set(base_dims):
            raise ValueError(f"Observed dims {obs_xt.type.dims} do not match RV dims {base_dims}.")
        if isinstance(obs_xt, XTensorConstant):
            obs_raw_arr = obs_xt.data
            if obs_xt.type.dims != base_dims:
                perm = [obs_xt.type.dims.index(d) for d in base_dims]
                obs_raw_arr = np.transpose(obs_raw_arr, perm)
            if mask is None:
                inferred_mask = (
                    np.isnan(obs_raw_arr)
                    if np.issubdtype(obs_raw_arr.dtype, np.floating)
                    else np.zeros(obs_raw_arr.shape, dtype=bool)
                )
        else:
            obs_sym = obs_xt.transpose(*base_dims) if obs_xt.type.dims != base_dims else obs_xt
            obs_is_symbolic = True
            if mask is None:
                raise ValueError(
                    "Cannot infer missing mask from symbolic observed Variable without an explicit boolean mask."
                )

    if mask is None:
        return obs_is_symbolic, obs_raw_arr, obs_sym, np.asarray(inferred_mask, dtype=bool), False

    # Align and validate explicit mask
    mask_arr: np.ndarray | None = None
    mask_sym_xt: XTensorVariable | None = None
    if isinstance(mask, xr.DataArray):
        mask_dims = tuple(str(d) for d in mask.dims)
        mask_dtype = np.dtype(mask.dtype)
        is_mask_sym = False
        mask_arr = mask.to_numpy()
    elif isinstance(mask, XTensorConstant):
        mask_dims = mask.type.dims
        mask_dtype = np.dtype(mask.type.dtype)
        is_mask_sym = False
        mask_arr = mask.data
    elif isinstance(mask, XTensorVariable):
        mask_dims = mask.type.dims
        mask_dtype = np.dtype(mask.type.dtype)
        is_mask_sym = True
        mask_sym_xt = mask
    else:
        mask_xt = as_xtensor_fn(mask)
        mask_dims = mask_xt.type.dims
        mask_dtype = np.dtype(mask_xt.type.dtype)
        if isinstance(mask_xt, XTensorConstant):
            is_mask_sym = False
            mask_arr = mask_xt.data
        else:
            is_mask_sym = True
            mask_sym_xt = mask_xt

    if mask_dtype != np.dtype(bool):
        raise ValueError(f"mask must have boolean dtype, got {mask_dtype}")

    if not set(mask_dims).issubset(set(base_dims)):
        raise ValueError(f"Mask dims {mask_dims} contain dimensions not in RV dims {base_dims}.")

    aligned_mask_dims = tuple(d for d in base_dims if d in mask_dims)
    if not is_mask_sym:
        assert mask_arr is not None
        if mask_dims != aligned_mask_dims:
            perm = [mask_dims.index(d) for d in aligned_mask_dims]
            mask_arr = np.transpose(mask_arr, perm)
        if aligned_mask_dims == base_dims:
            return obs_is_symbolic, obs_raw_arr, obs_sym, np.asarray(mask_arr, dtype=bool), False
        # Broadcast constant mask across missing base_dims
        expand_axes = tuple(i for i, d in enumerate(base_dims) if d not in mask_dims)
        mask_arr_exp = np.expand_dims(mask_arr, axis=expand_axes)
        if not obs_is_symbolic:
            assert obs_raw_arr is not None
            mask_np = np.broadcast_to(mask_arr_exp, obs_raw_arr.shape).copy()
            return obs_is_symbolic, obs_raw_arr, obs_sym, mask_np, False
        # Check if model_dim_lengths are constant ints for broadcasting
        const_lengths = []
        all_const = True
        for d in base_dims:
            dl = model_dim_lengths[d]
            if isinstance(dl, int | np.integer):
                const_lengths.append(int(dl))
            elif isinstance(dl, Constant):
                const_lengths.append(int(dl.data))
            else:
                all_const = False
                break
        if all_const:
            mask_np = np.broadcast_to(mask_arr_exp, tuple(const_lengths)).copy()
            return obs_is_symbolic, obs_raw_arr, obs_sym, mask_np, False
        # Fall back to symbolic broadcast against obs_sym
        assert obs_sym is not None
        mask_sym_xt = as_xtensor(mask_arr, dims=mask_dims).broadcast_like(obs_sym)
        return obs_is_symbolic, obs_raw_arr, obs_sym, mask_sym_xt, True

    # Symbolic XTensor mask
    assert mask_sym_xt is not None
    if mask_dims != aligned_mask_dims:
        mask_sym_xt = mask_sym_xt.transpose(*aligned_mask_dims)
    if aligned_mask_dims != base_dims:
        if obs_is_symbolic:
            assert obs_sym is not None
            ref_xt = obs_sym
        else:
            assert obs_raw_arr is not None
            ref_xt = as_xtensor(np.empty_like(obs_raw_arr, dtype=rv_dtype), dims=base_dims)
        mask_sym_xt = mask_sym_xt.broadcast_like(ref_xt)
    else:
        mask_sym_xt = mask_sym_xt.transpose(*base_dims)
    return obs_is_symbolic, obs_raw_arr, obs_sym, mask_sym_xt, True


def prepare_partial_observed_xtensor_rv(
    rv: XTensorVariable,
    observed_data: Any,
    mask: Any | None,
    *,
    model_dim_lengths: Mapping[str, Any],
    shield_vars: Sequence[Variable] = (),
    as_xtensor_fn: Callable[[Any], XTensorVariable] | None = None,
):
    """Split an XTensorVariable RV into observed, unobserved, and rejoined XTensor components."""
    if as_xtensor_fn is None:
        as_xtensor_fn = DimDistribution._as_xtensor

    rv_dims = rv.type.dims
    base_rv = rv
    while base_rv.owner is not None and isinstance(base_rv.owner.op, Transpose):
        base_rv = cast(XTensorVariable, base_rv.owner.inputs[0])
    base_dims = base_rv.type.dims

    obs_is_symbolic, obs_raw_arr, obs_sym, mask_aligned, mask_is_symbolic = (
        _align_data_and_mask_to_dims(
            observed_data,
            mask,
            base_dims,
            rv.type.dtype,
            model_dim_lengths,
            as_xtensor_fn,
        )
    )

    if not mask_is_symbolic and not np.any(mask_aligned):
        if obs_is_symbolic:
            assert obs_sym is not None
            if obs_sym.type.dtype != rv.type.dtype:
                obs_sym = obs_sym.astype(rv.type.dtype)
            clean_xt = obs_sym.transpose(*rv_dims) if obs_sym.type.dims != rv_dims else obs_sym
        else:
            assert obs_raw_arr is not None
            clean_xt = as_xtensor(obs_raw_arr.astype(rv.type.dtype), dims=base_dims)
            if clean_xt.type.dims != rv_dims:
                clean_xt = clean_xt.transpose(*rv_dims)
        return False, clean_xt, None

    tensor_rv = _lower_single_xtensor_rv(base_rv, shield_vars=shield_vars)

    inner_shuffle: tuple[int, ...] | None = None
    obs_sym_tensor: TensorVariable | None = None
    obs_arr_for_split: np.ndarray | None = None
    if (
        tensor_rv.owner is not None
        and isinstance(tensor_rv.owner.op, DimShuffle)
        and tensor_rv.owner.op.is_transpose
    ):
        inner_shuffle = tensor_rv.owner.op.shuffle
        inv_shuffle = list(np.argsort(inner_shuffle))
        inner_rv = cast(TensorVariable, tensor_rv.owner.inputs[0])
        if mask_is_symbolic:
            mask_for_split = mask_aligned.values.dimshuffle(*inv_shuffle)
        else:
            mask_for_split = np.transpose(mask_aligned, inv_shuffle)
        if obs_is_symbolic:
            assert obs_sym is not None
            obs_sym_tensor = as_tensor(obs_sym, allow_xtensor_conversion=True).dimshuffle(
                *inv_shuffle
            )
        else:
            assert obs_raw_arr is not None
            obs_arr_for_split = np.transpose(obs_raw_arr, inv_shuffle)
    else:
        inner_rv = tensor_rv
        mask_for_split = mask_aligned.values if mask_is_symbolic else mask_aligned
        if obs_is_symbolic:
            assert obs_sym is not None
            obs_sym_tensor = as_tensor(obs_sym, allow_xtensor_conversion=True)
        else:
            assert obs_raw_arr is not None
            obs_arr_for_split = obs_raw_arr

    (
        (observed_rv, observed_mask),
        (unobserved_rv, unobserved_mask),
        _,
    ) = create_partial_observed_rv(inner_rv, mask_for_split)

    if (
        observed_rv.owner is not None
        and isinstance(observed_rv.owner.op, PartialObservedRV)
        and inner_rv.owner is not None
        and isinstance(inner_rv.owner.op, SimplexContinuous | ZeroSumNormalRV | MultinomialRV)
    ):
        raise NotImplementedError(
            f"Partial missingness within core dimensions of {type(inner_rv.owner.op).__name__} "
            "is not supported because missing entries cannot be constrained independently to "
            "the simplex/zero-sum manifold. Missingness must mask entire core vectors."
        )

    if obs_is_symbolic:
        assert obs_sym is not None
        assert obs_sym_tensor is not None
        if inner_rv.type.dtype.startswith(("int", "uint")) and not obs_sym.type.dtype.startswith(
            ("int", "uint")
        ):
            raise TypeError(
                f"Symbolic observed data for discrete RV '{rv.name}' must have integer dtype, "
                f"got {obs_sym.type.dtype}."
            )
        observed_data_var = obs_sym_tensor[observed_mask]
        if observed_data_var.type.dtype != inner_rv.type.dtype:
            observed_data_var = pt.cast(observed_data_var, inner_rv.type.dtype)
    else:
        assert obs_arr_for_split is not None
        if isinstance(observed_mask, Variable):
            if inner_rv.type.dtype.startswith(("int", "uint")) and not np.issubdtype(
                obs_arr_for_split.dtype, np.integer
            ):
                raise TypeError(
                    f"Observed data for discrete RV '{rv.name}' with symbolic mask must have "
                    f"integer dtype, got {obs_arr_for_split.dtype}."
                )
            observed_data_var = pt.as_tensor(obs_arr_for_split.astype(inner_rv.type.dtype))[
                observed_mask
            ]
        else:
            observed_vals = np.asarray(obs_arr_for_split[observed_mask]).astype(inner_rv.type.dtype)
            observed_data_var = pt.as_tensor(observed_vals)

    inner_base_dims = (
        tuple(base_dims[i] for i in np.argsort(inner_shuffle))
        if inner_shuffle is not None
        else base_dims
    )
    rv_shape: np.ndarray | Variable | tuple[Any, ...]
    try:
        [rv_shape] = constant_fold([inner_rv.shape], raise_not_constant=True)
    except NotConstantValueError:
        if all(d in model_dim_lengths for d in inner_base_dims):
            rv_shape = tuple(model_dim_lengths[d] for d in inner_base_dims)
        elif obs_is_symbolic:
            assert obs_sym_tensor is not None
            rv_shape = obs_sym_tensor.shape
        else:
            assert obs_arr_for_split is not None
            rv_shape = obs_arr_for_split.shape

    def build_joined_xtensor(
        obs_node: TensorVariable, unobs_node: TensorVariable
    ) -> XTensorVariable:
        joined = pt.empty(rv_shape, dtype=inner_rv.type.dtype)
        joined = pt.set_subtensor(joined[unobserved_mask], unobs_node)
        joined = pt.set_subtensor(joined[observed_mask], obs_node)
        if inner_shuffle is not None:
            joined = joined.dimshuffle(*inner_shuffle)
        joined_xt = as_xtensor(joined, dims=base_dims)
        if joined_xt.type.dims != rv_dims:
            joined_xt = joined_xt.transpose(*rv_dims)
        return joined_xt

    return (
        True,
        (observed_rv, observed_data_var, unobserved_rv),
        {
            "build_joined_xtensor": build_joined_xtensor,
            "mask_for_split": unobserved_mask,
            "mask_is_symbolic": mask_is_symbolic,
            "base_dims": base_dims,
            "inner_shuffle": inner_shuffle,
        },
    )


def _mask_initval(initval: Any, meta: dict[str, Any], rv_dims: tuple[str, ...]) -> Any:
    """Align and mask a numeric initval to match ``unobserved_rv``."""
    if initval is None or isinstance(initval, str):
        return initval
    if meta["mask_is_symbolic"]:
        raise ValueError(
            "Numeric initval is not supported with a symbolic missingness mask; "
            "use None or a string strategy such as 'support_point' or 'prior'."
        )
    base_dims = meta["base_dims"]
    if isinstance(initval, xr.DataArray):
        arr = initval.transpose(*base_dims).to_numpy()
    else:
        arr = np.asarray(initval)
        if base_dims != rv_dims:
            perm = [rv_dims.index(d) for d in base_dims]
            arr = np.transpose(arr, perm)
    if (inner_shuffle := meta["inner_shuffle"]) is not None:
        arr = np.transpose(arr, list(np.argsort(inner_shuffle)))
    return np.asarray(arr[meta["mask_for_split"]])


class DimDistribution:
    """Base class for PyMC distribution that wrap pytensor.xtensor.random operations, and follow xarray-like semantics."""

    xrv_op: Callable
    default_transform: DimTransform | None = None

    @staticmethod
    def _as_xtensor(x):
        try:
            return as_xtensor(x)
        except TypeError:
            raise ValueError(
                f"Variable {x} must have dims associated with it.\n"
                "To avoid subtle bugs, PyMC does not make any assumptions about the dims of parameters.\n"
                "Use `pymc.dims.as_xtensor(..., dims=...)` to specify the dims explicitly."
            )

    def __new__(
        cls,
        name: str,
        *dist_params,
        dims: DimsWithEllipsis | None = None,
        initval=None,
        observed=None,
        total_size=None,
        transform=UNSET,
        default_transform=UNSET,
        model=None,
        **kwargs,
    ):
        try:
            model = modelcontext(model)
        except TypeError:
            raise TypeError(
                "No model on context stack, which is needed to instantiate distributions. "
                "Add variable inside a 'with model:' block, or use the '.dist' syntax for a standalone distribution."
            )

        if not isinstance(name, str):
            raise TypeError(f"Name needs to be a string but got: {name}")

        dims = convert_dims_with_ellipsis(dims)
        if dims is None:
            dim_lengths = {}
        else:
            try:
                dim_lengths = {dim: model.dim_lengths[dim] for dim in dims if dim is not Ellipsis}
            except KeyError:
                raise ValueError(
                    f"Not all dims {dims} are part of the model coords. "
                    f"Add them at initialization time or use `model.add_coord` before defining the distribution."
                )

        imputed_data: ImputedData | None = None
        if isinstance(observed, ImputedData):
            if total_size is not None:
                raise ValueError("total_size is not compatible with imputed variables")
            imputed_data = observed
            obs_xt = cls._as_xtensor(imputed_data.data)
            try:
                for observed_dim in obs_xt.type.dims:
                    if observed_dim not in dim_lengths:
                        dim_lengths[observed_dim] = model.dim_lengths[observed_dim]
                if imputed_data.mask is not None:
                    mask_xt = cls._as_xtensor(imputed_data.mask)
                    for mask_dim in mask_xt.type.dims:
                        if mask_dim not in dim_lengths:
                            dim_lengths[mask_dim] = model.dim_lengths[mask_dim]
            except KeyError as err:
                raise ValueError(
                    f"Dimension {err} in observed data/mask is not part of the model coords. "
                    "Add it at initialization time or use `model.add_coord` before defining the distribution."
                ) from err
        elif observed is not None:
            _assert_no_missing_observed(observed, name=name)
            observed = cls._as_xtensor(observed)

            # Propagate observed dims to dim_lengths
            try:
                for observed_dim in observed.type.dims:
                    if observed_dim not in dim_lengths:
                        dim_lengths[observed_dim] = model.dim_lengths[observed_dim]
            except KeyError as err:
                raise ValueError(
                    f"Dimension {err} in observed data is not part of the model coords. "
                    "Add it at initialization time or use `model.add_coord` before defining the distribution."
                ) from err

        rv = cls.dist(*dist_params, dim_lengths=dim_lengths, **kwargs)

        # User provided dims must specify all dims or use ellipsis
        if dims is not None:
            if (... not in dims) and (set(dims) != set(rv.type.dims)):
                raise ValueError(
                    f"Provided dims {dims} do not match the distribution's output dims {rv.type.dims}. "
                    "Use ellipsis to specify all other dimensions."
                )
            # Use provided dims to transpose the output to the desired order
            rv = rv.transpose(*dims)

        rv_dims = rv.type.dims
        if observed is None:
            if default_transform is UNSET:
                default_transform = cls.default_transform
        elif imputed_data is None:
            # Align observed dims with those of the RV
            # TODO: If this fails give a more informative error message
            observed = observed.transpose(*rv_dims)

        # Check user didn't pass regular transforms
        if transform not in (UNSET, None):
            if not isinstance(transform, DimTransform):
                raise TypeError(
                    f"Transform must be a DimTransform, form pymc.dims.transforms, but got {type(transform)}."
                )
        if default_transform not in (UNSET, None):
            if not isinstance(default_transform, DimTransform):
                raise TypeError(
                    f"default_transform must be a DimTransform, from pymc.dims.transforms, but got {type(default_transform)}."
                )

        if imputed_data is not None:
            did_split, result, meta = prepare_partial_observed_xtensor_rv(
                rv,
                imputed_data.data,
                imputed_data.mask,
                model_dim_lengths=model.dim_lengths,
                shield_vars=model.basic_RVs + model.data_vars + model.deterministics,
                as_xtensor_fn=cls._as_xtensor,
            )
            if not did_split:
                rv = model.register_rv(
                    rv,
                    name=name,
                    observed=result,
                    total_size=total_size,
                    dims=rv_dims,
                    transform=transform,
                    default_transform=default_transform,
                    initval=initval,
                )
                return as_xtensor(rv, dims=rv_dims)

            observed_rv, observed_data_var, unobserved_rv = result
            reg_name = model.name_for(name)
            observed_rv.name = f"{reg_name}_observed"
            model.create_value_var(
                observed_rv,
                transform=None,
                default_transform=None,
                value_var=observed_data_var,
            )
            model.add_named_variable(observed_rv)
            model.observed_RVs.append(observed_rv)

            unobs_transform = (
                _dim_transform_to_tensor_transform(transform)
                if isinstance(transform, DimTransform)
                else transform
            )
            unobs_default_transform = (
                None
                if default_transform is None
                else (
                    _dim_transform_to_tensor_transform(default_transform)
                    if isinstance(default_transform, DimTransform)
                    else UNSET
                )
            )
            unobs_initval = _mask_initval(initval, meta, rv_dims)
            model.register_rv(
                unobserved_rv,
                f"{reg_name}_unobserved",
                transform=unobs_transform,
                default_transform=unobs_default_transform,
                initval=unobs_initval,
            )

            joined_xt = meta["build_joined_xtensor"](observed_rv, unobserved_rv)
            return RegularDeterministic(name, joined_xt, model=model, dims=rv_dims)

        rv = model.register_rv(
            rv,
            name=name,
            observed=observed,
            total_size=total_size,
            dims=rv_dims,
            transform=transform,
            default_transform=default_transform,
            initval=initval,
        )

        return as_xtensor(rv, dims=rv_dims)

    @classmethod
    def dist(
        cls,
        dist_params,
        *,
        dim_lengths: dict[str, Variable | int] | None = None,
        core_dims: str | Sequence[str] | None = None,
        **kwargs,
    ) -> XTensorVariable:
        for invalid_kwarg in ("size", "shape", "dims"):
            if invalid_kwarg in kwargs:
                raise TypeError(f"DimDistribution does not accept {invalid_kwarg} argument.")

        # XRV requires only extra_dims, not dims
        dist_params = [cls._as_xtensor(param) for param in dist_params]

        if dim_lengths is None:
            extra_dims = None
        else:
            # Exclude dims that are implied by the parameters or core_dims
            implied_dims = set(chain.from_iterable(param.type.dims for param in dist_params))
            if core_dims is not None:
                if isinstance(core_dims, str):
                    implied_dims.add(core_dims)
                else:
                    implied_dims.update(core_dims)

            extra_dims = {
                dim: length for dim, length in dim_lengths.items() if dim not in implied_dims
            }
        if kwargs.get("rng") is None:
            kwargs["rng"] = shared_rng(seed=None)
        _, rv = cls.xrv_op(
            *dist_params,
            extra_dims=extra_dims,
            core_dims=core_dims,
            return_next_rng=True,
            **kwargs,
        )
        return rv


class VectorDimDistribution(DimDistribution):
    @classmethod
    def dist(self, *args, core_dims: str | Sequence[str] | None = None, **kwargs):
        # Add a helpful error message if core_dims is not provided
        if core_dims is None:
            raise ValueError(
                f"{self.__name__} requires core_dims to be specified, as it involves non-scalar inputs or outputs."
                "Check the documentation of the distribution for details."
            )
        return super().dist(*args, core_dims=core_dims, **kwargs)


class PositiveDimDistribution(DimDistribution):
    """Base class for positive continuous distributions."""

    default_transform = log_transform


class UnitDimDistribution(DimDistribution):
    """Base class for unit-valued distributions."""

    default_transform = log_odds_transform


def expand_dist_dims(dist: XTensorVariable, extra_dims: dict[str, Any]) -> XTensorVariable:
    if overlap := (set(extra_dims) & set(dist.dims)):
        raise ValueError(f"extra_dims already present in distribution: {sorted(overlap)}")

    op = None if dist.owner is None else dist.owner.op
    match op:
        case XRV():
            # Recreate dist with new extra dims
            dist_props = dist.owner.op._props_dict()
            dist_props["extra_dims"] = (*(extra_dims.keys()), *dist_props["extra_dims"])
            new_dist_op = type(dist.owner.op)(**dist_props)
            _old_rng, *params_and_dim_lengths = dist.owner.inputs
            # We don't propagate the old RNG, because we don't want the new and old dists to be correlated
            new_rng = shared_rng(seed=None)
            return new_dist_op(new_rng, *extra_dims.values(), *params_and_dim_lengths)
        case Transpose():
            return expand_dist_dims(dist.owner.inputs[0], extra_dims=extra_dims).transpose(
                ..., *dist.dims
            )
        case DimSymbolicRandomVariable():
            return op.rebuild_with_extra_dims(dist.owner, extra_dims)
        case _:
            raise NotImplementedError(f"expand_dist_dims not implemented for {dist} with op {op}")
