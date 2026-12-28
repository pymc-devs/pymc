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
import warnings

from copy import copy, deepcopy

from pytensor.compile import SharedVariable, ViewOp, view_op
from pytensor.graph import Apply, FunctionGraph, Op, node_rewriter
from pytensor.graph.basic import Variable
from pytensor.graph.rewriting.basic import out2in

from pymc.logprob.transforms import Transform
from pymc.model.core import Model
from pymc.pytensorf import find_rng_nodes, toposort_replace


class ModelVar(Op):
    """A dummy Op that describes the purpose of a Model variable.

    A plain ModelVar registers a variable only in model.named_vars.
    Subclasses also register it in a specific model collection.

    The variable's ``name`` and ``dims`` are stored as Op properties (meta-information
    needed to reconstruct the Model), while the wrapped variable (and value) are inputs.
    """

    __props__ = ("name", "dims")

    def __init__(self, name: str, dims: tuple[str, ...] = ()):
        dims = tuple(dims)
        assert all(isinstance(dim, str) for dim in dims)
        self.name = name
        self.dims = dims

    def make_node(self, rv):
        assert isinstance(rv, Variable)
        assert not self.dims or len(self.dims) == rv.type.ndim
        return Apply(self, [rv], [rv.type(name=self.name)])

    def infer_shape(self, node, inputs_shape):
        return [inputs_shape[0]]

    def do_constant_folding(self, fgraph, node):
        return False

    def perform(self, *args, **kwargs):
        raise RuntimeError("ModelVars should never be in a final graph!")


class ModelValuedVar(ModelVar):
    __props__ = ("name", "dims", "transform")

    def __init__(self, name: str, dims: tuple[str, ...] = (), transform: Transform | None = None):
        if transform is not None and not isinstance(transform, Transform):
            raise TypeError(f"transform must be None or RVTransform type, got {type(transform)}")
        self.transform = transform
        super().__init__(name, dims)

    def make_node(self, rv, value):
        assert isinstance(rv, Variable)
        assert not self.dims or len(self.dims) == rv.type.ndim
        if value is not None:
            assert isinstance(value, Variable)
            assert rv.type.dtype == value.type.dtype
            return Apply(self, [rv, value], [rv.type(name=self.name)])


class ModelFreeRV(ModelValuedVar):
    pass


class ModelObservedRV(ModelValuedVar):
    pass


class ModelPotential(ModelVar):
    pass


class ModelDeterministic(ModelVar):
    pass


class ModelData(ModelVar):
    """A variable registered in model.data_vars."""


def model_free_rv(rv, value, transform, name, *dims):
    return ModelFreeRV(name=name, dims=dims, transform=transform)(rv, value)


def model_observed_rv(rv, value, name, *dims):
    return ModelObservedRV(name=name, dims=dims)(rv, value)


def model_potential(rv, name, *dims):
    return ModelPotential(name=name, dims=dims)(rv)


def model_deterministic(rv, name, *dims):
    return ModelDeterministic(name=name, dims=dims)(rv)


def model_data(rv, name, *dims):
    return ModelData(name=name, dims=dims)(rv)


def model_named(rv, name, *dims):
    return ModelVar(name=name, dims=dims)(rv)


@node_rewriter([ViewOp])
def local_remove_view(fgraph, node):
    return [node.inputs[0]]


remove_view_rewrite = out2in(local_remove_view)


def deepcopy_shared_variable(var: SharedVariable) -> SharedVariable:
    # Shared variables don't have a deepcopy method (SharedVariable.clone reuses the old container and contents).
    # We recreate Shared Variables manually after deepcopying their container.
    new_var = type(var)(
        type=var.type,
        value=None,
        strict=None,
        container=deepcopy(var.container),
        name=var.name,
    )
    assert new_var.type == var.type
    new_var.tag = copy(var.tag)
    return new_var


def fgraph_from_model(
    model: Model, inlined_views=False
) -> tuple[FunctionGraph, dict[Variable, Variable]]:
    """Convert Model to FunctionGraph.

    See: model_from_fgraph

    Parameters
    ----------
    model: PyMC model
    inlined_views: bool, default False
        Whether deterministics, data and other named expressions should be inlined
        among RVs in the fgraph or appear on separate branches.

    Returns
    -------
    fgraph: FunctionGraph
        FunctionGraph that includes a copy of model variables, wrapped in dummy `ModelVar` Ops.
        It should be possible to reconstruct a valid PyMC model using `model_from_fgraph`.

    memo: Dict
        A dictionary mapping original model variables to the equivalent nodes in the fgraph.
    """
    if any(v is not None for v in model.rvs_to_initial_values.values()):
        raise NotImplementedError("Cannot convert models with non-default initial_values")

    if model.parent is not None:
        raise ValueError(
            "Nested sub-models cannot be converted to fgraph. Convert the parent model instead"
        )

    if any(
        ("_rotated_" in var_name or "_hsgp_coeffs_" in var_name) for var_name in model.named_vars
    ):
        warnings.warn(
            "Detected variables likely created by GP objects. Further use of these old GP objects should be avoided as it may reintroduce variables from the old model. See issue: https://github.com/pymc-devs/pymc/issues/6883",
            UserWarning,
        )

    free_rvs = set(model.free_RVs)
    observed_rvs = set(model.observed_RVs)
    potentials = set(model.potentials)
    deterministics = set(model.deterministics)
    data_vars = set(model.data_vars)

    # Keep RVs and potentials first, followed by deterministics and other named outputs.
    main_vars = [*model.rvs_to_values, *model.potentials]
    classified = {*main_vars, *deterministics}
    view_vars = list(model.deterministics)
    view_vars.extend(var for var in model.named_vars.values() if var not in classified)
    named_vars = main_vars + view_vars

    # A view lets us wrap a named output without redirecting its other clients.
    if not inlined_views:
        view_vars = [view_op(var, name=var.name) for var in view_vars]
    model_vars = main_vars + view_vars
    # Include unregistered value variables in the clone until the RV wrappers use them.
    registered = set(named_vars)
    model_vars.extend(value for value in model.rvs_to_values.values() if value not in registered)

    memo = {}

    # Replace the following shared variables in the model:
    # 1. RNGs
    # 2. Data (could increase memory usage significantly)
    # 3. Symbolic coords dim lengths
    shared_vars_to_copy = find_rng_nodes(model_vars)
    shared_vars_to_copy += [v for v in model.dim_lengths.values() if isinstance(v, SharedVariable)]
    shared_vars_to_copy += [v for v in named_vars if isinstance(v, SharedVariable)]
    for var in shared_vars_to_copy:
        new_var = deepcopy_shared_variable(var)
        # We can replace input variables by placing them in the memo
        memo[var] = new_var

    fgraph = FunctionGraph(
        outputs=model_vars,
        clone=True,
        memo=memo,
        copy_orphans=True,
        copy_inputs=True,
    )
    # Copy model meta-info to fgraph
    fgraph._coords = model._coords.copy()
    fgraph._dim_lengths = {k: memo.get(v, v) for k, v in model._dim_lengths.items()}

    # Choose the wrapper from the original variable's role, before updating the memo.
    replacements = []
    for original, var in zip(named_vars, fgraph.outputs):
        name = original.name
        dims = model.named_vars_to_dims.get(name, ())
        if original in free_rvs:
            value = memo[model.rvs_to_values[original]]
            new_var = model_free_rv(var, value, model.rvs_to_transforms[original], name, *dims)
        elif original in observed_rvs:
            value = memo[model.rvs_to_values[original]]
            new_var = model_observed_rv(var, value, name, *dims)
        elif original in potentials:
            new_var = model_potential(var, name, *dims)
        elif original in deterministics:
            new_var = model_deterministic(var, name, *dims)
        elif original in data_vars:
            new_var = model_data(var, name, *dims)
        else:
            new_var = model_named(var, name, *dims)
        replacements.append((var, new_var))

    toposort_replace(fgraph, replacements, reverse=True)
    for idx in reversed(range(len(named_vars), len(fgraph.outputs))):
        fgraph.remove_output(idx)
    memo.update(zip(named_vars, fgraph.outputs, strict=True))
    remove_view_rewrite.apply(fgraph)

    return fgraph, memo


def model_from_fgraph(fgraph: FunctionGraph, mutate_fgraph: bool = False) -> Model:
    """Convert FunctionGraph to PyMC model.

    Parameters
    ----------
    fgraph: FunctionGraph
        fgraph representation of a PyMC model, with dummy `ModelVar` Ops.
        See `fgraph_from_model` for more details.

    mutate_fgraph: bool, default False
        Whether the function is allowed to modify the fgraph (and it's variables) in place.
         This is useful if these are not needed anymore after the model is created.
    """

    def first_non_model_var(var):
        if var.owner and isinstance(var.owner.op, ModelVar):
            new_var = var.owner.inputs[0]
            return first_non_model_var(new_var)
        else:
            return var

    model = Model(model=None)  # Do not inherit from any model in the context manager

    _coords = getattr(fgraph, "_coords", {})
    _dim_lengths = getattr(fgraph, "_dim_lengths", {})

    if not mutate_fgraph:
        fgraph, memo = fgraph.clone_get_equiv(check_integrity=False, attach_feature=False)
        # Shared dim lengths are not extracted from the fgraph representation,
        # so we need to update after we clone the fgraph
        # TODO: Consider representing/extracting them from the fgraph!
        _dim_lengths = {k: memo.get(v, v) for k, v in _dim_lengths.items()}

    model._coords = _coords
    model._dim_lengths = _dim_lengths

    # Replace dummy `ModelVar` Ops by the underlying variables,
    model_dummy_vars = [
        model_node.outputs[0]
        for model_node in fgraph.toposort()
        if isinstance(model_node.op, ModelVar)
    ]
    model_dummy_vars_to_vars = {
        # Deterministics could refer to other model variables directly,
        # We make sure to replace them by the first non-model variable
        dummy_var: first_non_model_var(dummy_var.owner.inputs[0])
        for dummy_var in model_dummy_vars
    }
    # A Deterministic that only renames another model variable (an RV, a Potential,
    # a data variable or another Deterministic) shares that variable once the dummies
    # are replaced. Give each shared variable one owner: the model variable that is
    # not a Deterministic, otherwise the first Deterministic in model order (the sort
    # is stable, so the outputs keep the model's order). Every other Deterministic on
    # it is registered as a view, so each keeps its own name.
    owners: dict[Variable, Variable] = {}
    for dummy_var in sorted(
        (out for out in fgraph.outputs if out in model_dummy_vars_to_vars),
        key=lambda out: isinstance(out.owner.op, ModelDeterministic),
    ):
        owners.setdefault(model_dummy_vars_to_vars[dummy_var], dummy_var)
    toposort_replace(fgraph, tuple(model_dummy_vars_to_vars.items()))

    # Populate new PyMC model mappings
    for model_var in model_dummy_vars:
        op = model_var.owner.op
        if isinstance(op, ModelFreeRV):
            var, value = model_var.owner.inputs
            model.free_RVs.append(var)
            model.create_value_var(
                var, transform=op.transform, default_transform=None, value_var=value
            )
            model.set_initval(var, initval=None)
        elif isinstance(op, ModelObservedRV):
            var, value = model_var.owner.inputs
            model.observed_RVs.append(var)
            model.create_value_var(var, transform=None, default_transform=None, value_var=value)
        elif isinstance(op, ModelPotential):
            [var] = model_var.owner.inputs
            model.potentials.append(var)
        elif isinstance(op, ModelDeterministic):
            [var] = model_var.owner.inputs
            # If a Deterministic only renames another model variable, view it
            if owners.get(var, model_var) is not model_var:
                var = view_op(var)
            model.deterministics.append(var)
        elif isinstance(op, ModelData):
            [var] = model_var.owner.inputs
            model.data_vars.append(var)
        elif type(op) is ModelVar:
            [var] = model_var.owner.inputs
        else:
            raise TypeError(f"Unexpected ModelVar type {type(op)}")

        var.name = op.name
        dims = tuple(op.dims) if op.dims else None
        model.add_named_variable(var, dims=dims)

    return model


def clone_model(model: Model) -> Model:
    """Clone a PyMC model.

    Recreates a PyMC model with clones of the original variables.
    Shared variables will point to the same container but be otherwise different objects.
    Constants are not cloned.


    Examples
    --------
    .. code-block:: python

        import pymc as pm
        from pymc.model.fgraph import clone_model

        with pm.Model() as m:
            p = pm.Beta("p", 1, 1)
            x = pm.Bernoulli("x", p=p, shape=(3,))

        with clone_model(m) as clone_m:
            # Access cloned variables by name
            clone_x = clone_m["x"]

            # z will be part of clone_m but not m
            z = pm.Deterministic("z", clone_x + 1)

    """
    return model_from_fgraph(fgraph_from_model(model)[0], mutate_fgraph=True)


__all__ = (
    "clone_model",
    "fgraph_from_model",
    "model_from_fgraph",
)
