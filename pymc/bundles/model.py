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

"""PyMC's bundles: compiled callables of a PyMC model.

========================  ====================================================================
``LogpBundle``            ``logp(x, cond) -> float``, for gradient-free steps
``GradBundle``            ``logp_dlogp(x, cond) -> (float, ndarray)``, for gradient steps
``PriorLikelihoodBundle`` ``prior_loglik(x, cond) -> (float, float)``: ``model.varlogp`` (with
                          the Jacobian) and ``model.datalogp`` (observed terms and potentials)
``ModelBundle``           the transformed ``model`` and ``compile_kwargs``, for initialization
                          stages that compile their own graph; used in the calling process only
========================  ====================================================================

``x`` is the block's position, raveled, in the bundle's space; ``cond`` holds the other blocks'
values, as a ``RaveledVars``, and is ``None`` when the block covers every free variable.

**Composition.** A bundle class only declares its callables, as fields; :class:`PyMCBundle`
and :class:`ModelBundleCache` hold the code they share. Bundles combine by inheritance, with no
body: ``class SMCBundle(GradBundle, PriorLikelihoodBundle): pass`` has both callables. Every
subclass becomes a frozen dataclass, without the decorator. A class that introduces a field
says how to build it in its ``builders`` mapping.

**Sharing.** Every bundle of a run comes from one :class:`ModelBundleCache`, which builds each
graph once (the model's logp, its gradient, the prior and likelihood terms, the variables a draw
records) and compiles each callable once per set of variables, whichever bundles hold it. Values
that are always needed together are one function with several outputs, so they share their
subgraphs.
"""

from __future__ import annotations

import dataclasses
import hashlib

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast, dataclass_transform

import numpy as np

from pymc.bundles.base import (
    BundleCache,
    BundleT,
    CompiledBundle,
    DrawBatch,
    ModelSpace,
    OutputLayout,
    RawDraws,
    VarLayout,
    VarSpace,
)
from pymc.registry import registry_key

if TYPE_CHECKING:
    from pytensor.graph.basic import Variable
    from pytensor.tensor.variable import TensorVariable

    from pymc.blocking import RaveledVars
    from pymc.model.core import Model

__all__ = [
    "GradBundle",
    "LogpBundle",
    "ModelBundle",
    "ModelBundleCache",
    "PriorLikelihoodBundle",
    "PyMCBundle",
    "RaveledFunction",
    "build_space",
]


Builder = Callable[["ModelBundleCache", tuple["TensorVariable", ...]], Any]


def _names(vars: Sequence[Variable]) -> tuple[str, ...]:
    return tuple(str(var.name) for var in vars)


class RaveledFunction:
    """A compiled function of a block's flat position, and of the other blocks' values if needed.

    The bundles' builders make these, and steps call them. ``f(x)``, or ``f(x, cond)``, evaluates
    the compiled graph with the block at ``x``: a 1-D array with one value per coordinate of the
    bundle's ``space``, laid out as ``space.vars`` says.

    Parameters
    ----------
    fn : pytensor Function
        The compiled function. It takes ``x`` and, if ``takes_cond``, the other blocks' values,
        both as 1-D arrays.
    takes_cond : bool
        Whether the graph reads free variables outside the block. It is ``False`` when the block
        covers every free variable the graph reads.
    n_outputs : int
        How many outputs ``fn`` has.

    Notes
    -----
    A call returns a single output as a numpy scalar or array of the graph's dtype, and several
    outputs as a tuple, with 0-d outputs as numpy scalars.

    ``cond`` is a :class:`~pymc.blocking.RaveledVars`, of which only ``data`` is read: the values
    of the other free variables the graph reads, raveled in the order of ``model.value_vars``.
    A call without it raises ``ValueError`` when the function needs it.

    :meth:`copy` gives a copy with storage of its own, for use in another thread.
    """

    def __init__(self, fn: Any, *, takes_cond: bool, n_outputs: int):
        self.fn = fn
        self.takes_cond = takes_cond
        self.n_outputs = n_outputs

    def __call__(self, x: np.ndarray, cond: RaveledVars | None = None) -> Any:
        if self.takes_cond:
            if cond is None:
                raise ValueError("This function needs the other blocks' values, cond")
            outputs = self.fn(x, cond.data)
        else:
            outputs = self.fn(x)
        if self.n_outputs == 1:
            return outputs[0][()]
        return tuple(out[()] if out.ndim == 0 else out for out in outputs)

    def copy(self) -> RaveledFunction:
        """An independent copy, with storage of its own."""
        return RaveledFunction(
            self.fn.copy(share_memory=False), takes_cond=self.takes_cond, n_outputs=self.n_outputs
        )


class PointFunction:
    """The model's trace point function: from the value variables to what a draw records.

    Called with the value of every value variable of the model, positionally, in the order of
    ``input_names``, it returns the free variables on their original scale and the
    deterministics, in the order of the bundle's ``layout.vars``. It is compiled as
    ``pm.sample``'s traces compile it, and :meth:`PyMCBundle.postprocess` uses it.

    Parameters
    ----------
    fn : pytensor Function
        The compiled function, which takes positional arguments.
    input_names : tuple of str
        The names of the model's value variables, in the order ``fn`` takes them.

    Notes
    -----
    :meth:`copy` gives a copy with storage of its own, for use in another thread.
    """

    def __init__(self, fn: Any, input_names: tuple[str, ...]):
        self.fn = fn
        self.input_names = input_names

    def __call__(self, *values: np.ndarray) -> list[np.ndarray]:
        return self.fn(*values)

    def copy(self) -> PointFunction:
        return PointFunction(self.fn.copy(share_memory=False), self.input_names)


def _value_var(model: Model, var: Variable | str) -> TensorVariable:
    """The model's value variable for ``var``: a value variable or a free RV, or their name."""
    # This is meant to get the tensor variable potentially after a model transform
    # so we have to iterate through the value_vars and check against names.
    # Another case where this is used is in restarting sampling, where checkpoints store
    # value variable names in their step states.
    name = var if isinstance(var, str) else str(var.name)
    for value_var in model.value_vars:
        if value_var.name == name:
            return value_var
    named = model.named_vars.get(name)
    if named is not None and named in model.rvs_to_values and named in model.free_RVs:
        return model.rvs_to_values[named]
    raise ValueError(f"{name!r} isn't a free variable of the model")


def build_space(
    model: Model, vars: Sequence[TensorVariable], point: Mapping[str, np.ndarray] | None = None
) -> ModelSpace:
    """The space of ``vars``, value variables of ``model``, raveled in order."""
    from pymc.distributions.transforms import _default_transform
    from pymc.vartypes import discrete_types

    if point is None:
        point = model.initial_point()
    values_to_rvs = model.values_to_rvs
    space_vars = []
    start = 0
    for var in vars:
        rv = values_to_rvs[var]
        transform = model.rvs_to_transforms[rv]
        name = str(var.name)
        shape = tuple(int(s) for s in np.shape(point[name]))
        space_var = VarSpace(
            name=name,
            shape=shape,
            dtype=np.dtype(var.dtype),
            start=start,
            transform=None
            if transform is None
            else getattr(transform, "name", type(transform).__name__),
            constrained=transform is None and _default_transform(rv.owner.op, rv) is not None,
            discrete=var.dtype in discrete_types,
            # As the legacy Metropolis reads it: ops that don't say are taken as multivariate
            ndim_supp=int(getattr(rv.owner.op, "ndim_supp", 1)),
        )
        space_vars.append(space_var)
        start += space_var.size
    return ModelSpace(vars=tuple(space_vars), jacobian=True)


def _graph_digest(outputs: Sequence[Variable]) -> str:
    """A hash of a graph: its operations, its constants and its shared variables' values."""
    from pytensor.compile.sharedvalue import SharedVariable
    from pytensor.graph.basic import Constant
    from pytensor.graph.traversal import graph_inputs, io_toposort

    digest = hashlib.sha256()
    ids: dict[Any, int] = {}

    def array_bytes(value: Any) -> bytes:
        array = np.asarray(value)
        if array.dtype.hasobject:
            return repr(type(value)).encode()
        return str((array.dtype.str, array.shape)).encode() + np.ascontiguousarray(array).tobytes()

    inputs = list(graph_inputs(outputs))
    for var in inputs:
        ids[var] = len(ids)
        if isinstance(var, Constant):
            digest.update(b"C" + str(var.type).encode() + array_bytes(var.data))
        elif isinstance(var, SharedVariable):
            digest.update(b"S" + str(var.type).encode() + array_bytes(var.get_value(borrow=True)))
        else:
            digest.update(b"I" + str(var.name).encode() + str(var.type).encode())
    for node in io_toposort(inputs, outputs):
        digest.update(b"A" + str(node.op).encode() + str([ids[i] for i in node.inputs]).encode())
        for out in node.outputs:
            ids[out] = len(ids)
    digest.update(str([ids[out] for out in outputs]).encode())
    return digest.hexdigest()


# The bundles


_BASE_FIELDS = frozenset({"space", "fingerprint", "point_fn", "layout"})


@dataclass_transform(frozen_default=True, kw_only_default=True)
@dataclass(frozen=True, kw_only=True)
class PyMCBundle(CompiledBundle):
    """The compiled callables of a PyMC model, as functions of a block of its free variables.

    This is the base of PyMC's bundles. Each subclass declares, as fields, the callables a kind
    of step needs; this class adds what every bundle has: the block's space, a fingerprint, and
    the postprocessing of draws. A bundle is a frozen dataclass, built once and then only read.
    Except for a :class:`ModelBundle`, it can be sent to worker processes.

    Build one with :meth:`build`, which makes a cache for it alone, or get it from the run's
    :class:`ModelBundleCache`, to share graphs and compiled functions with the run's other
    bundles.

    Attributes
    ----------
    space : ModelSpace
        The block's variables as the callables see them: their value variables, after their
        transforms, raveled into one vector in order.
    fingerprint : str
        A sha256 of the bundle's type, its space, and the transformed model's graph and data.
        Bundles with equal fingerprints compute the same values; compile options aren't part of
        it.
    point_fn : PointFunction
        The model's trace point function, which :meth:`postprocess` uses. Every bundle from one
        cache holds the same one.
    layout : OutputLayout
        What :meth:`postprocess` produces: the recorded variables' shapes, dtypes and dims, the
        model's coords, and its observed and constant data.
    builders : dict, class attribute
        How to build each field the class introduces, by name: ``builder(cache, vars)``, where
        ``vars`` are the block's value variables. :meth:`all_builders` merges them along the MRO.

    Notes
    -----
    A subclass declares its callables as fields, with a builder for each in ``builders``. It
    becomes a frozen, keyword-only dataclass on its own; don't decorate it with ``@dataclass``.
    Bundles combine by inheritance, with no body, and a combination is an instance of each of
    its bases:

    .. code-block:: python

        class SMCBundle(GradBundle, PriorLikelihoodBundle):
            pass

    From one cache, its ``logp_dlogp`` is the same compiled function as a ``GradBundle``'s, and
    its ``prior_loglik`` the same as a ``PriorLikelihoodBundle``'s.

    :meth:`postprocess` needs every free variable in the space, so a bundle over a part of the
    model can't postprocess draws.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        import pymc as pm

        from pymc.bundles.model import LogpBundle

        with pm.Model() as model:
            mu = pm.Normal("mu")
            sigma = pm.HalfNormal("sigma")
            pm.Normal("y", mu, sigma, observed=[0.1, -0.3])

        bundle = LogpBundle.build(model)
        [var.name for var in bundle.space.vars]  # ['mu', 'sigma_log__']
        bundle.logp(np.array([0.5, 0.0]))  # the log density at mu=0.5, log(sigma)=0
    """

    builders: ClassVar[Mapping[str, Builder]] = {}

    space: ModelSpace
    fingerprint: str
    point_fn: PointFunction  # the model's trace point function, shared by the run's bundles
    layout: OutputLayout

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        dataclass(frozen=True, kw_only=True)(cls)

    @classmethod
    def all_builders(cls) -> dict[str, Builder]:
        """The builders of every field, from this class and the classes it inherits from."""
        merged: dict[str, Builder] = {}
        for klass in reversed(cls.__mro__):
            merged.update(klass.__dict__.get("builders", {}))
        return merged

    @classmethod
    def build(
        cls,
        model: Model,
        vars: Sequence[Variable] | None = None,
        *,
        transform: Callable[[Model], Model] | None = None,
        compile_kwargs: dict | None = None,
    ) -> Self:
        return ModelBundleCache(model, transform=transform, compile_kwargs=compile_kwargs).get(
            cls, vars
        )

    @classmethod
    def from_cache(cls, cache: ModelBundleCache, vars: tuple[TensorVariable, ...]) -> Self:
        """Build the bundle from the cache's graphs and functions."""
        builders = cls.all_builders()
        own = {}
        for field in dataclasses.fields(cls):
            if field.name in _BASE_FIELDS:
                continue
            if field.name not in builders:
                raise TypeError(f"{cls.__qualname__} has no builder for its field {field.name!r}")
            own[field.name] = cache.function(field.name, vars, builders[field.name])
        space = cache.space(vars)
        return cls(
            space=space,
            fingerprint=cache.fingerprint(cls, space),
            point_fn=cache.point_function(),
            layout=cache.layout(),
            **own,
        )

    def postprocess(self, raw: RawDraws) -> DrawBatch:
        """Unravel the positions, then compute the free variables and the deterministics.

        ``raw.values["position"]`` holds the draws, ``(draws, ndim)``, in the bundle's space.
        """
        if raw.space != "unconstrained_raveled":
            raise ValueError(f"PyMC's bundles postprocess raveled positions, not {raw.space!r}")
        positions = raw.values["position"]
        missing = set(self.point_fn.input_names) - {var.name for var in self.space.vars}
        if missing:
            raise NotImplementedError(
                f"Postprocessing needs every free variable; {sorted(missing)} aren't in this "
                "bundle's space"
            )
        n = len(positions)
        values = {
            name: np.empty((n, *cast(tuple[int, ...], var.shape)), dtype=var.dtype)
            for name, var in self.layout.vars.items()
        }
        names = list(self.layout.vars)
        for i, x in enumerate(positions):
            point = self.space.unravel(x)
            outputs = self.point_fn(*(point[name] for name in self.point_fn.input_names))
            for name, out in zip(names, outputs):
                values[name][i] = out
        return DrawBatch(
            chain=raw.chain,
            draw_start=raw.draw_start,
            phase=raw.phase,
            warmup=raw.warmup,
            structure=raw.structure,
            values=values,
            stats=raw.stats,
        )

    def output_layout(self) -> OutputLayout:
        return self.layout

    def clone(self) -> Self:
        """A copy whose functions have storage of their own, for use in another thread."""
        copies: dict[str, Any] = {
            name: fn.copy() if hasattr(fn, "copy") else fn for name, fn in self.functions.items()
        }
        return dataclasses.replace(self, **copies)


def _joined(
    cache: ModelBundleCache,
    vars: tuple[TensorVariable, ...],
    outputs: Sequence[Variable],
    name: str,
) -> RaveledFunction:
    """Compile ``outputs`` as a function of the block's raveled position (and of ``cond``)."""
    from pytensor.graph.basic import Constant
    from pytensor.graph.traversal import graph_inputs

    from pymc.pytensorf import compile, join_nonshared_inputs

    model = cache.model
    point = cache.initial_point()
    outputs, x = join_nonshared_inputs(point, outputs, list(vars))
    used = {var for var in graph_inputs(outputs) if not isinstance(var, Constant)}
    others = [var for var in model.value_vars if var not in vars and var in used]
    inputs = [x]
    if others:
        outputs, cond = join_nonshared_inputs(point, outputs, others)
        inputs.append(cond)
    x.name = f"{name}_x"
    fn = compile(inputs, list(outputs), on_unused_input="ignore", **cache.compile_kwargs)
    return RaveledFunction(fn, takes_cond=bool(others), n_outputs=len(outputs))


def _build_logp(cache: ModelBundleCache, vars: tuple[TensorVariable, ...]) -> RaveledFunction:
    return _joined(cache, vars, [cache.graph("logp", lambda: cache.model.logp())], "logp")


def _build_logp_dlogp(cache: ModelBundleCache, vars: tuple[TensorVariable, ...]) -> RaveledFunction:
    import pytensor
    import pytensor.tensor as pt

    from pymc.pytensorf import rewrite_pregrad

    def gradient():
        # As Model.dlogp and ValueGradFunction do: the canonicalization and stabilization
        # rewrites before differentiating
        cost = cache.graph(
            "logp_pregrad", lambda: rewrite_pregrad(cache.graph("logp", cache.model.logp))
        )
        grads = pytensor.grad(cost, list(vars), disconnected_inputs="ignore")
        return cost, pt.join(0, *[pt.as_tensor(g).ravel() for g in grads])

    cost, grad = cache.graph(("dlogp", _names(vars)), gradient)
    return _joined(cache, vars, [cost, grad], "logp_dlogp")


def _build_prior_loglik(
    cache: ModelBundleCache, vars: tuple[TensorVariable, ...]
) -> RaveledFunction:
    model = cache.model
    prior = cache.graph("varlogp", lambda: model.varlogp)
    loglik = cache.graph("datalogp", lambda: model.datalogp)
    return _joined(cache, vars, [prior, loglik], "prior_loglik")


class LogpBundle(PyMCBundle):
    """The model's log density as a function of a block, for gradient-free steps.

    It also has the attributes every :class:`PyMCBundle` has.

    Attributes
    ----------
    logp : RaveledFunction
        ``logp(x, cond=None)``: the model's log density, Jacobians included, as a numpy scalar,
        with the block at ``x`` and the other free variables at ``cond``.
    """

    builders = {"logp": _build_logp}

    logp: RaveledFunction  # (x, cond) -> float


class GradBundle(PyMCBundle):
    """The model's log density and its gradient, as one function of a block, for gradient steps.

    It also has the attributes every :class:`PyMCBundle` has.

    Attributes
    ----------
    logp_dlogp : RaveledFunction
        ``logp_dlogp(x, cond=None) -> (logp, grad)``: the model's log density, as a numpy
        scalar, and its gradient with respect to the block's coordinates, as a 1-D array laid
        out as ``space``. As ``Model.dlogp`` does, it differentiates the graph after
        :func:`~pymc.pytensorf.rewrite_pregrad`. Both come from one function, so they share
        their computations.
    """

    builders = {"logp_dlogp": _build_logp_dlogp}

    logp_dlogp: RaveledFunction  # (x, cond) -> (float, ndarray)


class PriorLikelihoodBundle(PyMCBundle):
    """The prior and the likelihood terms of the log density, apart, for tempered steps.

    It also has the attributes every :class:`PyMCBundle` has.

    Attributes
    ----------
    prior_loglik : RaveledFunction
        ``prior_loglik(x, cond=None) -> (prior, loglik)``: two numpy scalars that add up to the
        model's log density. ``prior`` is ``model.varlogp``, the free variables' terms with
        their Jacobians; ``loglik`` is ``model.datalogp``, the observed variables' terms and the
        potentials. That is how SMC splits them.
    """

    builders = {"prior_loglik": _build_prior_loglik}

    prior_loglik: RaveledFunction  # (x, cond) -> (float, float)


class ModelBundle(PyMCBundle):
    """The transformed model itself, for initialization stages that compile their own graph.

    Some stages, such as :class:`~pymc.initial_point.root.SupportPoint`, work on the model
    rather than on compiled functions. This bundle gives them the model the run samples, after
    its ``model_transform``, and the run's compile options, so what they compile matches the
    run's other bundles. It compiles nothing but the point function every bundle shares.

    It holds the model, so it stays in the calling process and is never sent to workers.

    It also has the attributes every :class:`PyMCBundle` has.

    Attributes
    ----------
    model : Model
        The model after the run's ``model_transform``.
    compile_kwargs : dict
        The run's options for compiling functions, as :func:`pymc.pytensorf.compile` takes them.
    """

    builders = {
        "model": lambda cache, vars: cache.model,
        "compile_kwargs": lambda cache, vars: dict(cache.compile_kwargs),
    }

    model: Model
    compile_kwargs: Mapping[str, Any]


# The cache


class _Shared:
    """What every view of one run's cache shares (see ``ModelBundleCache.restrict``)."""

    def __init__(self) -> None:
        self.graphs: dict[Any, Any] = {}
        self.functions: dict[tuple[str, tuple[str, ...]], Any] = {}
        self.bundles: dict[tuple[type, tuple[str, ...]], CompiledBundle] = {}
        self.spaces: dict[tuple[str, ...], ModelSpace] = {}
        self.initial_point: dict[str, np.ndarray] | None = None
        self.point_function: PointFunction | None = None
        self.layout: OutputLayout | None = None
        self.model_digest: str | None = None
        self.n_compiled = 0  # for tests: how many callables were compiled


class ModelBundleCache(BundleCache):
    """Builds every bundle of one run from one transformed model, compiling each callable once.

    ``prepare`` creates one cache per run, and the run's step and initialization stages get their
    bundles from it with :meth:`get`. It applies the model transform once, builds each piece the
    first time a bundle needs it, and keeps it for the others:

    - the graphs: the model's log density, its gradient for each block, the prior and likelihood
      terms, and the variables a draw records;
    - the compiled callables, once per field name and block, whichever bundle classes hold them:
      a ``GradBundle`` and a combination that includes it share one ``logp_dlogp``;
    - the bundles, once per class and block;
    - the point function, the output layout, the initial point, and each block's space.

    :meth:`restrict` gives a cache over fewer variables that shares all of this. The cache holds
    the model, so it is used in the calling process only.

    Parameters
    ----------
    model : Model
        The model, before ``transform``.
    transform : callable, optional
        The run's ``model_transform``, applied once, here.
    compile_kwargs : dict, optional
        Options for every function it compiles, as :func:`pymc.pytensorf.compile` takes them.
    vars : list of Variable or str, optional
        The free variables it covers: free RVs or value variables, of ``model`` or of the
        transformed model, or their names. Every free variable by default.

    Attributes
    ----------
    model : Model
        The model after ``transform``.
    compile_kwargs : dict
        The options for every function it compiles.
    vars : tuple of TensorVariable or None
        The value variables it covers; ``None`` for every free variable.
    n_compiled : int
        How many callables it and the caches it shares with have compiled, for tests.

    Examples
    --------
    .. code-block:: python

        import pymc as pm

        from pymc.bundles.model import LogpBundle, ModelBundleCache

        with pm.Model() as model:
            mu = pm.Normal("mu")
            sigma = pm.HalfNormal("sigma")
            pm.Normal("y", mu, sigma, observed=[0.1, -0.3])

        cache = ModelBundleCache(model)
        bundle = cache.get(LogpBundle)  # compiles logp for every free variable
        assert cache.get(LogpBundle) is bundle
        mu_only = cache.get(LogpBundle, ["mu"])  # mu's block; sigma goes in cond
    """

    def __init__(
        self,
        model: Model,
        *,
        transform: Callable[[Model], Model] | None = None,
        compile_kwargs: Mapping[str, Any] | None = None,
        vars: Sequence[Variable | str] | None = None,
        _shared: _Shared | None = None,
    ):
        self.model = model if transform is None else transform(model)
        self.compile_kwargs = dict(compile_kwargs or {})
        self.vars = None if vars is None else tuple(_value_var(self.model, var) for var in vars)
        self._shared = _Shared() if _shared is None else _shared

    @property
    def n_compiled(self) -> int:
        return self._shared.n_compiled

    def resolve(self, vars: Sequence[Variable | str] | None) -> tuple[TensorVariable, ...]:
        """The value variables for ``vars``; ``None`` gives the variables the cache covers.

        ``vars`` are variables of this model, or of the model before ``model_transform``, or
        their names.
        """
        if vars is None:
            covered = self.vars if self.vars is not None else self.model.value_vars
            return cast(tuple["TensorVariable", ...], tuple(covered))
        resolved = tuple(_value_var(self.model, var) for var in vars)
        if self.vars is not None and (outside := [v for v in resolved if v not in self.vars]):
            raise ValueError(f"{sorted(_names(outside))} are outside this cache's variables")
        return resolved

    def get(self, Bundle: type[BundleT], vars: Sequence[Variable] | None = None) -> BundleT:
        resolved = self.resolve(vars)
        key = (Bundle, _names(resolved))
        bundles = self._shared.bundles
        if key not in bundles:
            if not (isinstance(Bundle, type) and issubclass(Bundle, PyMCBundle)):
                raise TypeError(f"{Bundle!r} isn't one of PyMC's bundles")
            bundles[key] = Bundle.from_cache(self, resolved)
        return bundles[key]  # type: ignore[return-value]

    def restrict(self, vars: Sequence[Variable]) -> ModelBundleCache:
        restricted = ModelBundleCache.__new__(ModelBundleCache)
        restricted.model = self.model
        restricted.compile_kwargs = self.compile_kwargs
        restricted._shared = self._shared
        restricted.vars = None
        restricted.vars = self.resolve(vars)
        return restricted

    # What bundles are built from

    def graph(self, key: Any, make: Callable[[], Any]) -> Any:
        """A graph built once per cache."""
        graphs = self._shared.graphs
        if key not in graphs:
            graphs[key] = make()
        return graphs[key]

    def function(self, name: str, vars: tuple[TensorVariable, ...], build: Builder) -> Any:
        """The callable ``name`` for ``vars``, built once whichever bundles hold it."""
        key = (name, _names(vars))
        functions = self._shared.functions
        if key not in functions:
            functions[key] = build(self, vars)
            if callable(functions[key]):
                self._shared.n_compiled += 1
        return functions[key]

    def initial_point(self) -> dict[str, np.ndarray]:
        if self._shared.initial_point is None:
            self._shared.initial_point = self.model.initial_point()
        return self._shared.initial_point

    def space(self, vars: tuple[TensorVariable, ...]) -> ModelSpace:
        key = _names(vars)
        if key not in self._shared.spaces:
            self._shared.spaces[key] = build_space(self.model, vars, self.initial_point())
        return self._shared.spaces[key]

    def output_vars(self) -> list[Variable]:
        """What draws are postprocessed into.

        These are the free variables, untransformed, and the deterministics, as ``pm.sample``
        records them by default.
        """
        from pymc.util import get_default_varnames

        return self.graph(
            "output_vars",
            lambda: get_default_varnames(
                self.model.unobserved_value_vars, include_transformed=False
            ),
        )

    def point_function(self) -> PointFunction:
        if self._shared.point_function is None:
            import pytensor

            outputs = self.output_vars()
            # As BaseTrace compiles it (pymc/backends/base.py)
            fn = self.model.compile_fn(
                outs=cast(Any, [pytensor.Out(var, borrow=False) for var in outputs]),
                inputs=cast(Any, [pytensor.In(var, borrow=True) for var in self.model.value_vars]),
                point_fn=False,
                on_unused_input="ignore",
            )
            self._shared.point_function = PointFunction(fn, _names(self.model.value_vars))
        return self._shared.point_function

    def layout(self) -> OutputLayout:
        if self._shared.layout is None:
            from pymc.backends.arviz import (
                coords_and_dims_for_inferencedata,
                find_constants,
                find_observations,
            )

            point = self.initial_point()
            outputs = self.output_vars()
            fn = self.point_function()
            values = fn(*(point[name] for name in fn.input_names))
            coords, dims = coords_and_dims_for_inferencedata(self.model)
            self._shared.layout = OutputLayout(
                vars={
                    name: VarLayout(
                        shape=np.shape(value),
                        dtype=np.asarray(value).dtype,
                        dims=tuple(dims.get(name, ())),
                    )
                    for name, value in zip(_names(outputs), values)
                },
                coords={name: np.asarray(values) for name, values in coords.items()},
                dims={name: tuple(d) for name, d in dims.items()},
                data={
                    "observed_data": dict(find_observations(self.model)),
                    "constant_data": dict(find_constants(self.model)),
                },
            )
        return self._shared.layout

    def model_digest(self) -> str:
        if self._shared.model_digest is None:
            self._shared.model_digest = _graph_digest(
                [self.graph("logp", self.model.logp), *self.output_vars()]
            )
        return self._shared.model_digest

    def fingerprint(self, Bundle: type, space: ModelSpace) -> str:
        """sha256 of the bundle type, its space, and the model's graph and data."""
        digest = hashlib.sha256()
        digest.update(repr(registry_key(Bundle)).encode())
        digest.update(repr(space).encode())
        digest.update(self.model_digest().encode())
        return digest.hexdigest()
