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
import pytensor.tensor as pt
import pytest
import scipy.special

from pytensor import config, function
from pytensor.tensor.random.basic import multinomial
from pytensor.xtensor import as_xtensor
from scipy import interpolate

import pymc as pm

from pymc.distributions import Discrete
from pymc.distributions.dist_math import (
    SplineWrapper,
    check_parameters,
    clipped_beta_rvs,
    factln,
    i0e,
    logpow,
    multigammaln,
    normal_lccdf,
    normal_lcdf,
)
from pymc.logprob.utils import ParameterValueError
from pymc.pytensorf import floatX
from tests.helpers import verify_grad


@pytest.mark.parametrize(
    "conditions, succeeds",
    [
        ([], True),
        ([True], True),
        ([pt.ones(10)], True),
        ([pt.ones(10), 5 * pt.ones(101)], True),
        ([np.ones(10), 5 * pt.ones(101)], True),
        ([np.ones(10), True, 5 * pt.ones(101)], True),
        ([np.array([1, 2, 3]), True, 5 * pt.ones(101)], True),
        ([False], False),
        ([pt.zeros(10)], False),
        ([True, False], False),
        ([np.array([0, -1]), pt.ones(60)], False),
        ([np.ones(10), False, 5 * pt.ones(101)], False),
    ],
)
def test_check_parameters(conditions, succeeds):
    ret = check_parameters(1, *conditions, msg="parameter check msg")
    if succeeds:
        assert ret.eval()
    else:
        with pytest.raises(ParameterValueError, match="^parameter check msg*"):
            ret.eval()


def test_check_parameters_shape():
    conditions = [True, pt.ones(10), pt.ones(5)]
    assert check_parameters(1, *conditions).eval().shape == ()


def test_check_parameters_xtensor():
    expr = as_xtensor(np.array([1.0, 2.0]), dims=("batch",))

    ret = check_parameters(expr, expr > 0, msg="parameter check msg")
    assert ret.dims == ("batch",)
    np.testing.assert_array_equal(ret.eval(), [1.0, 2.0])

    with pytest.raises(ParameterValueError, match="^parameter check msg*"):
        check_parameters(expr, expr < 2, msg="parameter check msg").eval()


class MultinomialA(Discrete):
    rv_op = multinomial

    @classmethod
    def dist(cls, n, p, *args, **kwargs):
        return super().dist([n, p], **kwargs)

    def logp(value, n, p):
        return check_parameters(
            factln(n) - factln(value).sum() + (value * pt.log(p)).sum(),
            value >= 0,
            0 <= p,
            p <= 1,
            pt.isclose(p.sum(), 1),
        )


class MultinomialB(Discrete):
    rv_op = multinomial

    @classmethod
    def dist(cls, n, p, *args, **kwargs):
        return super().dist([n, p], **kwargs)

    def logp(value, n, p):
        return check_parameters(
            factln(n) - factln(value).sum() + (value * pt.log(p)).sum(),
            pt.all(value >= 0),
            pt.all(0 <= p),
            pt.all(p <= 1),
            pt.isclose(p.sum(), 1),
        )


def test_logpow():
    x, m = pt.dscalars("x", "m")
    fn = function([x, m], logpow(x, m))

    assert fn(2.0, 3.0) == 2.0794415416798357
    assert fn(0.0, 0.0) == 0.0  # x ** 0 == 1 for any x
    assert fn(2.0, 0.0) == 0.0
    assert fn(0.0, 3.0) == -np.inf
    assert fn(0.0, -3.0) == -np.inf  # +inf in exact math, -inf at the edge of the support


def test_logpow_underflowed_base():
    """Check logpow does not discard a base that PyTensor can stabilize.

    Both bases below collapse to exactly zero -- exp(-800) by underflow and
    1 - sigmoid(800) by cancellation -- but their logs are rewritten into -800
    either way, so the result is representable and must not be diverted to the
    guard's +-inf.
    """
    a, m = pt.dscalars("a", "m")
    exp_fn = function([a, m], logpow(pt.exp(a), m))
    sigmoid_fn = function([a, m], logpow(1 - pt.sigmoid(a), m))

    for fn, a_val in ((exp_fn, -800.0), (sigmoid_fn, 800.0)):
        assert fn(a_val, 3.0) == -2400.0
        assert fn(a_val, -3.0) == 2400.0
        assert fn(a_val, 0.0) == 0.0


def test_logpow_stabilization_reaches_logp():
    """Check the stabilized form survives in the distributions that build on logpow.

    Poisson and Binomial reach it through their parameters, Gamma through a value
    that underflows (and with alpha < 1, so a negative exponent).
    """
    a = pt.dscalar("a")

    poisson = pm.logp(pm.Poisson.dist(mu=pt.exp(a)), 3)
    np.testing.assert_allclose(poisson.eval({a: -800.0}), -2401.791759469228)

    binomial = pm.logp(pm.Binomial.dist(n=10, logit_p=a), 1)
    np.testing.assert_allclose(binomial.eval({a: 800.0}), -7197.697414907006)

    gamma = pm.logp(pm.Gamma.dist(alpha=0.5, beta=1.0), pt.exp(a))
    np.testing.assert_allclose(gamma.eval({a: -800.0}), 399.4276350736618)


@pytest.mark.parametrize("lower", [True, False])
def test_normal_lcdf_lccdf(lower):
    x = pt.dvector("x")
    y = normal_lcdf(0, 1, x) if lower else normal_lccdf(0, 1, x)
    fn = function([x], [y, pt.grad(y.sum(), x)])
    z = np.array([-30.0, -10.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 10.0, 30.0])
    value, grad = fn(z)

    s = 1 if lower else -1
    expected = scipy.special.log_ndtr(s * z)
    np.testing.assert_allclose(value, expected, rtol=1e-13)
    np.testing.assert_allclose(
        grad, s * np.exp(-(z**2) / 2 - np.log(2 * np.pi) / 2 - expected), rtol=1e-12
    )


@pytest.mark.parametrize("lower", [True, False])
def test_normal_lcdf_lccdf_nonfinite_grad(lower):
    mu, sigma, x = pt.dscalars("mu", "sigma", "x")
    y = normal_lcdf(mu, sigma, x) if lower else normal_lccdf(mu, sigma, x)
    fn = function([mu, sigma, x], [y, *pt.grad(y, [mu, sigma, x])])

    # +inf for lcdf (and -inf for lccdf) has value 0; the opposite inf has value -inf.
    val_pos, dmu_pos, dsig_pos, dx_pos = fn(0.0, 1.0, np.inf)
    val_neg, dmu_neg, dsig_neg, dx_neg = fn(0.0, 1.0, -np.inf)
    if lower:
        assert val_pos == 0.0
        assert val_neg == -np.inf
    else:
        assert val_pos == -np.inf
        assert val_neg == 0.0
    np.testing.assert_array_equal([dmu_pos, dsig_pos, dx_pos], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal([dmu_neg, dsig_neg, dx_neg], [0.0, 0.0, 0.0])

    # NaN inputs must still propagate NaN to both value and gradients.
    val_nan, dmu_nan, dsig_nan, dx_nan = fn(0.0, 1.0, np.nan)
    assert np.all(np.isnan([val_nan, dmu_nan, dsig_nan, dx_nan]))

    # Finite inputs remain unaffected.
    val_fin, dmu_fin, dsig_fin, dx_fin = fn(0.0, 1.0, 1.0)
    s = 1 if lower else -1
    expected = scipy.special.log_ndtr(s * 1.0)
    expected_dx = s * np.exp(-0.5 - np.log(2 * np.pi) / 2 - expected)
    np.testing.assert_allclose(val_fin, expected, rtol=1e-13)
    np.testing.assert_allclose(
        [dmu_fin, dsig_fin, dx_fin],
        [-expected_dx, -expected_dx, expected_dx],
        rtol=1e-12,
    )


def test_multinomial_check_parameters():
    x = np.array([1, 5])
    n = x.sum()

    with pm.Model() as modelA:
        p_a = pm.Dirichlet("p", floatX(np.ones(2)))
        MultinomialA("x", n, p_a, observed=x)

    with pm.Model() as modelB:
        p_b = pm.Dirichlet("p", floatX(np.ones(2)))
        MultinomialB("x", n, p_b, observed=x)

    assert np.isclose(
        modelA.compile_logp()({"p_simplex__": [0]}), modelB.compile_logp()({"p_simplex__": [0]})
    )


class TestSplineWrapper:
    def test_grad(self):
        x = np.linspace(0, 1, 100)
        y = x * x
        spline = SplineWrapper(interpolate.InterpolatedUnivariateSpline(x, y, k=1))
        verify_grad(spline, [0.5])

    def test_hessian(self):
        x = np.linspace(0, 1, 100)
        y = x * x
        spline = SplineWrapper(interpolate.InterpolatedUnivariateSpline(x, y, k=1))
        x_var = pt.dscalar("x")
        (g_x,) = pt.grad(spline(x_var), [x_var])
        with pytest.raises(NotImplementedError):
            pt.grad(g_x, [x_var])


class TestI0e:
    def test_grad(self):
        verify_grad(i0e, [0.5])
        verify_grad(i0e, [-2.0])
        verify_grad(i0e, [[0.5, -2.0]])
        verify_grad(i0e, [[[0.5, -2.0]]])


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_clipped_beta_rvs(dtype):
    # Verify that the samples drawn from the beta distribution are never
    # equal to zero or one (issue #3898)
    values = clipped_beta_rvs(0.01, 0.01, size=1000000, dtype=dtype)
    assert not (np.any(values == 0) or np.any(values == 1))


def check_vals(fn1, fn2, *args):
    v = fn1(*args)
    np.testing.assert_allclose(v, fn2(*args), atol=1e-6 if v.dtype == np.float64 else 1e-4)


def test_multigamma():
    x = pt.vector("x", shape=(1,))
    p = pt.scalar("p")

    xvals = [np.array([v], dtype=config.floatX) for v in [0.1, 2, 5, 10, 50, 100]]

    multigammaln_ = function([x, p], multigammaln(x, p), mode="FAST_COMPILE")

    def ref_multigammaln(a, b):
        return np.array(scipy.special.multigammaln(a[0], b), config.floatX)

    for p in [0, 1, 2, 3, 4, 100]:
        for x in xvals:
            if np.all(x > 0.5 * (p - 1)):
                check_vals(multigammaln_, ref_multigammaln, x, p)
