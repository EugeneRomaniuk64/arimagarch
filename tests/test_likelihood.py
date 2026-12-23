"""C log-likelihood against a plain Python reference and against arch."""
import itertools

import numpy as np
import pytest
from arch.univariate import ARX, GARCH, Normal

from arimagarch import ARMAGARCH, _arimagarch
from reference import make_params, reference_filter

SPECIALISED = list(itertools.product([0, 1], repeat=4))
GENERIC = [(2, 0, 1, 1), (0, 2, 1, 1), (1, 1, 2, 1), (1, 1, 1, 2), (2, 1, 1, 2), (3, 2, 2, 3), (5, 5, 1, 1)]
# These orders share a dispatch key (n*1000 + m*100 + p*10 + q) with a different order
COLLIDING = [(0, 10, 0, 0), (0, 10, 1, 1), (0, 0, 10, 0), (0, 0, 0, 10), (1, 0, 0, 10), (0, 1, 0, 10)]


def neg_ll(model, params, optimized=False):
    return model._get_loglikelihood(params, optimized=optimized, grad_method="numerical")


@pytest.mark.parametrize("order", SPECIALISED + GENERIC, ids=str)
def test_exact_kernel_matches_reference(y, order):
    """Covers all 16 unrolled kernels and the generic fallback."""
    model, params = ARMAGARCH(y, order), make_params(order)
    eps, sigma2, ll = reference_filter(y, order, params, y.var())

    assert -neg_ll(model, params) == pytest.approx(ll, rel=1e-11)
    pad = max(order)
    np.testing.assert_allclose(model._epsilon[pad:], eps, atol=1e-11)
    np.testing.assert_allclose(model._sigma2[pad:], sigma2, rtol=1e-11)


@pytest.mark.parametrize("order", SPECIALISED + GENERIC, ids=str)
def test_fast_log_error_is_bounded(y, order):
    """fast_log truncates 2*atanh(z), |z| <= 1/3, after z^5, so it is low by at most
    1.44e-4, i.e. at most 7.2e-5 of log-likelihood per observation."""
    model, params = ARMAGARCH(y, order), make_params(order)
    exact, fast = neg_ll(model, params), neg_ll(model, params, optimized=True)
    assert -1e-8 <= exact - fast <= 7.2e-5 * len(y)


@pytest.mark.parametrize("order", COLLIDING, ids=str)
def test_order_ten_uses_the_right_kernel(y, order):
    model, params = ARMAGARCH(y, order), make_params(order)
    _, _, ll = reference_filter(y, order, params, y.var())
    assert -neg_ll(model, params) == pytest.approx(ll, rel=1e-11)


@pytest.mark.parametrize("order", [(1, 0, 1, 1), (2, 1, 1, 2)], ids=str)
@pytest.mark.parametrize("optimized", [True, False])
def test_non_positive_variance_returns_sentinel(y, order, optimized):
    params = make_params(order)
    params[1] = -10.0
    assert neg_ll(ARMAGARCH(y, order), params, optimized) == 1e15


def test_evaluation_is_repeatable(y):
    """The work buffers are reused, so nothing may leak between calls."""
    model, params = ARMAGARCH(y, (1, 1, 1, 1)), make_params((1, 1, 1, 1))
    first = neg_ll(model, params)
    neg_ll(model, params * 1.3)
    assert neg_ll(model, params) == first


def test_kernel_reproduces_arch_likelihood(y):
    """Given arch's own start-up values, the C kernel must return arch's likelihood."""
    fit = ARX(y, lags=1, volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False).fit(disp="off")
    const, phi, omega, alpha, beta = fit.params
    resid = y[1:] - const - phi * y[:-1]
    backcast = fit.model.volatility.backcast(fit.model.resids(fit.model.starting_values()))

    # Observation 0 only supplies y_{t-1}; both variance lags start at the backcast
    eps, sigma2 = np.zeros(len(y)), np.zeros(len(y))
    eps[0], sigma2[0] = np.sqrt(backcast), backcast
    ll = _arimagarch.log_likelihood(
        y, len(y), 1, np.array([1, 0, 1, 1], dtype=np.int32),
        np.array([const, omega, phi, alpha, beta]), eps, sigma2, False,
    )
    assert ll == pytest.approx(fit.loglikelihood, rel=1e-10)
    np.testing.assert_allclose(eps[1:], resid, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(sigma2[1:]), fit.conditional_volatility[1:], rtol=1e-10)
