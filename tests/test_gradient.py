"""Analytic gradient against central differences of the exact likelihood."""
import itertools

import numpy as np
import pytest

from arimagarch import ARMAGARCH
from reference import make_params

ORDERS = list(itertools.product([0, 1], repeat=4)) + [
    (2, 0, 1, 1), (0, 2, 1, 1), (1, 1, 2, 1), (1, 1, 1, 2), (2, 1, 1, 2), (3, 2, 2, 3),
]


def objective(model, params):
    return model._get_loglikelihood(params, optimized=False, grad_method="numerical")


def gradient(model, params):
    return model._get_loglikelihood(params, optimized=False, grad_method="analytic")[1]


@pytest.mark.parametrize("order", ORDERS, ids=str)
def test_matches_central_differences(y, order):
    model, params = ARMAGARCH(y, order), make_params(order)
    numerical = np.empty(len(params))
    for i in range(len(params)):
        step = np.zeros(len(params))
        step[i] = 1e-5 * abs(params[i])
        numerical[i] = (objective(model, params + step) - objective(model, params - step)) / (2 * step[i])
    np.testing.assert_allclose(gradient(model, params), numerical, rtol=1e-5, atol=1e-3)


def test_gradient_call_returns_the_same_likelihood(y):
    model, params = ARMAGARCH(y, (1, 1, 1, 1)), make_params((1, 1, 1, 1))
    ll, _ = model._get_loglikelihood(params, optimized=False, grad_method="analytic")
    assert ll == objective(model, params)


def test_gradient_does_not_accumulate_between_calls(y):
    model, params = ARMAGARCH(y, (1, 1, 1, 1)), make_params((1, 1, 1, 1))
    np.testing.assert_array_equal(gradient(model, params), gradient(model, params))


def test_gradient_vanishes_at_the_optimum(y):
    model = ARMAGARCH(y, (1, 0, 1, 1))
    model.fit(optimized=False)
    assert np.abs(gradient(model, model.params_est)).max() < 0.05  # vs. O(100) away from it
