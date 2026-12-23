import numpy as np
import pytest

from arimagarch import simulate
from reference import reference_filter


def test_same_seed_same_series():
    args = (200, (0.1, 0.05, 0.2, 0.1, 0.7), (1, 0, 1, 1))
    np.testing.assert_array_equal(simulate(*args, seed=1), simulate(*args, seed=1))
    assert not np.array_equal(simulate(*args, seed=1), simulate(*args, seed=2))


@pytest.mark.parametrize("order, params", [
    ((0, 0, 0, 0), (0.1, 0.5)),
    ((1, 0, 1, 1), (0.1, 0.05, 0.2, 0.1, 0.7)),
    ((2, 1, 1, 2), (0.1, 0.05, 0.3, 0.1, 0.2, 0.05, 0.1, 0.6)),
], ids=str)
def test_length(order, params):
    assert simulate(123, params, order).shape == (123,)


def test_moments_match_theory():
    mu, omega, phi, alpha, beta = 0.1, 0.05, 0.5, 0.1, 0.7
    y = simulate(200_000, (mu, omega, phi, alpha, beta), (1, 0, 1, 1), seed=0)
    assert y.mean() == pytest.approx(mu / (1 - phi), abs=0.01)
    assert y.var() == pytest.approx(omega / (1 - alpha - beta) / (1 - phi**2), rel=0.03)


def test_standardised_residuals_are_white():
    """Filtering with the true parameters must give back iid N(0, 1) noise. This fails if
    simulate() and the likelihood disagree about parameter order or signs."""
    order, params = (1, 1, 1, 2), (0.1, 0.05, 0.4, 0.3, 0.05, 0.15, 0.6)
    y = simulate(20_000, params, order, seed=0)
    eps, sigma2, _ = reference_filter(y, order, params, y.var())
    z = (eps / np.sqrt(sigma2))[100:]
    assert z.mean() == pytest.approx(0, abs=0.03)
    assert z.std() == pytest.approx(1, abs=0.02)
    for x in (z, z**2):
        assert abs(np.corrcoef(x[1:], x[:-1])[0, 1]) < 0.03
