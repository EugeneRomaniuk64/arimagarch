"""Estimation: closed-form cases, parameter recovery, agreement with other packages."""
import numpy as np
import pandas as pd
import pytest
from arch.univariate import ARX, GARCH, Normal
from statsmodels.tsa.arima.model import ARIMA

from arimagarch import ARMAGARCH, simulate

AR_PARAMS = (0.1, 0.05, 0.2, 0.1, 0.7)


def fit(y, order, **kwargs):
    return ARMAGARCH(y, order).fit(**{"optimized": False, **kwargs})


def exact_ll(y, order, params):
    return -ARMAGARCH(y, order)._get_loglikelihood(params, optimized=False, grad_method="numerical")


# --- cases with a known answer ---

def test_white_noise_is_sample_mean_and_variance(y):
    np.testing.assert_allclose(fit(y, (0, 0, 0, 0)).params, [y.mean(), y.var()], rtol=1e-5)


def test_pure_ar_is_least_squares(y):
    """Gaussian AR with constant variance and y_0 = 0 is OLS on the zero-padded lag."""
    X = np.column_stack([np.ones(len(y)), np.concatenate([[0.0], y[:-1]])])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    mu, omega, phi = fit(y, (1, 0, 0, 0)).params
    np.testing.assert_allclose([mu, phi], coef, rtol=1e-4)
    assert omega == pytest.approx(np.mean((y - X @ coef) ** 2), rel=1e-4)


# --- parameter recovery ---

@pytest.mark.parametrize("order, params", [
    ((1, 0, 1, 1), AR_PARAMS),
    ((0, 1, 1, 1), (0.1, 0.05, 0.4, 0.1, 0.8)),
    ((1, 1, 1, 1), (0.1, 0.05, 0.5, 0.3, 0.1, 0.8)),
    ((2, 0, 1, 1), (0.1, 0.05, 0.4, 0.2, 0.1, 0.8)),
    ((1, 0, 0, 2), (0.1, 0.05, 0.3, 0.2, 0.3)),
], ids=str)
def test_recovers_true_parameters(order, params):
    """Every estimate within 4 standard errors of the truth on a long sample."""
    res = fit(simulate(20_000, params, order, seed=1), order)
    assert np.all(np.isfinite(res.std_errors))
    assert np.all(np.abs(res.params - params) < 4 * res.std_errors)


# --- agreement with established packages ---

@pytest.mark.parametrize("seed", range(5))
def test_matches_arch(seed):
    """The packages differ only in how they start the recursion, so on 5,000 points the
    estimates agree to a small fraction of a standard error."""
    y = simulate(5000, AR_PARAMS, (1, 0, 1, 1), seed=seed)
    res = fit(y, (1, 0, 1, 1))
    other = ARX(y, lags=1, volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False).fit(disp="off")
    const, phi, omega, alpha, beta = other.params
    theirs = np.array([const, omega, phi, alpha, beta])

    assert np.all(np.abs(res.params - theirs) < 0.2 * res.std_errors)
    assert exact_ll(y, (1, 0, 1, 1), res.params) >= exact_ll(y, (1, 0, 1, 1), theirs) - 1e-6


def test_pure_arma_matches_statsmodels():
    y = simulate(5000, (0.1, 1.0, 0.5, 0.3), (1, 1, 0, 0), seed=2)
    mu, omega, phi, theta = fit(y, (1, 1, 0, 0)).params
    mean, ar, ma, var = ARIMA(y, order=(1, 0, 1)).fit().params
    # statsmodels reports the process mean, this library the intercept
    np.testing.assert_allclose([mu / (1 - phi), phi, theta, omega], [mean, ar, ma, var], atol=2e-3)


# --- options ---

def test_numerical_and_analytic_gradients_agree(y):
    a, b = fit(y, (1, 0, 1, 1)), fit(y, (1, 0, 1, 1), grad_method="numerical")
    np.testing.assert_allclose(a.params, b.params, atol=1e-3)


@pytest.mark.filterwarnings("ignore:Could not compute covariance")
def test_numerical_and_analytic_standard_errors_agree(y):
    a, b = fit(y, (1, 0, 1, 1)), fit(y, (1, 0, 1, 1), grad_method="numerical")
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=0.02)


def test_custom_start_reaches_the_same_optimum(y):
    res = fit(y, (1, 0, 1, 1), init_params=[0.0, 0.05, 0.1, 0.1, 0.7])
    np.testing.assert_allclose(res.params, fit(y, (1, 0, 1, 1)).params, atol=1e-3)


@pytest.mark.filterwarnings("ignore:Could not compute covariance")
def test_custom_bounds_are_respected(y):
    bounds = [(None, None), (1e-6, None), (0.5, 0.9), (1e-6, 0.3), (1e-6, 0.5)]
    res = fit(y, (1, 0, 1, 1), bounds=bounds, init_params=[0.1, 0.1, 0.6, 0.1, 0.3])
    assert 0.5 <= res.params[2] <= 0.9
    assert res.params[4] <= 0.5


@pytest.mark.parametrize("convert", [list, pd.Series, lambda y: y.astype(np.float32)],
                         ids=["list", "Series", "float32"])
def test_accepts_common_input_types(y, convert):
    np.testing.assert_allclose(fit(convert(y), (1, 0, 1, 1)).params, fit(y, (1, 0, 1, 1)).params, atol=1e-3)


def test_unknown_distribution_is_rejected(y):
    with pytest.raises(ValueError, match="Unknown distribution"):
        ARMAGARCH(y, (1, 0, 1, 1), dist="t")


def test_nan_data_raises_instead_of_returning_a_fit(y):
    bad = y.copy()
    bad[500] = np.nan
    with pytest.raises(RuntimeError, match="converge"):
        fit(bad, (1, 0, 1, 1))


# --- robustness ---

def test_exact_log_converges_on_every_sample():
    for seed in range(40):
        fit(simulate(1000, AR_PARAMS, (1, 0, 1, 1), seed=seed), (1, 0, 1, 1))


def test_default_settings_converge_on_every_sample():
    for seed in range(40):
        ARMAGARCH(simulate(1000, AR_PARAMS, (1, 0, 1, 1), seed=seed), (1, 0, 1, 1)).fit()


@pytest.mark.filterwarnings("ignore:Could not compute covariance")
@pytest.mark.xfail(strict=True, reason="badly scaled data: the optimizer stops early yet reports success")
def test_fit_is_scale_equivariant():
    """Returns in decimals must give the same model as returns in percent."""
    for seed in range(10):
        y = simulate(1000, AR_PARAMS, (1, 0, 1, 1), seed=seed)
        params = fit(y / 100, (1, 0, 1, 1)).params * [100, 100**2, 1, 1, 1]
        best = fit(y, (1, 0, 1, 1)).params
        assert exact_ll(y, (1, 0, 1, 1), params) > exact_ll(y, (1, 0, 1, 1), best) - 0.1


@pytest.mark.xfail(strict=True, reason="pre-sample y is 0, which acts as an outlier when the mean is not near 0")
def test_ar_coefficient_does_not_depend_on_the_level(y):
    assert fit(y + 100, (1, 0, 1, 1)).params[2] == pytest.approx(fit(y, (1, 0, 1, 1)).params[2], abs=0.02)


def test_refitting_does_not_change_earlier_results(y):
    model = ARMAGARCH(y, (1, 0, 1, 1))
    first = model.fit(optimized=False)
    expected = model.params_est.copy()
    model.params_est = expected + 1.0  # what a second fit() does
    np.testing.assert_array_equal(first.params, expected)
