"""Inference, summary and the forecasting methods on ModelResults."""
import numpy as np
import pytest
import scipy.stats
from arch.univariate import ARX, GARCH, Normal

from arimagarch import ARMAGARCH, simulate
from arimagarch._forecasting import forecast_mean, forecast_variance
from arimagarch.results import PredictionResults

AR_PARAMS = (0.1, 0.05, 0.2, 0.1, 0.7)
ORDER = (1, 0, 1, 1)


# --- inference ---

def test_information_criteria(result, y):
    k, ll = 5, result.log_likelihood
    assert result.aic == pytest.approx(2 * k - 2 * ll)
    assert result.bic == pytest.approx(k * np.log(len(y)) - 2 * ll)


def test_z_p_and_confidence_intervals_are_consistent(result):
    z = result.params / result.std_errors
    np.testing.assert_allclose(result.zvalues, z)
    np.testing.assert_allclose(result.pvalues, 2 * scipy.stats.norm.sf(np.abs(z)), atol=1e-12)
    lower, upper = result.conf_int(0.05).T
    np.testing.assert_allclose((lower + upper) / 2, result.params)
    np.testing.assert_allclose(upper - lower, 2 * 1.959964 * result.std_errors, rtol=1e-6)


def test_wider_confidence_level_gives_wider_interval(result):
    assert np.all(np.diff(result.conf_int(0.01)) > np.diff(result.conf_int(0.10)))


def test_standard_errors_match_arch():
    y = simulate(5000, AR_PARAMS, ORDER, seed=0)
    res = ARMAGARCH(y, ORDER).fit(optimized=False)
    other = ARX(y, lags=1, volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False)
    const, phi, omega, alpha, beta = other.fit(disp="off", cov_type="classic").std_err
    np.testing.assert_allclose(res.std_errors, [const, omega, phi, alpha, beta], rtol=0.05)


def test_confidence_intervals_have_nominal_coverage():
    """200 samples: the 95% intervals should cover the truth about 95% of the time."""
    hits = []
    for seed in range(200):
        try:
            res = ARMAGARCH(simulate(2000, AR_PARAMS, ORDER, seed=seed), ORDER).fit(optimized=False)
        except RuntimeError:  # about 1 sample in 1,000 fails the line search at the optimum
            continue
        lower, upper = res.conf_int().T
        hits.append((lower <= AR_PARAMS) & (AR_PARAMS <= upper))
    assert len(hits) >= 198
    coverage = np.mean(hits, axis=0)
    assert np.all((coverage > 0.88) & (coverage < 0.99)), coverage


def test_summary_lists_every_parameter(result):
    text = str(result.summary())
    for name in ["μ", "ω", "φ1", "α1", "β1", "AIC", "BIC", "Log Likelihood"]:
        assert name in text


def test_coefficient_names_follow_parameter_order():
    y = simulate(5000, (0.1, 0.05, 0.3, 0.1, 0.3, 0.05, 0.08, 0.7), (2, 1, 1, 2), seed=0)
    res = ARMAGARCH(y, (2, 1, 1, 2)).fit(optimized=False)
    assert res._coef_names == ["μ", "ω", "φ1", "φ2", "θ1", "α1", "α2", "β1"]


# --- forecasting ---

def test_forecast_recursions_match_arch(y):
    """Same parameters and same history in, same mean and variance path out."""
    fit = ARX(y, lags=1, volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False).fit(disp="off")
    const, phi, omega, alpha, beta = fit.params
    phis, none = np.array([phi]), np.array([])
    theirs = fit.forecast(horizon=10)

    mean = forecast_mean(const, phis, none, y, np.array([0.0]), 10)
    var = forecast_variance(phis, none, omega, np.array([alpha]), np.array([beta]),
                            fit.resid[-1:], fit.conditional_volatility[-1:] ** 2, 10)
    np.testing.assert_allclose(mean, theirs.mean.values[-1], rtol=1e-8)
    np.testing.assert_allclose(var, theirs.variance.values[-1], rtol=1e-8)


def test_simulated_forecast_agrees_with_analytic(result):
    result.model._dist_obj.random_state = np.random.default_rng(0)
    analytic, simulated = result.get_forecast(5, "analytic"), result.get_forecast(5, "simulation", 5000)
    np.testing.assert_allclose(simulated.predicted_mean, analytic.predicted_mean, atol=0.04)
    np.testing.assert_allclose(simulated.var_pred_mean, analytic.var_pred_mean, rtol=0.12)
    np.testing.assert_allclose(simulated.conf_int(), analytic.conf_int(), atol=0.1)


def test_forecast_and_get_forecast_agree(result):
    np.testing.assert_array_equal(result.forecast(5, "analytic"), result.get_forecast(5, "analytic").predicted_mean)


@pytest.mark.parametrize("method", ["forecast", "get_forecast"])
def test_unknown_forecast_method_is_rejected(result, method):
    with pytest.raises(ValueError, match="Unknown method"):
        getattr(result, method)(5, "magic")


def test_prediction_interval_from_variance_and_from_paths():
    np.testing.assert_allclose(
        PredictionResults(np.zeros(1), np.ones(1)).conf_int(0.05), [[-1.959964, 1.959964]], rtol=1e-6)
    paths = np.arange(101.0)[:, None]
    np.testing.assert_allclose(PredictionResults(paths.mean(0), sims=paths).conf_int(0.10), [[5, 95]])


@pytest.mark.parametrize("order", [(0, 0, 1, 1), (0, 1, 1, 1)], ids=str)
@pytest.mark.parametrize("method", ["analytic", "simulation"])
def test_forecast_without_ar_terms(y, order, method):
    res = ARMAGARCH(y, order).fit(optimized=False)
    assert res.get_forecast(5, method, 10).predicted_mean.shape == (5,)


def test_forecast_history_matches_the_fitted_parameters(y):
    model = ARMAGARCH(y, ORDER)
    model.fit(optimized=False)
    used = model._sigma2.copy()
    model._get_loglikelihood(model.params_est, optimized=False, grad_method="numerical")
    np.testing.assert_allclose(used, model._sigma2, rtol=1e-10)
