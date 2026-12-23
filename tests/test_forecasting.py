import numpy as np
import pytest
import scipy.stats

from arimagarch._forecasting import forecast_mean, forecast_variance, simulate_forecast, psi_weights


class TestPsiWeights:
    def test_arma11_matches_closed_form(self):
        """ARMA(1,1): substituting the recursion into itself by hand gives
        psi_j = phi^(j-1) * (phi + theta) for j >= 1, psi_0 = 1 -- the
        theta contribution only ever enters once (q=1), after which each
        step is pure phi-decay."""
        phi, theta = 0.3, 0.5
        psis = psi_weights(np.array([phi]), np.array([theta]), 4)
        expected = np.array([1, phi + theta, phi*(phi+theta), phi**2*(phi+theta)])
        
        np.testing.assert_allclose(psis, expected)
        
    def test_pure_ar1_reduces_to_geometric_decay(self):
        """Pure AR(1), no MA: the textbook MA(∞) expansion of an AR(1) is
        y_t = sum_j phi^j * eps_{t-j}, i.e. psi_j = phi^j exactly. Also
        the simplest possible case to sanity-check the recursion's base
        behavior when there's no MA term to seed it."""
        phi = 0.6
        psis = psi_weights(np.array([phi]), np.array([]), 5)
        expected = phi ** np.arange(5)
        np.testing.assert_allclose(psis, expected)

    def test_arma21_general_case(self):
        """ARMA(2,1): p > 1 and q > 0 simultaneously, exercising the
        multi-lag AR feedback loop (psi_j depending on more than one
        prior psi) which the ARMA(1,1) case above can't distinguish from
        a simpler single-lag recursion. Expected values hand-derived via
        the same substitution method as the ARMA(1,1) case."""
        psis = psi_weights(np.array([0.3, 0.1]), np.array([0.5]), 4)
        np.testing.assert_allclose(psis, [1.0, 0.8, 0.34, 0.182])



class TestForecastMean:

    def test_ar1_matches_hand_computation(self):
        """AR(1), no MA: y_t = mu + phi*y_{t-1}. Fully deterministic, easy
        to verify by hand for a few steps."""
        mu, phi = 0.5, 0.4
        y_hist = np.array([2.0])
        eps_hist = np.array([])

        result = forecast_mean(mu, np.array([phi]), np.array([]), y_hist, eps_hist, steps=3)

        y1 = mu + phi * y_hist[-1]
        y2 = mu + phi * y1
        y3 = mu + phi * y2
        np.testing.assert_allclose(result, [y1, y2, y3])

    def test_arma11_matches_hand_computation(self):
        """ARMA(1,1): first step uses the real last residual (MA term
        active); from the second step on, the MA term should vanish
        since eps beyond history is 0 by construction."""
        mu, phi, theta = 0.1, 0.3, 0.5
        y_hist = np.array([1.0])
        eps_hist = np.array([0.2])

        result = forecast_mean(mu, np.array([phi]), np.array([theta]), y_hist, eps_hist, steps=3)

        y1 = mu + phi * y_hist[-1] + theta * eps_hist[-1]   # real eps used once
        y2 = mu + phi * y1                                   # eps term is 0 from here on
        y3 = mu + phi * y2
        np.testing.assert_allclose(result, [y1, y2, y3])

    def test_pure_ma_uses_history_only_at_first_step(self):
        """Pure MA(1), no AR: y_t = mu + theta*eps_{t-1}. Only the first
        forecast step should differ from mu; everything after should
        collapse to a flat mu, since eps_hist is exhausted after 1 step."""
        mu, theta = 1.0, 0.6
        eps_hist = np.array([0.4])

        result = forecast_mean(mu, np.array([]), np.array([theta]), np.array([]), eps_hist, steps=4)

        expected_first = mu + theta * eps_hist[-1]
        np.testing.assert_allclose(result[0], expected_first)
        np.testing.assert_allclose(result[1:], [mu, mu, mu])

    def test_zero_ar_ma_returns_flat_mu(self):
        """ARMA(0,0): with no AR/MA terms at all, every forecast should
        just be the constant mu."""
        mu = 0.75
        result = forecast_mean(mu, np.array([]), np.array([]), np.array([]), np.array([]), steps=5)
        np.testing.assert_allclose(result, np.full(5, mu))

    def test_output_length_matches_steps(self):
        result = forecast_mean(
            mu=0.0, phis=np.array([0.5]), thetas=np.array([0.2]),
            y_hist=np.array([1.0, 2.0]), eps_hist=np.array([0.1]), steps=7,
        )
        assert result.shape == (7,)

    def test_higher_order_ar_uses_correct_lags(self):
        """AR(2): regression test that the lag indexing (t_y - j - 1) picks
        up y_{t-1} and y_{t-2} correctly, not some off-by-one variant."""
        mu = 0.0
        phis = np.array([0.5, 0.2])
        y_hist = np.array([10.0, 20.0])  # [..., y_{T-1}, y_T]

        result = forecast_mean(mu, phis, np.array([]), y_hist, np.array([]), steps=2)

        y1 = mu + phis[0] * y_hist[-1] + phis[1] * y_hist[-2]  # phi1*y_T + phi2*y_{T-1}
        y2 = mu + phis[0] * y1 + phis[1] * y_hist[-1]           # phi1*y1 + phi2*y_T
        np.testing.assert_allclose(result, [y1, y2])


class TestForecastVariance:

    def test_zero_garch_params_reduces_to_flat_variance(self):
        """alpha=beta=0 -> sigma2 stays flat at omega for every horizon,
        so the forecast variance should reduce to the pure-ARMA formula
        omega * cumsum(psi_j^2). This is the collapse test that would have
        caught the historical 'double-counting omega' and 'alpha/beta
        array mixup' bugs.
        """
        phis, thetas = np.array([0.3]), np.array([])
        omega = 2.0
        steps = 5

        variance = forecast_variance(
            phis, thetas, omega,
            alphas=np.array([0.0]), betas=np.array([0.0]),
            eps_hist=np.array([0.0]), sigma2_hist=np.array([omega]),
            steps=steps,
        )

        psis = psi_weights(phis, thetas, steps)
        expected = omega * np.cumsum(psis ** 2)
        np.testing.assert_allclose(variance, expected)

    def test_horizon_one_equals_first_garch_step(self):
        """At h=1 the forecast error is exactly eps_{T+1} (psi_0=1), so
        Var(y_{T+1} - yhat_{T+1}) must equal sigma^2_{T+1} exactly,
        regardless of the AR/MA structure."""
        phis, thetas = np.array([0.219]), np.array([])
        omega, alpha, beta = 0.0481, 0.0858, 0.6812
        eps_hist = np.array([0.66387245])
        sigma2_hist = np.array([0.19315132])

        variance = forecast_variance(
            phis, thetas, omega, np.array([alpha]), np.array([beta]),
            eps_hist, sigma2_hist, steps=1,
        )

        expected_sigma2_next = omega + alpha * eps_hist[-1] ** 2 + beta * sigma2_hist[-1]
        np.testing.assert_allclose(variance[0], expected_sigma2_next)

    def test_variance_is_nondecreasing_for_persistent_process(self):
        """For a stationary, positively-persistent GARCH process, forecast
        error variance should be non-decreasing in horizon (uncertainty
        compounds, then flattens toward the unconditional variance)."""
        phis, thetas = np.array([0.2]), np.array([])
        variance = forecast_variance(
            phis, thetas, omega=0.05,
            alphas=np.array([0.08]), betas=np.array([0.7]),
            eps_hist=np.array([0.3]), sigma2_hist=np.array([0.2]),
            steps=10,
        )
        assert np.all(np.diff(variance) >= -1e-12)  # allow tiny float noise

    def test_output_length_matches_steps(self):
        variance = forecast_variance(
            np.array([0.3]), np.array([]), 0.05, np.array([0.1]), np.array([0.6]),
            np.array([0.1]), np.array([0.2]), steps=6,
        )
        assert variance.shape == (6,)

    def test_converges_toward_unconditional_variance_path(self):
        """Sanity check on the underlying GARCH recursion (independent of
        the psi-weighting layer): with phi=0 (pure white noise mean), the
        forecast variance itself equals the GARCH variance path exactly,
        and should approach omega / (1 - alpha - beta) for large horizons."""
        omega, alpha, beta = 0.05, 0.1, 0.7
        variance = forecast_variance(
            np.array([0.0]), np.array([]), omega,
            np.array([alpha]), np.array([beta]),
            eps_hist=np.array([0.1]), sigma2_hist=np.array([0.15]),
            steps=200,
        )
        unconditional = omega / (1 - alpha - beta)
        np.testing.assert_allclose(variance[-1], unconditional, rtol=1e-3)



class TestSimulateForecast:

    def test_output_shape(self):
        sims = simulate_forecast(
            mu=0.0, phis=np.array([0.3]), thetas=np.array([]),
            omega=0.05, alphas=np.array([0.1]), betas=np.array([0.6]),
            y_hist=np.array([1.0]), eps_hist=np.array([0.1]), sigma2_hist=np.array([0.2]),
            steps=5, n_sims=50, dist=scipy.stats.norm(),
        )
        assert sims.shape == (50, 5)

    def test_paths_are_not_identical(self):
        """Regression test: an earlier version of simulate_forecast never
        added the contemporaneous shock eps_t into the ARMA mean equation,
        so every simulated path collapsed to the same deterministic
        sequence despite drawing different random z's each step. This
        guards against that bug reappearing."""
        sims = simulate_forecast(
            mu=0.0, phis=np.array([0.3]), thetas=np.array([]),
            omega=0.05, alphas=np.array([0.1]), betas=np.array([0.6]),
            y_hist=np.array([1.0]), eps_hist=np.array([0.1]), sigma2_hist=np.array([0.2]),
            steps=5, n_sims=10, dist=scipy.stats.norm(),
        )
        # at least one pair of paths must differ somewhere
        all_identical = all(
            np.allclose(sims[0], sims[i]) for i in range(1, sims.shape[0])
        )
        assert not all_identical

    def test_mean_converges_to_analytic_mean(self):
        """Law of large numbers: the average of many simulated paths should
        approach forecast_mean's closed-form output. Uses a fixed seed for
        reproducibility; atol is loose since this is a Monte Carlo check,
        not an exact equality."""
        rng = np.random.default_rng(0)
        dist = scipy.stats.norm()
        dist.random_state = rng

        mu, phis, thetas = 0.09, np.array([0.22]), np.array([])
        omega, alphas, betas = 0.05, np.array([0.09]), np.array([0.68])
        y_hist = np.array([0.5])
        eps_hist = np.array([0.1])
        sigma2_hist = np.array([0.2])
        steps = 5

        analytic_mean = forecast_mean(mu, phis, thetas, y_hist, eps_hist, steps)
        sims = simulate_forecast(
            mu, phis, thetas, omega, alphas, betas,
            y_hist, eps_hist, sigma2_hist, steps, n_sims=20_000, dist=dist,
        )

        np.testing.assert_allclose(sims.mean(axis=0), analytic_mean, atol=0.05)

    def test_std_converges_to_analytic_variance_under_zero_garch(self):
        """With alpha=beta=0 (flat, known variance), the simulated
        empirical std at each horizon should converge to
        sqrt(forecast_variance(...)) -- this isolates the simulation
        mechanics from any GARCH-specific compounding effects."""
        rng = np.random.default_rng(1)
        dist = scipy.stats.norm()
        dist.random_state = rng

        mu, phis, thetas = 0.0, np.array([0.3]), np.array([])
        omega = 1.0
        steps = 4

        analytic_var = forecast_variance(
            phis, thetas, omega, np.array([0.0]), np.array([0.0]),
            eps_hist=np.array([0.0]), sigma2_hist=np.array([omega]), steps=steps,
        )
        sims = simulate_forecast(
            mu, phis, thetas, omega, np.array([0.0]), np.array([0.0]),
            y_hist=np.array([0.0]), eps_hist=np.array([0.0]), sigma2_hist=np.array([omega]),
            steps=steps, n_sims=20_000, dist=dist,
        )

        np.testing.assert_allclose(sims.std(axis=0), np.sqrt(analytic_var), rtol=0.05)

    def test_zero_variance_process_is_deterministic(self):
        """Degenerate case: omega=0, alpha=beta=0, eps_hist=0 means sigma_t
        is always exactly 0, so every path should collapse to the same
        deterministic ARMA mean forecast regardless of the (unused) random
        draws -- since sigma_t * z_t = 0 regardless of z_t."""
        mu, phis, thetas = 0.5, np.array([0.4]), np.array([])
        sims = simulate_forecast(
            mu, phis, thetas, omega=0.0, alphas=np.array([0.0]), betas=np.array([0.0]),
            y_hist=np.array([1.0]), eps_hist=np.array([0.0]), sigma2_hist=np.array([0.0]),
            steps=3, n_sims=10, dist=scipy.stats.norm(),
        )
        analytic_mean = forecast_mean(mu, phis, thetas, np.array([1.0]), np.array([0.0]), steps=3)
        for row in sims:
            np.testing.assert_allclose(row, analytic_mean)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))