import numpy as np
from numpy.typing import NDArray
from scipy.stats._distn_infrastructure import rv_continuous_frozen

def _last(x: NDArray, k: int) -> NDArray:
    """Last k values of x. Unlike x[-k:], returns an empty array for k = 0."""
    x = np.asarray(x, dtype=np.float64)
    return x[len(x) - k:]

def psi_weights(phis: NDArray, thetas: NDArray, steps: int) -> NDArray:
    """
    MA(∞) representation coefficients for an ARMA process.
    psi_j = how much a shock j periods ago still influences y_t.
    Used to compute multi-step forecast error variance:
    Var(y_{t+h} - yhat_{t+h}) = sum_j psi_j^2 * sigma^2_{t+h-j}

    Args:
        phis (NDArray): AR coeffients
        thetas (NDArray): MA coefficients
        steps (int): length of the desired output array

    Returns:
        NDArray: array of psi coefficients
    """
    n, m = len(phis), len(thetas)
    
    psis = np.zeros(steps)
    psis[0] = 1
    for i in range(1, steps):
        psis[i] = thetas[i - 1] if i - 1 < m else 0.0
        for j in range(n):
            if i - j - 1 >= 0:
                psis[i] += phis[j] * psis[i - j - 1] 
    
    return psis

def forecast_mean(mu: float, phis: NDArray, thetas: NDArray, y_hist: NDArray, eps_hist: NDArray, steps: int) -> NDArray:
    """ Out-of-sample point forecast for an ARMA(n, m) process.

    Recursively applies the ARMA mean equation h steps beyond the end of
    y_hist: y_t = mu + sum(phi_i * y_{t-i}) + sum(theta_j * eps_{t-j}).
    Future shocks are unobserved and set to their expectation, E[eps]=0,
    so as the recursion moves past the last real residual (t >= m), the
    MA terms drop out and later steps feed on the model's own prior
    forecasts rather than real data.

    Args:
        mu (float): Constant/mean term.
        phis (NDArray): AR coefficients, phi_1..phi_n.
        thetas (NDArray): MA coefficients, theta_1..theta_m.
        y_hist (NDArray): Observed series; only the last n values are used.
        eps_hist (NDArray): In-sample fitted residuals; only the last m values are used.
        steps (int): Number of steps ahead to forecast.

    Returns:
        NDArray: the point forecast at each horizon 1..steps.
    """
    n, m = len(phis), len(thetas)

    y = np.concatenate([_last(y_hist, n), np.zeros(steps)])
    eps = np.concatenate([_last(eps_hist, m), np.zeros(steps)])
    
    for t in range(steps):
        t_y, t_eps = t + n, t + m
        
        val = mu
        for j in range(n):
            val += phis[j] * y[t_y - j - 1]
        for j in range(m):
            val += thetas[j] * eps[t_eps - j - 1]
            
        y[t_y] = val
        
    return y[n:]


def forecast_variance(
    phis: NDArray,
    thetas: NDArray, 
    omega: float, 
    alphas: NDArray, 
    betas: NDArray, 
    eps_hist: NDArray, 
    sigma2_hist: NDArray, 
    steps: int
) -> NDArray:
    """Closed-form forecast error variance for an ARMA(n, m)-GARCH(p, q) process.

    Two stages:
    1. Forward-recurse the GARCH conditional variance path sigma^2_{T+1..T+steps},
       substituting E[eps^2_{T+h}] = sigma^2_{T+h} for unobserved future
       squared residuals (the alpha term self-feeds on the forecast itself
       past the first step).
    2. Combine that path with the ARMA psi-weights (see `psi_weights`) via
       Var(y_{T+h} - yhat_{T+h}) = sum_{j=0}^{h-1} psi_j^2 * sigma^2_{T+h-j},
       i.e. each future shock's contribution to the h-step forecast error,
       weighted by how strongly it echoes forward through the AR/MA structure.

    Note: this assumes the innovations are homoskedastic-normal for the
    purposes of later building a confidence interval from this variance
    (see PredictionResults.conf_int) — the variance itself is exact under
    GARCH, but the resulting interval is a Gaussian approximation since a
    sum of time-varying-variance innovations isn't itself normal. Use
    simulation-based forecasting for distribution-free intervals.

    Args:
        phis (NDArray): AR coefficients, phi_1..phi_n.
        thetas (NDArray): MA coefficients, theta_1..theta_m.
        omega (float): GARCH constant.
        alphas (NDArray): ARCH coefficients, alpha_1..alpha_q.
        betas (NDArray): GARCH coefficients, beta_1..beta_p.
        eps_hist (NDArray): In-sample fitted residuals; only the last q values are used.
        sigma2_hist (NDArray): In-sample conditional variances; only the last p values are used.
        steps (int): Number of steps ahead to forecast.

    Returns:
        NDArray: the forecast error variance at each horizon 1..steps.
    """
    q, p = len(alphas), len(betas)
        
    sigma2 = np.concatenate([_last(sigma2_hist, p), np.zeros(steps)])
    eps2 = np.concatenate([_last(eps_hist, q) ** 2, np.zeros(steps)])
    
    for t in range(steps):
        t_sigma2, t_eps2 = t + p, t + q
        
        val = omega        
        for j in range(p):
            val += betas[j] * sigma2[t_sigma2 - j - 1]
            
        for j in range(q):
            val += alphas[j] * eps2[t_eps2 - j - 1]
            
        
            
        sigma2[t_sigma2] = val
        eps2[t_eps2] = val
        
    garch_var = sigma2[p:]
    psis = psi_weights(phis, thetas, steps)
    forecast = np.zeros(steps)
    
    for t in range(steps):
        forecast[t] = np.sum(psis[:t + 1] ** 2 * garch_var[t::-1])
    
    return forecast


def simulate_forecast(
    mu: float,
    phis: NDArray,
    thetas: NDArray,
    omega: float,
    alphas: NDArray,
    betas: NDArray,
    y_hist: NDArray,
    eps_hist: NDArray,
    sigma2_hist: NDArray,
    steps: int,
    n_sims: int, 
    dist: rv_continuous_frozen
) -> NDArray:
    """Monte Carlo forecast for an ARMA(n, m)-GARCH(p, q) process.

    Generates `n_sims` independent future paths of length `steps`. At each
    step of each path, a genuine random shock is drawn (rather than the
    expectation-substitution used by `forecast_mean`/`forecast_variance`):
    the current GARCH conditional variance sigma_t^2 is computed from the
    recursion, a standardized innovation z_t is drawn from `dist`, and the
    realized shock eps_t = sigma_t * z_t is fed both into the ARMA mean
    equation (with weight 1, i.e. psi_0) and back into next step's ARCH
    term as eps_t^2 — so, unlike the closed-form GARCH recursion, the
    variance path itself is stochastic and can vary path to path.

    Because paths embody real random draws rather than an assumed
    (typically Gaussian) error shape, the resulting distribution of
    simulated values gives a distribution-free alternative to
    `forecast_variance` + `conf_int` — e.g. empirical std/percentiles
    taken across `sims` are exact under whatever `dist` was actually
    fitted, rather than a Gaussian approximation. Costs O(n_sims * steps)
    versus the closed-form path's O(steps), and results vary run to run
    unless `dist`'s random state is seeded.

    Args:
        mu (float): Constant/mean term.
        phis (NDArray): AR coefficients, phi_1..phi_n.
        thetas (NDArray): MA coefficients, theta_1..theta_m.
        omega (float): GARCH constant.
        alphas (NDArray): ARCH coefficients, alpha_1..alpha_q.
        betas (NDArray): GARCH coefficients, beta_1..beta_p.
        y_hist (NDArray): Observed series; only the last n values are used.
        eps_hist (NDArray): In-sample fitted residuals; only the last max(m, q) values are used.
        sigma2_hist (NDArray): In-sample conditional variances; only the last p values are used.
        steps (int): Number of steps ahead to simulate.
        n_sims (int): Number of independent simulated paths.
        dist (rv_continuous_frozen): Frozen, zero-mean, unit-variance innovation distribution to draw standardized shocks z_t from (e.g. scipy.stats.norm()).

    Returns:
        NDArray: simulated y values at each horizon 1..steps, one row per path.
    """
    n, m, q, p = len(phis), len(thetas), len(alphas), len(betas)
    
    # One row per path; all paths advance together so each step is a single vectorised update
    y = np.hstack([np.tile(_last(y_hist, n), (n_sims, 1)), np.zeros((n_sims, steps))])
    eps = np.hstack([np.tile(_last(eps_hist, m), (n_sims, 1)), np.zeros((n_sims, steps))])
    sigma2 = np.hstack([np.tile(_last(sigma2_hist, p), (n_sims, 1)), np.zeros((n_sims, steps))])
    eps2 = np.hstack([np.tile(_last(eps_hist, q) ** 2, (n_sims, 1)), np.zeros((n_sims, steps))])
    z = dist.rvs(size=(n_sims, steps))
    
    for t in range(steps):
        t_y, t_eps, t_sigma2, t_eps2 = t + n, t + m, t + p, t + q # need different indeces for the arrays to align properly with the first step
        
        # GARCH variance
        val = np.full(n_sims, omega, dtype=np.float64)
        for j in range(p):
            val += betas[j] * sigma2[:, t_sigma2 - j - 1]
        for j in range(q):
            val += alphas[j] * eps2[:, t_eps2 - j - 1]
        sigma2[:, t_sigma2] = val
        
        eps[:, t_eps] = np.sqrt(val) * z[:, t]
        eps2[:, t_eps2] = eps[:, t_eps] ** 2
        
        # ARMA mean with the simulated realized shock
        val = mu + eps[:, t_eps]
        for j in range(n):
            val += phis[j] * y[:, t_y - j - 1]
        for j in range(m):
            val += thetas[j] * eps[:, t_eps - j - 1]
        y[:, t_y] = val
    
    return y[:, n:]
