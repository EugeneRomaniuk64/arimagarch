"""Slow, obviously-correct Python versions of the C kernels, used as ground truth."""
import numpy as np
from scipy.stats import norm


def split_params(order, params):
    """[mu, omega, phis(n), thetas(m), alphas(q), betas(p)] for order (n, m, p, q)."""
    n, m, p, q = order
    phis, thetas, alphas, betas = np.split(np.asarray(params, float)[2:], np.cumsum([n, m, q]))
    return params[0], params[1], phis, thetas, alphas, betas


def reference_filter(y, order, params, sigma2_0):
    """Residuals, variances and exact log-likelihood, with zero pre-sample y and
    residuals and sigma2_0 as the pre-sample variance (the library's convention)."""
    n, m, p, q = order
    mu, omega, phis, thetas, alphas, betas = split_params(order, params)
    pad = max(order)
    Y = np.concatenate([np.zeros(pad), y])
    eps = np.zeros(len(Y))
    sigma2 = np.concatenate([np.full(pad, sigma2_0), np.zeros(len(y))])

    for t in range(pad, len(Y)):
        eps[t] = Y[t] - mu
        eps[t] -= sum(phis[j] * Y[t - 1 - j] for j in range(n))
        eps[t] -= sum(thetas[j] * eps[t - 1 - j] for j in range(m))
        sigma2[t] = omega
        sigma2[t] += sum(alphas[j] * eps[t - 1 - j] ** 2 for j in range(q))
        sigma2[t] += sum(betas[j] * sigma2[t - 1 - j] for j in range(p))

    eps, sigma2 = eps[pad:], sigma2[pad:]
    return eps, sigma2, norm.logpdf(eps, scale=np.sqrt(sigma2)).sum()


def make_params(order):
    """A valid, non-trivial parameter vector for any order."""
    n, m, p, q = order
    return np.concatenate([
        [0.1, 0.05],
        0.30 / np.arange(1, n + 1) ** 2,
        0.20 / np.arange(1, m + 1) ** 2,
        np.full(q, 0.15 / max(q, 1)),
        np.full(p, 0.60 / max(p, 1)),
    ])
