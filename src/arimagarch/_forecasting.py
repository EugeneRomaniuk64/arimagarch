import numpy as np
from numpy.typing import NDArray
from scipy.stats._distn_infrastructure import rv_continuous_frozen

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
    n, m = len(phis), len(thetas)

    y = np.concatenate([y_hist[-n:], np.zeros(steps)])
    eps = np.concatenate([eps_hist[-m:], np.zeros(steps)])
    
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
    q, p = len(alphas), len(betas)
        
    sigma2 = np.concatenate([sigma2_hist[-p:], np.zeros(steps)])
    eps2 = np.concatenate([eps_hist[-q:] ** 2, np.zeros(steps)])
    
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
    n, m, q, p = len(phis), len(thetas), len(alphas), len(betas)
    
    sims = np.zeros((n_sims, steps))
    
    for s in range(n_sims):
        # Arrays have different historical starting values needed for computation
        y = np.concatenate([y_hist[-n:], np.zeros(steps)])
        eps = np.concatenate([eps_hist[-m:], np.zeros(steps)])
        sigma2 = np.concatenate([sigma2_hist[-p:], np.zeros(steps)])
        eps2 = np.concatenate([eps_hist[-q:] ** 2, np.zeros(steps)])
        
        for t in range(steps):
            t_y, t_eps, t_sigma2, t_eps2 = t + n, t + m, t + p, t + q # need different indeces for the arrays to align properly with the first step
            
            # GARCH variance
            val = omega        
            for j in range(p):
                val += betas[j] * sigma2[t_sigma2 - j - 1]
                
            for j in range(q):
                val += alphas[j] * eps2[t_eps2 - j - 1]
                
            sigma2[t_sigma2] = val

            z = dist.rvs()
            
            eps[t_eps] = np.sqrt(sigma2[t_sigma2]) * z
            eps2[t_eps2] = eps[t_eps] ** 2
            
            # ARMA mean with the simulated realized shock
            val = mu + eps[t_eps]
            for j in range(n):
                val += phis[j] * y[t_y - j - 1]
                
            for j in range(m):
                val += thetas[j] * eps[t_eps - j - 1]
                
            y[t_y] = val
            
        
        sims[s] = y[n:]
        
    return sims