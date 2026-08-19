import numpy as np
from numpy.typing import NDArray

def psi_weights(phis: NDArray, thetas: NDArray, steps: int) -> NDArray:
    p, q = len(phis), len(thetas)
    
    psis = np.zeros(steps)
    psis[0] = 1
    for i in range(1, steps):
        psis[i] = thetas[i - 1] if i - 1 < q else 0.0
        for j in range(p):
            if i - j - 1 >= 0:
                psis[i] += phis[j] * psis[i - j - 1] 
    
    return psis

def forecast_mean(mu: float, phis: NDArray, thetas: NDArray, y_hist: NDArray, eps_hist: NDArray, steps: int) -> NDArray:
    p, q = len(phis), len(thetas)

    y = np.concatenate([y_hist[-p:], np.zeros(steps)])
    eps = np.concatenate([eps_hist[-q:], np.zeros(steps)])
    
    for t in range(steps):
        t_y, t_eps = t + p, t + q
        
        val = mu
        for j in range(p):
            val += phis[j] * y[t_y - j - 1]
        for j in range(q):
            val += thetas[j] * eps[t_eps - j - 1]
            
        y[t_y] = val
        
    return y[p:]


def _forecast_variance_flat(phis: NDArray, thetas: NDArray, sigma2: float, steps: int) -> NDArray:
    psis = psi_weights(phis, thetas, steps)
    
    return sigma2 * np.cumsum(psis ** 2)

def _forecast_variance_garch(omega: float, alphas: NDArray, betas: NDArray, eps_hist: NDArray, sigma2_hist: NDArray, steps: int) -> NDArray:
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
        
    return sigma2[p:]

def forecast_variance(
    mu: float,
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