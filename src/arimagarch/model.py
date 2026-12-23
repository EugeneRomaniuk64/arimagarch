import numpy as np
import numdifftools as nd
import scipy.optimize
import warnings
from datetime import datetime as dt
from numpy.typing import NDArray
from typing import Literal


from arimagarch import _arimagarch
from arimagarch.results import ModelResults


class ARMAGARCH:
    def __init__(self, data: NDArray, order: tuple[int], dist: Literal['normal'] = 'normal'):
        self.data = data
        self.order = order
        self.n_params = sum(order) + 2 # add 2 for mu and omega
        self.data_len = len(data)
        
        if dist == 'normal':
            self.dist = dist
            self._dist_obj = scipy.stats.norm()
        else:
            raise ValueError("Unknown distribution")
        
        self._data_mean = np.mean(data)
        self._data_var = np.var(data)
        
        self._dep_var_name = None #TODO: Add var name for pandas
        
        self._pad = max(order)
        self._data_pad = np.concatenate([np.zeros(self._pad), self.data])
        self._data_pad_len = len(self._data_pad)
        
        # Initializing buffers
        self._epsilon = np.zeros(self._data_pad_len, dtype=np.float64)
        self._sigma2 = np.concatenate([
            np.full(self._pad, self._data_var),
            np.zeros(self.data_len)
        ]).astype(np.float64)
        self._sigma2_init = self._sigma2.copy() # Needed to reset sigma2 fast
        self._d_eps = np.zeros((self._data_pad_len, self.n_params), dtype=np.float64)
        self._d_sig2 = np.zeros((self._data_pad_len, self.n_params), dtype=np.float64)
        self._grad = np.zeros(self.n_params, dtype=np.float64)
        
        
    def _get_loglikelihood(
        self,
        params: tuple[float], 
        optimized: bool,
        grad_method: str
    ) -> float | tuple[float, NDArray]:
        """Log-likelood computation for ARMA(n,m)-GARCH(p,q) model

        Args:
            params (tuple[float]): model parameters
            optimized (bool): true for fast log computation
            grad_method (str): analytic vs numerical gradient

        Returns:
            float: negative log-likehood for the data
            tuple[float, ndarray]: negative log-likelihood and analytic gradient
        """
        order = np.asarray(self.order, dtype=np.int32)
        params = np.asarray(params, dtype=np.float64)
        
        
        # Reset the buffers before
        self._epsilon[:] = 0
        np.copyto(self._sigma2, self._sigma2_init)
        self._d_eps[:] = 0
        self._d_sig2[:] = 0
        
        # Calling the log_likelihood method from C
        ll = _arimagarch.log_likelihood(
            self._data_pad,
            self._data_pad_len,
            self._pad,
            order,
            params,
            self._epsilon,
            self._sigma2,
            optimized
        )
        
        if grad_method == 'analytic':
            self._grad[:] = 0 
            
            # Safety mechanism
            if -ll >= 1e15:
                return np.float64(-ll), -self._grad.copy()
            
            _arimagarch.compute_gradient(
                self._data_pad,
                self._data_pad_len,
                self._pad,
                order,
                params,
                self._epsilon,
                self._sigma2,
                self._d_eps,
                self._d_sig2,
                self._grad
            )
            
            return np.float64(-ll), -self._grad.copy()
        
        else:
            return np.float64(-ll)
    
        
    def _get_cov(self, use_analytic_grad: bool) -> NDArray:
        """Computes the covariance matrix for the log likehood function
        
        Args:
            use_analytic_grad (bool): true for analytical gradient computation, false for numerical

        Raises:
            ValueError: Variance cannon be negative

        Returns:
            np.ndarray: an array representing the covariance matrix
        """
        def ll_fixed(params):
            ll = self._get_loglikelihood(params, optimized=False, grad_method='numerical')
            return ll
        
        def grad_fixed(params):
            _, g = self._get_loglikelihood(params, optimized=False, grad_method='analytic') # Only retunrs the analytic gradient
            return g
        
        try:
            if use_analytic_grad:
                # Hessian = Jacobian of the analytic gradient. The gradient is exact, so a
                # single central difference per parameter is accurate enough.
                x = np.asarray(self.params_est, dtype=np.float64)
                h = np.cbrt(np.finfo(np.float64).eps) * np.maximum(np.abs(x), 1e-3)
                h[1] = np.cbrt(np.finfo(np.float64).eps) * x[1] # omega can be tiny and must stay positive
                H = np.empty((len(x), len(x)))
                for i in range(len(x)):
                    step = np.zeros(len(x))
                    step[i] = h[i]
                    H[i] = (grad_fixed(x + step) - grad_fixed(x - step)) / (2 * h[i])
                H = (H + H.T) / 2
            else:
                H = nd.Hessian(ll_fixed)(self.params_est)
                
            cov = np.linalg.pinv(H)
            
            if np.any(np.diag(cov) < 0):
                raise ValueError("Non-positive variance estimates")
            
            return cov
        except Exception as e:
            warnings.warn(f"Could not compute covariance matrix: {e}")
            return np.full((len(self.params_est), len(self.params_est)), np.nan)

    
    def fit(
        self, 
        optimized: bool = False, 
        grad_method: Literal['analytic', 'numerical'] = 'analytic', 
        bounds: None | list[tuple[float | None]] = None,
        init_params: None | list[float] = None
    ) -> ModelResults:
        """Fits an ARMA(n,m)-GARCH(p,q) model
        
        Args:
            optimized (bool, optional): true to use fast log algorith (has a larger error). Its approximation error can make the optimizer's line search fail. Defaults to False.
            grad_method (Literal[analytic, numerical], optional): method of gradient computation for optimization. Defaults to 'analytic'.
            bounds (None | list[tuple[float | None]], optional): use to set custom bounds, must be a list of tuples for each parameter, specifying lower and upper bounds respectively. The order of parameters is mu, omega, phis, thetas, alphas and betas. See documentation for default values.
            init_params (None | list[list[float]], optional): use to set custom intitial parameter values for optimization, must be a list of floats. The order of parameters is mu, omega, phis, thetas, alphas and betas. See documentation for default values.
        Returns:
            ModelResults: object containing the results of the fit
        """
        
        use_analytic_grad = True if grad_method == 'analytic' else False
        
        n, m, p, q = self.order
        
        if bounds is None:
            bnds = (
                [(None, None)] +
                [(1e-6, None)] +
                [(None, None)] * n +
                [(None, None)] * m +
                [(1e-6, 0.999)] * q +
                [(1e-6, 0.999)] * p
            )
            
        else:
            bnds = bounds

        if init_params is None:
            x0 = np.concatenate([
                [self._data_mean],
                [self._data_var * 0.1],
                np.zeros(n),
                np.zeros(m),
                np.full(q, 0.05),
                np.full(p, 0.5)
            ])
            
        else:
            x0 = init_params
        

        res = scipy.optimize.minimize(
            fun=self._get_loglikelihood,
            x0=x0,
            args=(optimized, grad_method),
            bounds=bnds,
            method='L-BFGS-B',
            jac=use_analytic_grad,
            options={
                'ftol': 1e-12,
                'gtol': 1e-7,
                'maxiter': 1000
            }
        )
     
        
        if not res.success:
            print(res.message)
            raise RuntimeError("Optimization failed to converge")
            
   
        
        self.params_est = res.x
        self._log_likelihood = -res.fun

        cov = self._get_cov(use_analytic_grad=True) # Differencing the likelihood twice is too noisy
        
        # The covariance step evaluates the model at perturbed parameters. Re-evaluate at the
        # optimum so that the residuals and variances used for forecasting match params_est.
        self._log_likelihood = -self._get_loglikelihood(self.params_est, optimized=False, grad_method='numerical')
        
        self.time = dt.now()
        
        return ModelResults(self, cov)
               