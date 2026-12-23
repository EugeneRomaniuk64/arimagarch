from __future__ import annotations
from typing import TYPE_CHECKING, Literal, overload

if TYPE_CHECKING:
    from arimagarch.model import ARMAGARCH 

import numpy as np
import scipy
import datetime as dt
from statsmodels.iolib.table import SimpleTable
from statsmodels.iolib.summary import Summary, fmt_2cols, fmt_params
from functools import cached_property
from numpy.typing import NDArray
from scipy.stats._distn_infrastructure import rv_continuous_frozen

from arimagarch._forecasting import *


def format_float(number: float) -> str:
    return f"{number:.4f}"

class PredictionResults:
    def __init__(
        self,
        mean: NDArray,
        variance: NDArray | None = None,
        sims: NDArray | None = None,
        dist: rv_continuous_frozen = scipy.stats.norm()
    ):
        self.predicted_mean = mean
        self._sims = sims
        
        if sims is not None:
            self.var_pred_mean = sims.var(axis=0)
        else:
            self.var_pred_mean = variance
            self._dist = dist
        
    def conf_int(self, alpha: float = 0.05) -> NDArray:
        if self._sims is not None:
            lower = np.percentile(self._sims, 100 * (alpha / 2), axis=0)
            upper = np.percentile(self._sims, 100 * (1 - alpha / 2), axis=0)
        else: 
            z = self._dist.ppf(1 - alpha / 2)
            lower = self.predicted_mean - z * np.sqrt(self.var_pred_mean)
            upper = self.predicted_mean + z * np.sqrt(self.var_pred_mean)
            
        return np.column_stack([lower, upper])

class ModelResults:
    def __init__(self, model: ARMAGARCH, cov_matrix: NDArray):
        self.model = model
        self._cov = cov_matrix
        
        # Snapshot the fitted state so that refitting the model doesn't change this object
        self.params = model.params_est.copy()
        self.log_likelihood = model._log_likelihood
        self._epsilon = model._epsilon.copy()
        self._sigma2 = model._sigma2.copy()
    
    @cached_property
    def order(self):
        return self.model.order
    
    @cached_property
    def std_errors(self) -> NDArray:
        return np.sqrt(np.diag(self._cov))
    
    @cached_property
    def zvalues(self):
        return self.params / self.std_errors
    
    @cached_property
    def pvalues(self):
        return 2 * (1 - scipy.stats.norm.cdf(np.abs(self.zvalues)))

    def conf_int(self, alpha: float = 0.05) -> np.ndarray:
        z = scipy.stats.norm.ppf(1 - alpha / 2)
        return np.column_stack([
            self.params - z * self.std_errors,
            self.params + z * self.std_errors
        ])
    
    @cached_property
    def aic(self) -> float:
        return 2 * self.model.n_params - 2 * self.log_likelihood
    
    @cached_property
    def bic(self) -> float:
        return self.model.n_params * np.log(self.model.data_len) - 2 * self.log_likelihood 
    
    @cached_property
    def _coef_names(self) -> list[str]:
        n, m, p, q = self.order
        names = ['\u03bc', '\u03c9']
        names += [f'\u03c6{i + 1}' for i in range(n)]
        names += [f'\u03b8{i + 1}' for i in range(m)]
        names += [f'\u03b1{i + 1}' for i in range(q)]
        names += [f'\u03b2{i + 1}' for i in range(p)]
        
        return names
    
    def summary(self, alpha = 0.05) -> Summary:
        """Generates a text summary of the model fit results

        Args:
            alpha (float, optional): Desired significance level for the confidence intervals. Defaults to 0.05.

        Returns:
            Summary: _description_
        """
        top_left = [
            ("Dep. Variable:", self.model._dep_var_name),
            ("Model:", f"ARMA-GARCH{self.model.order}"), #TODO: Replace with self.model.name
            ("Date", self.model.time.strftime("%a, %-d %b %Y")),
            ("Time:", self.model.time.strftime("%H:%M:%S"))
        ]
        
        top_right = [
            ("No. Observations:", self.model.data_len),
            ("Log Likelihood:", f"{format_float(self.log_likelihood)}"),
            ("AIC", f"{format_float(self.aic)}"),
            ("BIC", f"{format_float(self.bic)}")
        ]
        
        
        stubs = []
        vals = []
        for stub, val in top_left:
            stubs.append(stub)
            vals.append([val])
        
        table = SimpleTable(data=vals, txt_fmt=fmt_2cols, stubs=stubs, title="ARMA-GARCH Results")
        
        smry = Summary()
        
        fmt = fmt_2cols
        fmt['data_fmts'][1] = '%18s'
        
        top_right = [("%-21s" % ("  " + k), v) for k, v in top_right]
        stubs = []
        vals = []
        for stub, val in top_right:
            stubs.append(stub)
            vals.append([val])
        
        table.extend_right(SimpleTable(data=vals, stubs=stubs))
        smry.tables.append(table)
        
        headers = ["coef", "std err", "z", "P>|z|", "[0.025", "0.975]"]
        stubs = self._coef_names
        vals=[]
        
        for i in range(self.model.n_params):
            vals.append([
                format_float(self.params[i]),
                format_float(self.std_errors[i]),
                format_float(self.zvalues[i]),
                format_float(self.pvalues[i]),
                format_float(self.conf_int(alpha)[i, 0]),
                format_float(self.conf_int(alpha)[i, 1])
            ])
        
        
        fmt = fmt_params
        fmt['data_fmts'][1] = '%14s'
            
        smry.tables.append(SimpleTable(data=vals, stubs=stubs, txt_fmt=fmt, headers=headers))
        
        return smry
    
    @overload
    def forecast(
        self, steps: int, method: Literal['simulation'] = 'simulation', n_sims: int = 5000
    ) -> NDArray: ...
    
    @overload
    def forecast(
        self, steps: int, method: Literal['analytic']
    ) -> NDArray: ...

    def forecast(self, steps: int, method: str = 'simulation', n_sims: int | None = 5000) -> NDArray:
        """Generates an out of sample forecast using the fitted parameters

        Args:
            steps (int): length of the forecast
            method (str, optional): choose either "analytic" or "simulation" method. Simulation method takes heteroskedasticity into account. Defaults to 'simulation'.
            n_sims (int | None, optional): number of Monte Carlo simulations, in case you chose the simulation method. Defaults to 5000.

        Raises:
            ValueError: Unknown method

        Returns:
            NDArray: array with the forecasted values
        """
        n, m, p, q = self.order 
                
        mu = self.params[0]
        omega = self.params[1]
        phis = self.params[2 : 2 + n]
        thetas = self.params[2 + n : 2 + n + m]
        alphas = self.params[2 + n + m : 2 + n + m + q]
        betas = self.params[2 + n + m + q :]
        
        if method == 'simulation':
            sims = simulate_forecast(
                mu, phis, thetas,
                omega, alphas, betas,
                self.model.data, self._epsilon, self._sigma2,
                steps, n_sims, self.model._dist_obj
            )
            
            return sims.mean(axis=0)
            
        elif method == 'analytic':
            return forecast_mean(mu, phis, thetas, self.model.data, self._epsilon, steps)
        
        else:
            raise ValueError("Unknown method")
    
    @overload
    def get_forecast(
        self, steps: int, method: Literal['simulation'] = 'simulation', n_sims: int = 5000
    ) -> PredictionResults: ...
    
    @overload
    def get_forecast(
        self, steps: int, method: Literal['analytic']
    ) -> PredictionResults: ...
    
    def get_forecast(
        self, steps: int, method: str = 'simulation', n_sims: int | None = 5000
    ) -> PredictionResults:
        """Generates an out of sample forecast using the fitted parameters. Includes additional values such as variance and confidence intervals.

        Args:
            steps (int): length of the forecast
            method (str, optional): choose either "analytic" or "simulation" method. Simulation method takes heteroskedasticity into account. Defaults to 'simulation'.
            n_sims (int | None, optional): number of Monte Carlo simulations, in case you chose the simulation method. Defaults to 5000. Defaults to 5000.

        Raises:
            ValueError: Unknown method

        Returns:
            PredictionResults: an object containing the predicted mean, its variance and confidence interval generator
        """
        n, m, p, q = self.order 
        
        mu = self.params[0]
        omega = self.params[1]
        phis = self.params[2 : 2 + n]
        thetas = self.params[2 + n : 2 + n + m]
        alphas = self.params[2 + n + m : 2 + n + m + q]
        betas = self.params[2 + n + m + q :]
        
        if method == 'simulation':
            sims = simulate_forecast(
                mu, phis, thetas,
                omega, alphas, betas,
                self.model.data, self._epsilon, self._sigma2,
                steps, n_sims, self.model._dist_obj
            )
            
            mean = sims.mean(axis=0)
            
                        
            return PredictionResults(mean, sims=sims, dist=self.model._dist_obj)
            
        elif method == 'analytic':    
            mean = forecast_mean(mu, phis, thetas, self.model.data, self._epsilon, steps)
            variance = forecast_variance(phis, thetas, omega, alphas, betas, self._epsilon, self._sigma2, steps)
 
            return PredictionResults(mean, variance, dist=self.model._dist_obj)
        
        else:
            raise ValueError("Unknown method")
    
    

    