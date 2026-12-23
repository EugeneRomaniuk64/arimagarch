# arimagarch

Joint maximum-likelihood estimation of ARMA(n, m)-GARCH(p, q) models in Python, with the likelihood and its analytic gradient written in C.

The mean and the variance are estimated **together, in one likelihood**. The usual alternative is two steps: fit an ARMA model, then fit a GARCH model to its residuals. The [`arch`](https://github.com/bashtage/arch) package estimates jointly too, but its mean models have no moving-average terms.

- **Any order** of AR, MA, ARCH and GARCH terms, with 16 unrolled C kernels for orders 0 and 1
- **Analytic gradient**, about 3 times the cost of one likelihood evaluation for a 5-parameter model
- **Inference**: standard errors, z and p-values, confidence intervals, AIC, BIC and a summary table
- **Forecasts** of the mean and variance, in closed form or by Monte Carlo

## Installation

Building from source needs a C compiler (GCC or Clang) and Python 3.10 or later.

```bash
git clone https://github.com/EugeneRomaniuk64/arimagarch.git
cd arimagarch
pip install .
```

The extension is compiled with `-march=native`, so build it on the machine that will run it.

## Quick start

```python
from arimagarch import ARMAGARCH, simulate

# ARMA(1,1)-GARCH(1,1): mu, omega, phi, theta, alpha, beta
y = simulate(5000, params=[0.1, 0.05, 0.5, 0.3, 0.1, 0.8], order=(1, 1, 1, 1), seed=1)

result = ARMAGARCH(y, order=(1, 1, 1, 1)).fit()
print(result.summary())
```

```
                                ARMA-GARCH Results
==================================================================================
Dep. Variable:                       None   No. Observations:                 5000
Model:             ARMA-GARCH(1, 1, 1, 1)   Log Likelihood:             -5269.2437
...
==================================================================================
                 coef        std err          z      P>|z|      [0.025      0.975]
----------------------------------------------------------------------------------
μ              0.1171         0.0130     9.0267     0.0000      0.0916      0.1425
ω              0.0613         0.0117     5.2595     0.0000      0.0384      0.0841
φ1             0.5148         0.0181    28.3731     0.0000      0.4793      0.5504
θ1             0.2863         0.0202    14.1695     0.0000      0.2467      0.3259
α1             0.1057         0.0135     7.8404     0.0000      0.0793      0.1321
β1             0.7721         0.0320    24.1321     0.0000      0.7094      0.8349
==================================================================================
```

```python
forecast = result.get_forecast(steps=5, method="analytic")   # or method="simulation"
forecast.predicted_mean         # point forecast for each step
forecast.var_pred_mean          # forecast error variance
forecast.conf_int(alpha=0.05)   # prediction interval
```

## Model

$$y_t = \mu + \sum_{i=1}^{n} \phi_i\, y_{t-i} + \sum_{j=1}^{m} \theta_j\, \varepsilon_{t-j} + \varepsilon_t, \qquad \varepsilon_t = \sigma_t z_t, \quad z_t \sim N(0, 1)$$

$$\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i\, \varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j\, \sigma_{t-j}^2$$

| | Order |
|---|---|
| `order` | `(n, m, p, q)`: AR, MA, GARCH (β) and ARCH (α) lags |
| Parameters, bounds, starting values | `[μ, ω, φ…, θ…, α…, β…]` |

Two conventions to watch:

- `p` counts the β terms and `q` the α terms. `arch` names them the other way round.
- μ is the intercept, not the process mean, which is μ / (1 − Σφ).

## Performance

Median time per fit on simulated data, one thread, Intel i5-12450H. Estimation with `arch` 8.0, which has its own compiled recursions, is the baseline.

**AR(1)-GARCH(1,1), which both packages can fit**

| Observations | Full fit with standard errors: arimagarch | arch | Speedup | Estimation only: arimagarch | arch | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1.8 ms | 8.4 ms | **4.6×** | 1.6 ms | 7.0 ms | **4.3×** |
| 1,000 | 2.2 ms | 9.9 ms | **4.4×** | 1.9 ms | 8.0 ms | **4.2×** |
| 5,000 | 6.7 ms | 20.9 ms | **3.1×** | 5.2 ms | 16.4 ms | **3.1×** |
| 20,000 | 21.2 ms | 55.5 ms | **2.6×** | 16.4 ms | 42.4 ms | **2.6×** |

**ARMA(1,1)-GARCH(1,1), which `arch` cannot fit jointly**

| Observations | arimagarch `fit()` | statsmodels ARMA, then arch GARCH | Speedup |
|---:|---:|---:|---:|
| 1,000 | 3.2 ms | 49.9 ms | **16×** |
| 5,000 | 10.6 ms | 186.3 ms | **18×** |

`statsmodels` maximises the exact likelihood, which is more work than the conditional likelihood used here.

The [benchmark report](benchmarks/REPORT.md) covers accuracy, convergence, kernel timings and the method.

## Validation

- The C likelihood matches a plain Python implementation for all 16 unrolled kernels and 7 higher orders, and reproduces `arch`'s own likelihood given the same starting values.
- The analytic gradient matches central differences for 22 model orders.
- On 299 AR(1)-GARCH(1,1) series of 5,000 points, the median difference from `arch`'s estimates is about 0.001 or less for every parameter.
- 95% confidence intervals cover the true parameters 92–96% of the time (399 series of 2,000 points).

```bash
pip install pytest pandas arch
pytest
```

The two tests marked `xfail` document the scale and level limitations below.

## Known limitations

- **Scale:** pass returns in percent, not decimals. On decimal returns the optimizer can stop early and still report success.
- **Level:** subtract the mean first if it is far from zero. Values before the sample are taken as 0, which distorts the AR terms otherwise.
- **`optimized=True`** uses an approximate logarithm. It is up to 17% faster per likelihood evaluation, but the optimizer then fails on 10–13% of simulated series, against about 1% or less by default.
- **Local optima:** the starting values are fixed, so a short series can end up at a worse optimum. Pass `init_params` to try others.
- Only normal innovations are supported, and α + β < 1 is not enforced.

## Project layout

```
src/arimagarch/
  _ext/            C likelihood, analytic gradient and Python bindings
  model.py         ARMAGARCH: estimation and covariance
  results.py       ModelResults: inference, summary, forecasts
  _forecasting.py  Mean, variance and Monte Carlo forecasts
  simulate.py      Simulated ARMA-GARCH series
tests/             Test suite
benchmarks/        Benchmark script, raw results and report
```

## License

MIT
