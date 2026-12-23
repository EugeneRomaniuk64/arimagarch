# Benchmark and validation report

23 December 2026 · version 0.1.0, working tree on top of commit `12f45f3`

## Summary

- **A complete `fit()`, standard errors included, is 2.6–4.6× faster than `arch`** on AR(1)-GARCH(1,1), and the estimates agree.
- **Joint ARMA(1,1)-GARCH(1,1) estimation is 16–18× faster than the two-step route.** φ and θ have 3–9% lower error, but ω and β are less accurate on short series.
- **Convergence:** about 1% of fits or less raise an error.
- **Tests:** 151 pass and 2 are expected failures, for badly scaled data and for series with a mean far from zero.

## Setup

| | |
|---|---|
| CPU | Intel Core i5-12450H, pinned to one core, one thread |
| Software | Python 3.12.3, NumPy 2.4.3, SciPy 1.17.1, arch 8.0.0, statsmodels 0.14.6 |
| AR(1)-GARCH(1,1) | μ=0.1, ω=0.05, φ=0.2, α=0.1, β=0.7 |
| ARMA(1,1)-GARCH(1,1) | μ=0.1, ω=0.05, φ=0.5, θ=0.3, α=0.1, β=0.8 |

All data is simulated, and arimagarch runs with its default settings. Packages take turns on the same series; each series counts as the best of 3 runs, and the tables show the median over series. Raw numbers are in [results.json](results.json).

## Speed

### AR(1)-GARCH(1,1) against `arch`

| Observations | Series | Full fit with standard errors: ours | arch | Speedup | Estimation only: ours | arch | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 40 | 1.84 ms | 8.43 ms | 4.6× | 1.61 ms | 6.98 ms | 4.3× |
| 1,000 | 40 | 2.22 ms | 9.85 ms | 4.4× | 1.91 ms | 7.95 ms | 4.2× |
| 5,000 | 30 | 6.66 ms | 20.93 ms | 3.1× | 5.23 ms | 16.40 ms | 3.1× |
| 20,000 | 15 | 21.15 ms | 55.47 ms | 2.6× | 16.39 ms | 42.41 ms | 2.6× |

`arch` computes standard errors only on request, while `fit()` here always does, so both cases are shown. "Estimation" skips our covariance step. Both packages use the inverse-Hessian covariance.

### ARMA(1,1)-GARCH(1,1) against two-step estimation

| Observations | Series | Estimation only | Full `fit()` | Two-step | Speedup, full `fit()` |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 20 | 2.73 ms | 3.20 ms | 49.88 ms | 15.6× |
| 5,000 | 10 | 8.38 ms | 10.58 ms | 186.27 ms | 17.6× |

Two-step is `statsmodels` ARIMA(1,0,1) followed by `arch` GARCH(1,1) on the residuals. `statsmodels` maximises the exact likelihood with a Kalman filter, which is more work than the conditional likelihood used here.

### One likelihood evaluation, AR(1)-GARCH(1,1)

| Observations | Exact log | Approximate log | Likelihood and gradient | arch | Plain Python |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 8.8 µs | 7.5 µs | 26.3 µs | 20.3 µs | 2.1 ms |
| 5,000 | 34.0 µs | 28.4 µs | 111.7 µs | 58.0 µs | 9.5 ms |
| 20,000 | 135.7 µs | 112.8 µs | 445.8 µs | 210.9 µs | 37.1 ms |

- The C kernel is 1.6–2.3× faster than `arch`'s likelihood call.
- It is about 240–280× faster than the plain Python version in `tests/reference.py`, which is written for clarity, not speed.
- The gradient brings the cost to about 3 likelihood evaluations. Forward differences would need 6 for this model.
- The approximate log saves only 15–17% per evaluation.

### Simulated forecasts

For 5 steps and 5,000 paths, arimagarch takes 0.9 ms and `arch` 1.5 ms.

## Accuracy

**Agreement with `arch`.** On 299 of 300 series of 5,000 observations (one fit failed):

| Absolute difference | μ | ω | φ | α | β |
|---|---:|---:|---:|---:|---:|
| Median | 0.00007 | 0.00019 | 0.00005 | 0.00030 | 0.00103 |
| Maximum | 0.0004 | 0.0052 | 0.0004 | 0.0054 | 0.0257 |

The packages start the variance recursion differently, so exact equality is not expected. Given `arch`'s starting values, the C kernel reproduces its log-likelihood to 10 significant digits.

**Joint against two-step estimation.** Root mean squared error over about 300 series:

| Observations | Method | μ | ω | φ | θ | α | β |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,000 | Joint | **0.0301** | 0.0533 | **0.0426** | **0.0451** | 0.0305 | 0.1268 |
| | Two-step | 0.0315 | **0.0290** | 0.0469 | 0.0497 | **0.0300** | **0.0792** |
| 5,000 | Joint | **0.0131** | 0.0104 | **0.0198** | **0.0208** | 0.0134 | 0.0296 |
| | Two-step | 0.0136 | **0.0102** | 0.0204 | 0.0226 | 0.0134 | **0.0291** |

Most of the gap in ω and β at 1,000 observations comes from 5 of the 300 series, where the fixed starting values lead to a worse local optimum. Started from the true values or the two-step estimates instead, the joint errors fall to 0.033 for ω and 0.087 for β.

**Confidence intervals.** Coverage of the 95% intervals over 399 series of 2,000 observations: μ 93.7%, ω 94.5%, φ 95.7%, α 92.2%, β 92.7%.

## Convergence

Fits that raise `RuntimeError`, out of 1,000 series each:

| Model | Observations | `optimized=True` | `optimized=False` (default) |
|---|---:|---:|---:|
| AR(1)-GARCH(1,1) | 500 | 125 | 0 |
| | 1,000 | 128 | 1 |
| | 2,000 | 112 | 1 |
| ARMA(1,1)-GARCH(1,1) | 500 | 103 | 6 |
| | 1,000 | 97 | 7 |
| | 2,000 | 131 | 11 |

The approximate log is off by up to 1.4×10⁻⁴ per call, but the gradient is exact. The two disagree near the optimum, so the line search gives up. In a check on 1,000-point series, the rejected estimates were within 0.0001 of the best log-likelihood: the answer was fine, and the error a false alarm.

## Defects found by the tests

**Still open.** Each has an `xfail(strict=True)` test, so the suite will report when it is fixed.

| Defect | Effect | Location |
|---|---|---|
| Badly scaled data | On decimal returns, 26 of 60 AR(1)-GARCH(1,1) fits stopped more than 1 log-likelihood unit short and reported success | `model.py`, `fit` |
| Pre-sample values fixed at 0 | Adding 100 to a series moves φ from 0.18 to −0.004 | `model.py`, `__init__` |

**Fixed.** The tests now guard against their return.

| Defect | Effect before the fix | Fix |
|---|---|---|
| Approximate log was the default | `fit()` failed on 10–13% of series | Exact log by default |
| Slow covariance step | Standard errors took up to 80% of `fit()` | One central difference of the analytic gradient per parameter |
| Slow simulated forecasts | 300 ms for 5 steps and 5,000 paths | All paths advance together in NumPy |
| Dispatch key collision | Orders of 10 could run another model's kernel, such as GARCH(1,0) for ARCH(10) | Unrolled kernels only for orders 0 and 1 |
| `x[-0:]` returns the whole array | Forecasts without AR terms failed or had the wrong length | Slice from the start index |
| Finite-difference Hessian | `grad_method="numerical"` gave missing standard errors on 23 of 100 series | Standard errors always use the analytic gradient |
| Buffers left at perturbed parameters | Forecasts started from a variance about 0.05% off | Re-evaluate at the estimates after the covariance step |
| Results read from the shared model | Refitting a model changed its earlier results | Results keep their own copy |

## Reproducing

```bash
pip install pytest pandas arch
pytest
python benchmarks/benchmark.py timing        # on an otherwise idle machine
python benchmarks/benchmark.py accuracy
python benchmarks/benchmark.py convergence
```
