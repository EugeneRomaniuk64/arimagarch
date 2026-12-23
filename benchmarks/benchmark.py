"""Speed and accuracy of arimagarch against arch, statsmodels + arch, and plain Python.

    python benchmarks/benchmark.py timing        # run alone on an idle machine
    python benchmarks/benchmark.py accuracy      # Monte Carlo, not timing sensitive
    python benchmarks/benchmark.py convergence   # Monte Carlo, not timing sensitive

Each part prints JSON. Everything is single threaded and uses simulated data with fixed seeds.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import contextlib
import io
import json
import sys
import time
import timeit
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arch.univariate import ARX, GARCH, Normal, ZeroMean
from statsmodels.tsa.arima.model import ARIMA

from arimagarch import ARMAGARCH, simulate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from reference import reference_filter  # noqa: E402

warnings.simplefilter("ignore")

AR, AR_PARAMS = (1, 0, 1, 1), (0.1, 0.05, 0.2, 0.1, 0.7)
ARMA, ARMA_PARAMS = (1, 1, 1, 1), (0.1, 0.05, 0.5, 0.3, 0.1, 0.8)


# --- the things being compared ---

def ours(y, order, std_errors=True, optimized=False):
    """Returns None if the optimizer reports failure."""
    model = ARMAGARCH(y, order)
    if not std_errors:  # fit() always computes them, so stub the step out to time estimation alone
        model._get_cov = lambda *a, **k: np.eye(model.n_params)
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            result = model.fit(optimized=optimized)
        except RuntimeError:
            return None
    if std_errors:
        result.std_errors
    return result.params


def arch_ar(y, std_errors=True):
    """arch computes standard errors lazily, so they have to be requested."""
    result = ARX(y, lags=1, volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False).fit(
        disp="off", cov_type="classic", show_warning=False)
    if std_errors:
        result.std_err
    if result.convergence_flag != 0:
        return None
    const, phi, omega, alpha, beta = result.params.to_numpy()
    return np.array([const, omega, phi, alpha, beta])


def two_step(y):
    """ARMA(1,1) in statsmodels, then GARCH(1,1) on its residuals in arch."""
    mean = ARIMA(y, order=(1, 0, 1)).fit()
    level, phi, theta, _ = mean.params
    garch = ZeroMean(mean.resid, volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False).fit(
        disp="off", show_warning=False)
    omega, alpha, beta = garch.params.to_numpy()
    return np.array([level * (1 - phi), omega, phi, theta, alpha, beta])


# --- benchmarks ---

def per_call_us(func, number):
    func()
    return min(timeit.repeat(func, number=number, repeat=15)) / number * 1e6


def compare(contenders, order, params, T, seeds):
    """Median milliseconds per fit. Contenders take turns on each series, and each series
    counts as the best of 3 runs. Series that any contender failed to fit are dropped."""
    times = {name: [] for name in contenders}
    dropped = 0
    names = list(contenders)
    for seed in range(seeds):
        y = simulate(T, params, order, seed=seed)
        best = dict.fromkeys(names, np.inf)
        ok = True
        for rep in range(3):
            for name in names[rep % len(names):] + names[: rep % len(names)]:
                start = time.perf_counter()
                out = contenders[name](y)
                best[name] = min(best[name], time.perf_counter() - start)
                ok &= out is not None
        if not ok:
            dropped += 1
            continue
        for name in names:
            times[name].append(best[name] * 1e3)
    row = {name: round(float(np.median(t)), 2) for name, t in times.items()}
    return {"T": T, "series": seeds - dropped, "dropped": dropped, **row}


def timing():
    out = {"kernel_us": [], "ar1_garch11_ms": [], "arma11_garch11_ms": [], "simulated_forecast_ms": []}

    for T in (1000, 5000, 20000):
        y = simulate(T, AR_PARAMS, AR, seed=3)
        x = np.array(AR_PARAMS)
        model = ARMAGARCH(y, AR)
        fit = ARX(y, lags=1, volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False).fit(disp="off")
        am, theirs = fit.model, x[[0, 2, 1, 3, 4]]
        bounds = am.volatility.variance_bounds(am.resids(am.starting_values()))
        args = (np.zeros(T - 1), am.volatility.backcast(am.resids(am.starting_values())), bounds)
        start = time.perf_counter()
        # Plain Python recursion. norm.logpdf is vectorised and is not the bottleneck
        reference_filter(y, AR, x, y.var())
        python = (time.perf_counter() - start) * 1e6
        ll = lambda opt, grad: per_call_us(
            lambda: model._get_loglikelihood(x, optimized=opt, grad_method=grad), 50)
        out["kernel_us"].append({
            "T": T,
            "exact": round(ll(False, "numerical"), 1),
            "fast_log": round(ll(True, "numerical"), 1),
            "with_gradient": round(ll(False, "analytic"), 1),
            "arch": round(per_call_us(lambda: am._loglikelihood(theirs, *args), 50), 1),
            "python": round(python),
        })

    for T, seeds in ((500, 40), (1000, 40), (5000, 30), (20000, 15)):
        out["ar1_garch11_ms"].append(compare({
            "ours_estimate": lambda y: ours(y, AR, std_errors=False),
            "arch_estimate": lambda y: arch_ar(y, std_errors=False),
            "ours_with_se": lambda y: ours(y, AR),
            "arch_with_se": arch_ar,
        }, AR, AR_PARAMS, T, seeds))

    for T, seeds in ((1000, 20), (5000, 10)):
        out["arma11_garch11_ms"].append(compare({
            "ours_estimate": lambda y: ours(y, ARMA, std_errors=False),
            "ours_with_se": lambda y: ours(y, ARMA),
            "two_step": two_step,
        }, ARMA, ARMA_PARAMS, T, seeds))

    y = simulate(1000, AR_PARAMS, AR, seed=3)
    mine = ARMAGARCH(y, AR).fit(optimized=False)
    other = ARX(y, lags=1, volatility=GARCH(1, 0, 1), rescale=False).fit(disp="off")
    out["simulated_forecast_ms"].append({
        "horizon": 5, "paths": 5000,
        "ours": round(per_call_us(lambda: mine.get_forecast(5, "simulation", 5000), 1) / 1e3, 2),
        "arch": round(per_call_us(
            lambda: other.forecast(horizon=5, method="simulation", simulations=5000), 1) / 1e3, 2),
    })
    return out


def in_parallel(func, jobs):
    """Monte Carlo only: never used for anything that is timed."""
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        return list(pool.map(func, jobs, chunksize=10))


def _arch_gap(seed):
    y = simulate(5000, AR_PARAMS, AR, seed=seed)
    a, b = ours(y, AR, std_errors=False), arch_ar(y, std_errors=False)
    if a is None or b is None:
        return None
    model = ARMAGARCH(y, AR)
    ll = lambda p: -model._get_loglikelihood(p, optimized=False, grad_method="numerical")
    return np.abs(a - b), ll(a) - ll(b)


def _joint_and_two_step(job):
    T, seed = job
    y = simulate(T, ARMA_PARAMS, ARMA, seed=seed)
    a = ours(y, ARMA, std_errors=False)
    return None if a is None else (a, two_step(y))


def accuracy(reps=300):
    """Agreement with arch, and joint against two-step estimation of ARMA(1,1)-GARCH(1,1)."""
    diffs, gaps = zip(*filter(None, in_parallel(_arch_gap, range(reps))))
    out = {"vs_arch_T5000": {
        "series": len(gaps),
        "median_abs_param_diff": np.median(diffs, axis=0).round(6).tolist(),
        "max_abs_param_diff": np.max(diffs, axis=0).round(5).tolist(),
        "loglik_gain_min_median": [round(float(np.min(gaps)), 6), round(float(np.median(gaps)), 6)],
    }}
    for T in (1000, 5000):
        joint, steps = zip(*filter(None, in_parallel(_joint_and_two_step, [(T, s) for s in range(reps)])))
        rmse = lambda est: np.sqrt(np.mean((np.array(est) - ARMA_PARAMS) ** 2, axis=0)).round(4).tolist()
        out[f"joint_vs_two_step_T{T}"] = {
            "series": len(joint), "failed": reps - len(joint),
            "params": ["mu", "omega", "phi", "theta", "alpha", "beta"],
            "rmse_joint": rmse(joint), "rmse_two_step": rmse(steps),
        }
    return out


def _failures(job):
    order, params, T, seed = job
    y = simulate(T, params, order, seed=seed)
    return [ours(y, order, std_errors=False, optimized=optimized) is None for optimized in (True, False)]


def convergence(reps=1000):
    """Share of samples on which the optimizer reports failure."""
    out = []
    for name, order, params in (("AR(1)-GARCH(1,1)", AR, AR_PARAMS), ("ARMA(1,1)-GARCH(1,1)", ARMA, ARMA_PARAMS)):
        for T in (500, 1000, 2000):
            fast, exact = np.sum(in_parallel(_failures, [(order, params, T, s) for s in range(reps)]), axis=0)
            out.append({"model": name, "T": T, "samples": reps,
                        "failed_fast_log": int(fast), "failed_exact_log": int(exact)})
    return out


if __name__ == "__main__":
    parts = {"timing": timing, "accuracy": accuracy, "convergence": convergence}
    if len(sys.argv) != 2 or sys.argv[1] not in parts:
        sys.exit(__doc__)
    print(json.dumps(parts[sys.argv[1]](), indent=1))
