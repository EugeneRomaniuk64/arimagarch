#include <math.h>
#include <stdbool.h>

static const double LOG_2PI = 1.8378770664093454836;


/**
 * Fast approximate natural logarithm.
 *
 * Decomposes x = 2^exp * m (m in [1,2)) via direct manipulation of the
 * IEEE-754 bit representation, then evaluates a degree-5 minimax
 * polynomial approximation of log(m) on that mantissa, before
 * recombining via log(x) = exp*log(2) + log(m). Roughly 2-4x faster
 * than libm log() at the cost of reduced precision; intended for use
 * inside the hot per-observation likelihood loop where log() is called
 * data_len times per optimizer iteration.
 *
 * @param x  Positive double to take the log of. Undefined behavior for
 *           x <= 0 (no domain check is performed).
 * @return   Approximate value of log(x).
 */
static inline double fast_log(double x) {
    union { double d; unsigned long long i; } u = { x }; // we can get the raw bits of the double as an integer

    // Extract exponent
    int exp = (int)((u.i >> 52) & 0x7FF) - 1023;
    
    // Extract mantissa
    u.i = (u.i & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m = u.d;
    
    // Minimax polynomial for log(m) on [1, 2), 1 iteration
    double y = (m - 1.0) / (m + 1.0);
    double y2 = y * y;
    double p = y * (2.0 + y2 * (0.66666666666 + y2 * 0.40000000000));
    
    // Recombine: log(x) = log(2^exp * m) = exp*log(2) + log(m)
    return exp * 0.6931471805599453 + p;
}

/**
 * DEFINE_LL(NAME, N, M, P, Q, LOGFN)
 *
 * Generates a specialized ARMA(N,M)-GARCH(P,Q) Gaussian log-likelihood
 * function named NAME, with N/M/P/Q baked in as compile-time constants
 * rather than runtime loop bounds. This lets the compiler fully unroll
 * and constant-fold the inner AR/MA/GARCH/ARCH loops (dead loops for
 * order-0 terms vanish entirely), which is significantly faster than
 * the single generic implementation for the small, fixed set of model
 * orders actually used in practice.
 *
 * Recursively computes, for i = pad..data_len-1:
 *   epsilon[i] = data[i] - mu - sum_j phis[j]*data[i-j-1]
 *                            - sum_j thetas[j]*epsilon[i-j-1]
 *   sigma2[i]  = omega + sum_j betas[j]*sigma2[i-j-1]
 *                      + sum_j alphas[j]*epsilon[i-j-1]^2
 * and accumulates the Gaussian log-likelihood contribution at each i.
 * epsilon and sigma2 are written in place as a side effect (indices
 * [0, pad) must already be seeded by the caller as history/warm-up).
 *
 * Returns -1e15 (an effectively -infinity sentinel, not NaN/inf, so
 * optimizers relying on ordinary float comparisons behave sanely) the
 * moment sigma2[i] becomes non-positive, since the model is invalid at
 * that point and evaluating log(sigma2[i]) would be undefined.
 *
 * LOGFN selects log() (exact, "_slow" variants) or fast_log()
 * (approximate, "_fast" variants) for the sigma2 log term.
 *
 * @param data     Full observed series, length data_len.
 * @param data_len Length of data/epsilon/sigma2.
 * @param pad      Index to start recursing from; entries before this
 *                 are pre-seeded history, not computed here.
 * @param mu       ARMA constant term.
 * @param omega    GARCH constant term.
 * @param phis     AR coefficients, length N.
 * @param thetas   MA coefficients, length M.
 * @param alphas   ARCH coefficients, length Q.
 * @param betas    GARCH coefficients, length P.
 * @param epsilon  Output/scratch buffer for residuals, length data_len.
 * @param sigma2   Output/scratch buffer for conditional variances,
 *                 length data_len.
 * @return         Total Gaussian log-likelihood over i = pad..data_len-1,
 *                 or -1e15 if sigma2 ever becomes non-positive.
 */
#define DEFINE_LL(NAME, N, M, P, Q, LOGFN) \
static double NAME( \
    double * restrict data, \
    int data_len, \
    int pad, \
    double mu, \
    double omega, \
    double * restrict phis, \
    double * restrict thetas, \
    double * restrict alphas, \
    double * restrict betas, \
    double * restrict epsilon, \
    double * restrict sigma2 \
) { \
    double ll = 0.0; \
    for (int i = pad; i < data_len; i++) { \
        /*AR terms*/ \
        epsilon[i] = data[i] - mu; \
        for (int j = 0; j < N; j++) \
            epsilon[i] -= phis[j] * data[i - j - 1]; \
        /*MA terms*/ \
        for (int j = 0; j < M; j++) \
            epsilon[i] -= thetas[j] * epsilon[i - j - 1]; \
        /*GARCH terms*/ \
        sigma2[i] = omega; \
        for (int j = 0; j < P; j++) \
            sigma2[i] += betas[j] * sigma2[i - j - 1]; \
        /*ARCH terms*/ \
        for (int j = 0; j < Q; j++) \
            sigma2[i] += alphas[j] * epsilon[i - j - 1] * epsilon[i - j - 1]; \
        if (sigma2[i] <= 0.0) return -1e15; \
        ll -= 0.5 * (LOG_2PI + LOGFN(sigma2[i]) + epsilon[i] * epsilon[i] / sigma2[i]); \
    } \
    return ll; \
} 


// Slow implementations
DEFINE_LL(ll_0000_slow, 0,0,0,0, log)
DEFINE_LL(ll_1000_slow, 1,0,0,0, log)
DEFINE_LL(ll_0100_slow, 0,1,0,0, log)
DEFINE_LL(ll_0010_slow, 0,0,1,0, log)
DEFINE_LL(ll_0001_slow, 0,0,0,1, log)
DEFINE_LL(ll_1100_slow, 1,1,0,0, log)
DEFINE_LL(ll_1010_slow, 1,0,1,0, log)
DEFINE_LL(ll_1001_slow, 1,0,0,1, log)
DEFINE_LL(ll_0101_slow, 0,1,0,1, log)
DEFINE_LL(ll_0110_slow, 0,1,1,0, log)
DEFINE_LL(ll_0011_slow, 0,0,1,1, log)
DEFINE_LL(ll_1110_slow, 1,1,1,0, log)
DEFINE_LL(ll_0111_slow, 0,1,1,1, log)
DEFINE_LL(ll_1011_slow, 1,0,1,1, log)
DEFINE_LL(ll_1101_slow, 1,1,0,1, log)
DEFINE_LL(ll_1111_slow, 1,1,1,1, log)

/**
 * Runtime-general (non-unrolled) ARMA(n,m)-GARCH(p,q) log-likelihood.
 *
 * Fallback used when the requested order isn't one of the 16 combinations
 * DEFINE_LL specializes for (see log_likelihood's dispatch switch). Same
 * recursion and semantics as the DEFINE_LL-generated functions, but with
 * n/m/p/q as runtime loop bounds instead of compile-time constants, so
 * the compiler can't unroll/constant-fold the inner loops. Always uses
 * exact log(), not fast_log().
 *
 * @param data     Full observed series, length data_len.
 * @param data_len Length of data/epsilon/sigma2.
 * @param pad      Index to start recursing from.
 * @param n,m,p,q  AR, MA, ARCH, and GARCH orders respectively.
 * @param mu       ARMA constant term.
 * @param omega    GARCH constant term.
 * @param phis     AR coefficients, length n.
 * @param thetas   MA coefficients, length m.
 * @param alphas   ARCH coefficients, length q.
 * @param betas    GARCH coefficients, length p.
 * @param epsilon  Output/scratch buffer for residuals, length data_len.
 * @param sigma2   Output/scratch buffer for conditional variances,
 *                 length data_len.
 * @return         Total Gaussian log-likelihood, or -1e15 if sigma2
 *                 ever becomes non-positive.
 */
static double ll_generic_slow(
    double * restrict data, 
    int data_len,
    int pad,
    int n, int m, int p, int q,
    double mu, 
    double omega, 
    double * restrict phis, 
    double * restrict thetas, 
    double * restrict alphas, 
    double * restrict betas, 
    double * restrict epsilon, 
    double * restrict sigma2
) {
    double ll = 0.0; 
    for (int i = pad; i < data_len; i++) { 
        /*AR terms*/ 
        epsilon[i] = data[i] - mu; 
        for (int j = 0; j < n; j++) 
            epsilon[i] -= phis[j] * data[i - j - 1]; 

        /*MA terms*/ 
        for (int j = 0; j < m; j++) 
            epsilon[i] -= thetas[j] * epsilon[i - j - 1]; 

        /*GARCH terms*/ 
        sigma2[i] = omega; 
        for (int j = 0; j < p; j++) 
            sigma2[i] += betas[j] * sigma2[i - j - 1]; 
        
        /*ARCH terms*/ 
        for (int j = 0; j < q; j++) 
            sigma2[i] += alphas[j] * epsilon[i - j - 1] * epsilon[i - j - 1]; 

        if (sigma2[i] <= 0.0) return -1e15; 

        ll -= 0.5 * (LOG_2PI + log(sigma2[i]) + epsilon[i] * epsilon[i] / sigma2[i]); 
    }
    
    return ll; 
}


// Fast implementations
DEFINE_LL(ll_0000_fast, 0,0,0,0, fast_log)
DEFINE_LL(ll_1000_fast, 1,0,0,0, fast_log)
DEFINE_LL(ll_0100_fast, 0,1,0,0, fast_log)
DEFINE_LL(ll_0010_fast, 0,0,1,0, fast_log)
DEFINE_LL(ll_0001_fast, 0,0,0,1, fast_log)
DEFINE_LL(ll_1100_fast, 1,1,0,0, fast_log)
DEFINE_LL(ll_1010_fast, 1,0,1,0, fast_log)
DEFINE_LL(ll_1001_fast, 1,0,0,1, fast_log)
DEFINE_LL(ll_0101_fast, 0,1,0,1, fast_log)
DEFINE_LL(ll_0110_fast, 0,1,1,0, fast_log)
DEFINE_LL(ll_0011_fast, 0,0,1,1, fast_log)
DEFINE_LL(ll_1110_fast, 1,1,1,0, fast_log)
DEFINE_LL(ll_0111_fast, 0,1,1,1, fast_log)
DEFINE_LL(ll_1011_fast, 1,0,1,1, fast_log)
DEFINE_LL(ll_1101_fast, 1,1,0,1, fast_log)
DEFINE_LL(ll_1111_fast, 1,1,1,1, fast_log)

/**
 * Runtime-general (non-unrolled) ARMA(n,m)-GARCH(p,q) log-likelihood,
 * using fast_log() instead of exact log().
 *
 * Same semantics as ll_generic_slow; used as the fallback branch of
 * log_likelihood(optimized=true) for orders outside the 16 specialized
 * cases. See ll_generic_slow for full parameter documentation.
 *
 * @return Total Gaussian log-likelihood, or -1e15 if sigma2 ever
 *         becomes non-positive.
 */
static double ll_generic_fast(
    double * restrict data, 
    int data_len,
    int pad,
    int n, int m, int p, int q,
    double mu, 
    double omega, 
    double * restrict phis, 
    double * restrict thetas, 
    double * restrict alphas, 
    double * restrict betas, 
    double * restrict epsilon, 
    double * restrict sigma2
) {
    double ll = 0.0; 
    for (int i = pad; i < data_len; i++)
    { 
        /*AR terms*/ 
        epsilon[i] = data[i] - mu; 
        for (int j = 0; j < n; j++)
        {
            epsilon[i] -= phis[j] * data[i - j - 1]; 
        }

        /*MA terms*/ 
        for (int j = 0; j < m; j++)
        {
            epsilon[i] -= thetas[j] * epsilon[i - j - 1]; 
        }

        /*GARCH terms*/ 
        sigma2[i] = omega; 
        for (int j = 0; j < p; j++)
        {
            sigma2[i] += betas[j] * sigma2[i - j - 1]; 
        }

        /*ARCH terms*/ 
        for (int j = 0; j < q; j++)
        {
            sigma2[i] += alphas[j] * epsilon[i - j - 1] * epsilon[i - j - 1]; 
        }

        if (sigma2[i] <= 0.0) return -1e15;

        ll -= 0.5 * (LOG_2PI + fast_log(sigma2[i]) + epsilon[i] * epsilon[i] / sigma2[i]); 
    }

    
    return ll; 
}


double log_likelihood(
    double * restrict data,
    int data_len,
    int pad,
    int * restrict order,
    double * restrict params, // [n_params]
    double * restrict epsilon, // [data_len]
    double * restrict sigma2, // [data_len]
    bool optimized
) {
    int n = order[0];
    int m = order[1];
    int p = order[2];
    int q = order[3];


    double mu = params[0];
    double omega = params[1];

    double *phis = params + 2;
    double *thetas = params + 2 + n;
    double *alphas = params + 2 + n + m;
    double *betas = params + 2 + n + m + q;

    // Only orders in {0,1} map to a unique key: without this guard e.g.
    // ARCH(10) (key 10) would be dispatched to the GARCH(1,0) kernel.
    int key = (n <= 1 && m <= 1 && p <= 1 && q <= 1)
        ? n * 1000 + m * 100 + p * 10 + q
        : -1;
    if (optimized) {
        switch (key)
        {
            case 0:
                return ll_0000_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1000:
                return ll_1000_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 100:
                return ll_0100_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 10:
                return ll_0010_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1:
                return ll_0001_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1100:
                return ll_1100_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 110:
                return ll_0110_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 11:
                return ll_0011_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1010:
                return ll_1010_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 101:
                return ll_0101_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1001:
                return ll_1001_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1110:
                return ll_1110_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 111:
                return ll_0111_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1011:
                return ll_1011_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1101:
                return ll_1101_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1111:
                return ll_1111_fast(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            default:
                return ll_generic_fast(data, data_len, pad, n, m, p, q, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
        }
    } else
    {
        switch (key)
        {
            case 0:
                return ll_0000_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1000:
                return ll_1000_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 100:
                return ll_0100_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 10:
                return ll_0010_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1:
                return ll_0001_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1100:
                return ll_1100_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 110:
                return ll_0110_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 11:
                return ll_0011_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1010:
                return ll_1010_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 101:
                return ll_0101_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1001:
                return ll_1001_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1110:
                return ll_1110_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 111:
                return ll_0111_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1011:
                return ll_1011_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1101:
                return ll_1101_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            case 1111:
                return ll_1111_slow(data, data_len, pad, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
            default:
                return ll_generic_slow(data, data_len, pad, n, m, p, q, mu, omega, phis, thetas, alphas, betas, epsilon, sigma2);
        }
    }
}
