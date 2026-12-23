#ifndef ARMAGARCH_H
#define ARMAGARCH_H

#include <stdbool.h>

/**
 * Public entry point: ARMA(n,m)-GARCH(p,q) Gaussian log-likelihood.
 *
 * Unpacks (n, m, p, q) from order and the corresponding coefficient
 * slices from the flat params array (layout: [mu, omega, phis(n),
 * thetas(m), alphas(q), betas(p)] — note alphas precede betas, matching
 * the alpha=ARCH/beta=GARCH convention used throughout this library),
 * then dispatches to the fastest available implementation:
 *
 *   - If (n,m,p,q) matches one of the 16 combinations DEFINE_LL
 *     specializes for (each order in {0,1}), calls that unrolled
 *     variant directly via a dense integer switch on
 *     key = n*1000 + m*100 + p*10 + q.
 *   - Otherwise falls back to ll_generic_slow/ll_generic_fast, which
 *     support arbitrary orders at the cost of non-unrolled loops.
 *
 * `optimized` selects between the fast_log()-based "_fast" family
 * (lower precision, higher throughput — intended for the bulk of
 * optimizer iterations) and the exact log()-based "_slow" family
 *
 * @param data      Full observed series, length data_len.
 * @param data_len  Length of data/epsilon/sigma2.
 * @param pad       Index to start recursing from (see DEFINE_LL).
 * @param order     [n, m, p, q]: AR, MA, ARCH, GARCH orders.
 * @param params    Flat parameter vector: [mu, omega, phis, thetas,
 *                  alphas, betas], sized 2 + n + m + p + q.
 * @param epsilon   Output/scratch buffer for residuals, length data_len.
 * @param sigma2    Output/scratch buffer for conditional variances,
 *                  length data_len.
 * @param optimized If true, use fast_log() (approximate); if false,
 *                  use exact log().
 * @return          Total Gaussian log-likelihood over i = pad..data_len-1,
 *                  or -1e15 if sigma2 ever becomes non-positive at any
 *                  step (signals an invalid parameter region to the
 *                  optimizer).
 */
double log_likelihood(
    double * restrict data,
    int data_len,
    int pad,
    int * restrict order,
    double * restrict params,
    double * restrict epsilon,
    double * restrict sigma2,
    bool optimized
);

/**
 * Analytic gradient of the ARMA(n,m)-GARCH(p,q) Gaussian log-likelihood
 * with respect to every model parameter.
 *
 * Rather than finite-differencing log_likelihood(), this computes the
 * gradient in closed form via the chain rule, by first recursively
 * propagating d(epsilon_t)/d(theta_k) and d(sigma2_t)/d(theta_k) forward
 * through time for every parameter theta_k (mu, omega, phis, thetas,
 * alphas, betas), then combining them into d(log-likelihood)/d(theta_k)
 * at each t using the standard Gaussian log-density derivative:
 *
 *   d ll_t / d theta_k = -d_sig2_t/(2*sigma2_t)
 *                        - eps_t * d_eps_t / sigma2_t
 *                        + eps_t^2 * d_sig2_t / (2*sigma2_t^2)
 *
 * The d_eps/d_sig2 recursions mirror the structure of log_likelihood's
 * own epsilon_t/sigma2_t recursion, differentiated term by term:
 *   - d(epsilon_t)/d(mu)      = -1 - sum_j thetas[j] * d(epsilon_{t-j-1})/d(mu)
 *   - d(epsilon_t)/d(phi_i)   = -data[t-i-1] - sum_j thetas[j]*d(epsilon_{t-j-1})/d(phi_i)
 *   - d(epsilon_t)/d(theta_i) = -epsilon[t-i-1] - sum_j thetas[j]*d(epsilon_{t-j-1})/d(theta_i)
 *   - d(epsilon_t)/d(alpha_i) = d(epsilon_t)/d(beta_i) = 0 (alpha/beta
 *     only enter through sigma2, never directly through epsilon)
 *   - d(sigma2_t)/d(theta_k)  = sum_j 2*alphas[j]*epsilon[t-j-1]*d(epsilon_{t-j-1})/d(theta_k)
 *                               + sum_j betas[j] * d(sigma2_{t-j-1})/d(theta_k)
 *     with the extra seed term omega's own derivative (=1 w.r.t. omega,
 *     0 otherwise), alpha_i's own derivative (= epsilon[t-i-1]^2 w.r.t.
 *     alpha_i), and beta_i's own derivative (= sigma2[t-i-1] w.r.t. beta_i).
 *
 * d_eps and d_sig2 are dense [data_len, n_params] row-major buffers
 * holding the full derivative history for every parameter at every
 * time step — needed because the recursions above reference their own
 * past values at each lag, for every parameter simultaneously. Entries
 * before `pad` are assumed pre-seeded by the caller (as history/warm-up,
 * with zero derivatives), matching log_likelihood's `pad` convention.
 *
 * grad is accumulated in place (not reset to zero internally) — the
 * caller is responsible for zero-initializing grad, d_eps, and d_sig2
 * before calling.
 *
 * Parameter layout in params/grad matches log_likelihood: [mu, omega,
 * phis(n), thetas(m), alphas(q), betas(p)], n_params = 2 + n + m + p + q.
 *
 * @param data     Full observed series, length data_len.
 * @param data_len Length of data/epsilon/sigma2.
 * @param pad      Index to start recursing from; entries before this
 *                 are pre-seeded history and not computed here.
 * @param order    [n, m, p, q]: AR, MA, ARCH, and GARCH orders.
 * @param params   Flat parameter vector: [mu, omega, phis, thetas,
 *                 alphas, betas], length n_params.
 * @param epsilon  Fitted residuals, length data_len (as computed by
 *                 log_likelihood at these same params).
 * @param sigma2   Fitted conditional variances, length data_len (as
 *                 computed by log_likelihood at these same params).
 * @param d_eps    Output/scratch buffer, shape [data_len, n_params]
 *                 row-major: d(epsilon_t)/d(param_i) at each t.
 * @param d_sig2   Output/scratch buffer, shape [data_len, n_params]
 *                 row-major: d(sigma2_t)/d(param_i) at each t.
 * @param grad     Output buffer, length n_params: accumulated gradient
 *                 of the total log-likelihood w.r.t. each parameter.
 *                 Must be zero-initialized by the caller before the call.
 */
void compute_gradient(
    double * restrict data,
    int data_len,
    int pad,
    int * restrict order,
    double * restrict params,
    double * restrict epsilon,
    double * restrict sigma2,
    double * restrict d_eps,
    double * restrict d_sig2,
    double * restrict grad
);

#endif