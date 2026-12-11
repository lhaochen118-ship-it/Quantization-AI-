"""v17lib — CPU library of the V17 program ("Beyond Robust Fisher", plan PDF §03-§07).

Everything the decision-aware analyses need once a GPU job has dumped
  dr_curves.pt          E[key] : [rows, len(TIERS_FULL)] per-row output distortion of GPTQ at each tier, F = main Fisher
  fisher_seqZ__<spec>.pt U : [S, rows_total] bf16, u_s = z_s / T_s ; T : [S] ; keys / rows in the same order
  alloc_*.pt / nll_*.pt plans and per-window actual NLL (paired across plans)
No GPU, no model. All functions are numpy (float64).
"""
import math
import numpy as np


# ------------------------------------------------------------------ estimators (Prop. 1, I05, I07, I08)
def beta_estimator(Z, T, beta):
    """f_beta = sum_s z_s / T_s^beta  (beta 0 pooled, 1 seqnorm). Z: [S, d] energies, T: [S]. Zero-energy rows skipped."""
    T = np.asarray(T, dtype=np.float64)
    w = np.where(T > 0, np.power(np.maximum(T, 1e-300), -float(beta)), 0.0)
    return (np.asarray(Z, dtype=np.float64) * w[:, None]).sum(0)


def beta_from_u(U, T, beta, idx=None):
    """same estimator from the dumped u_s = z_s/T_s: z_s / T_s^beta = u_s * T_s^(1-beta). Optional row subset idx."""
    T = np.asarray(T, dtype=np.float64)
    w = np.where(T > 0, np.power(np.maximum(T, 1e-300), 1.0 - float(beta)), 0.0)
    if idx is not None:
        w = w[idx]
    return w @ U if U.ndim == 2 else w * U


def cov_identity(Z):
    """Prop. 1 terms: f0 (pooled, normalised), f1 (seqnorm), Cov(T,u)/E[T] (== f0 - f1)."""
    Z = np.asarray(Z, dtype=np.float64)
    T = Z.sum(1); U = Z / T[:, None]
    f0 = Z.sum(0) / T.sum(); f1 = U.mean(0)
    cov = ((T - T.mean())[:, None] * (U - U.mean(0))).mean(0) / T.mean()
    return f0, f1, cov


def ess(T):
    T = np.asarray(T, dtype=np.float64)
    return float(T.sum() ** 2 / max((T ** 2).sum(), 1e-300))


# ------------------------------------------------------------------ allocation (same contract as jobs.lagrangian_alloc)
def alloc_lagrange(D, C, budget):
    """min sum D[i, ch_i] s.t. sum C[i, ch_i] <= budget; one option per item. Bisection on lambda + greedy fill,
    numerically the same algorithm as experiments/qlab/jobs.py:lagrangian_alloc (copied, not imported: no torch)."""
    N, K = D.shape
    if C.min(1).sum() > budget:
        raise ValueError("infeasible")
    choose = lambda lam: np.argmin(D + lam * C, axis=1)
    cost = lambda ch: C[np.arange(N), ch].sum()
    lo, hi = 0.0, 1.0
    while cost(choose(hi)) > budget:
        hi *= 4.0
    if cost(choose(lo)) <= budget:
        return choose(lo)
    for _ in range(200):
        mid = math.sqrt(lo * hi) if lo > 0 else hi / 1e6
        if cost(choose(mid)) > budget:
            lo = mid
        else:
            hi = mid
        if hi / max(lo, 1e-300) < 1 + 1e-12:
            break
    ch = choose(hi)
    # greedy fill of the leftover budget with the best distortion-per-cost upgrades (as jobs.py)
    left = budget - cost(ch)
    rows = np.arange(N)
    cur_d, cur_c = D[rows, ch], C[rows, ch]
    gain = (cur_d[:, None] - D) / np.maximum(C - cur_c[:, None], 1e-12)
    gain[(C - cur_c[:, None]) <= 0] = -np.inf
    gain[(cur_d[:, None] - D) <= 0] = -np.inf
    best = gain.argmax(1)
    order = np.argsort(-gain[rows, best])
    for i in order:
        j = best[i]
        if not np.isfinite(gain[i, j]):
            break
        dc = C[i, j] - C[i, ch[i]]
        if dc <= left:
            ch[i] = j; left -= dc
    return ch


def topk_exact(g, k):
    return list(np.argsort(-np.asarray(g))[:k])


# ------------------------------------------------------------------ decision geometry (Prop. 2-3, I17)
def proxy(f, Ebits):
    """J_f(a) = sum_r f_r E_r(b_r(a)); Ebits = E evaluated at the plan's bits (vector over rows)."""
    return float(np.dot(f, Ebits))


def regret_bound_terms(e, D_star, D_hat):
    """Prop. 2: J_f*(a_hat) - J_f*(a*) <= eps + e.[D(a*) - D(a_hat)] <= eps + ||e|| ||D(a*) - D(a_hat)||."""
    c = D_star - D_hat
    return float(np.dot(e, c)), float(np.linalg.norm(e) * np.linalg.norm(c))


def delta_dec(J_pool_of_plan_beta, J_pool_of_plan_pool):
    """A0 statistic: how much worse the beta-plan is under the pooled proxy (calibration data only)."""
    return float(J_pool_of_plan_beta / max(J_pool_of_plan_pool, 1e-300))


def boundary_margin(gains, k):
    """Prop. 3 margin g_(k) - g_(k+1) of equal-cost top-k."""
    s = np.sort(np.asarray(gains))[::-1]
    return float(s[k - 1] - s[k]) if len(s) > k else float("inf")


# ------------------------------------------------------------------ statistics (§22): paired, clustered, no p=0
def paired_cluster_boot(diff, clusters=None, B=10000, seed=0):
    """mean of paired per-window differences, bootstrap over clusters (contiguous windows = document clusters).
    Returns mean, 95% CI, one-sided p (P[mean <= 0]) with the +1 correction (never 0)."""
    diff = np.asarray(diff, dtype=np.float64)
    if clusters is None:
        clusters = np.arange(len(diff))
    uc = np.unique(clusters)
    sums = np.array([diff[clusters == c].sum() for c in uc]); cnt = np.array([(clusters == c).sum() for c in uc])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uc), size=(B, len(uc)))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    p = (1 + (m <= 0).sum()) / (B + 1)
    return float(diff.mean()), (float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))), float(p)


def holm(pvals):
    p = np.asarray(pvals, dtype=np.float64); n = len(p); o = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (n - r) * p[i]); adj[i] = min(1.0, run)
    return adj
