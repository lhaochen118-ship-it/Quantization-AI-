"""W0-03 — numerical checks of the SDV-KV identity/bound and the FRHTQ finite-rate allocation claims.

Run:  python3 proof_and_counterexample_tests.py  (numpy only, ~1 min on 4 vCPU; deterministic seeds)
Writes sdv_profiles.csv, frhtq_rcrit.csv and prints PASS/FAIL per check. CPU/synthetic only:
nothing here is LLM evidence (plan §11).
"""
from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent
FAIL = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        FAIL.append(name)


# ---------------------------------------------------------------- SDV-KV ---------------------------------------
def quant_token(x, bits):
    """per-token asymmetric min-max RTN over channels (KIVI-style value quantization). x: [d]."""
    lo, hi = x.min(), x.max()
    s = (hi - lo) / (2 ** bits - 1) if hi > lo else 1.0
    return np.round((x - lo) / s) * s + lo, s


def sd_quantize(V, bits, beta=1.0, order=None):
    """q_t = Q(v_t + beta*e_{t-1}); e_t = v_t + beta*e_{t-1} - q_t. Scale is computed on the carried input, so
    |e_t| <= step_t/2 always (no saturation by construction). Returns Q, E (residuals), steps."""
    T, d = V.shape
    idx = np.arange(T) if order is None else order
    Q, E, S = np.empty_like(V), np.empty_like(V), np.empty(T)
    e = np.zeros(d)
    for t in idx:
        u = V[t] + beta * e
        q, s = quant_token(u, bits)
        e = u - q
        Q[t], E[t], S[t] = q, e, s
    return Q, E, S


def rtn(V, bits):
    out = np.empty_like(V)
    for t in range(len(V)):
        out[t] = quant_token(V[t], bits)[0]
    return out


def profiles(T, rng):
    t = np.arange(T)
    P = {}
    P["uniform"] = np.ones(T)
    P["smooth"] = np.exp(-0.5 * ((t - 0.6 * T) / (0.15 * T)) ** 2)
    P["recency_exp"] = np.exp((t - T) / (0.05 * T))
    s = np.ones(T) * (0.5 / (T - 1)); s[0] = 0.5
    P["sink+uniform"] = s
    sp = np.zeros(T); sp[T // 3] = 1.0
    P["single_spike"] = sp
    P["bimodal"] = np.exp(-0.5 * ((t - 0.25 * T) / (0.03 * T)) ** 2) + np.exp(-0.5 * ((t - 0.75 * T) / (0.03 * T)) ** 2)
    P["alternating"] = np.where(t % 2 == 0, 1.0, 0.05)
    P["random_dirichlet"] = rng.dirichlet(np.ones(T) * 0.3)
    ms = np.exp((t - T) / (0.01 * T)); ms[0] += ms.sum()
    P["sink+local"] = ms
    return {k: v / v.sum() for k, v in P.items()}


def values(T, d, rng):
    """AR(1) along tokens, heavy-tailed channel scales (outlier channels as in real V caches)."""
    scale = np.exp(rng.normal(0, 0.6, d)); scale[rng.choice(d, 4, replace=False)] *= 8
    Z = rng.standard_t(5, size=(T, d))
    V = np.empty((T, d)); V[0] = Z[0]
    for i in range(1, T):
        V[i] = 0.7 * V[i - 1] + np.sqrt(1 - 0.49) * Z[i]
    return V * scale


def sdv_tests():
    rng = np.random.default_rng(0)
    T, d = 2048, 128
    V = values(T, d, rng)
    P = profiles(T, rng)
    # T1: telescoping identity  sum_t a_t (q_t - v_t) = sum_{t<T} (a_{t+1}-a_t) e_t - a_T e_T   (e_0 = 0)
    for bits in (2, 3, 4):
        Q, E, S = sd_quantize(V, bits)
        worst = 0.0
        for a in P.values():
            lhs = a @ (Q - V)
            rhs = (a[1:] - a[:-1]) @ E[:-1] - a[-1] * E[-1]
            worst = max(worst, np.abs(lhs - rhs).max() / (np.abs(lhs).max() + 1e-30))
        check(f"SDV identity bits={bits}", worst < 1e-10, f"max rel diff {worst:.2e}")
        # T2: bound ||err||_inf <= (TV(a) + a_T) * max_t ||e_t||_inf, and no saturation: |e_t| <= step_t/2
        sat = np.abs(E) > S[:, None] / 2 * (1 + 1e-9)
        check(f"SDV no-saturation bits={bits}", not sat.any(), f"violations {int(sat.sum())}")
        viol = 0
        for a in P.values():
            err = np.abs(a @ (Q - V)).max()
            bound = (np.abs(np.diff(a)).sum() + a[-1]) * np.abs(E).max()
            viol += err > bound * (1 + 1e-9)
        check(f"SDV TV bound bits={bits}", viol == 0, f"violations {viol}")
    # T3: profile sweep — measured error ratio SD/RTN vs white-noise prediction R = (sum(Δa)^2 + a_T^2)/sum a^2,
    #     leaky feedback beta* = sum a_t a_{t+1} / sum a_{t+1}^2 (prediction 1 - rho^2), shuffled-order control.
    rows = []
    perm = rng.permutation(T)
    for bits in (2, 3, 4):
        Qr = rtn(V, bits)
        Qs, _, _ = sd_quantize(V, bits)
        Qp, _, _ = sd_quantize(V, bits, order=perm)
        for name, a in P.items():
            y = a @ V
            e_r = np.linalg.norm(a @ Qr - y)
            e_s = np.linalg.norm(a @ Qs - y)
            e_p = np.linalg.norm(a @ Qp - y)
            beta = float(np.clip(a[:-1] @ a[1:] / (a[1:] @ a[1:]), 0.0, 1.0))  # beta>1 amplifies the carry
            Qb, _, _ = sd_quantize(V, bits, beta=beta)
            e_b = np.linalg.norm(a @ Qb - y)
            R = (np.sum(np.diff(a) ** 2) + a[-1] ** 2) / np.sum(a ** 2)
            rho = float(a[:-1] @ a[1:] / (a @ a))
            rows.append(dict(bits=bits, profile=name, TV=round(float(np.abs(np.diff(a)).sum()), 4),
                             rho1=round(rho, 4), pred_ratio_sd=round(float(np.sqrt(R)), 4),
                             meas_ratio_sd=round(e_s / e_r, 4), meas_ratio_shuffled=round(e_p / e_r, 4),
                             beta_star=round(beta, 4), meas_ratio_beta=round(e_b / e_r, 4),
                             pred_ratio_beta=round(float(np.sqrt(max(1 - rho ** 2, 0))), 4),
                             gate20_pass=e_s / e_r <= 0.8))
    with open(OUT / "sdv_profiles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Predictive check: sign of (SD better than RTN) predicted by R<1 on all profiles where |log R| is not tiny
    agree = [(r["pred_ratio_sd"] < 1) == (r["meas_ratio_sd"] < 1) for r in rows if abs(np.log(r["pred_ratio_sd"])) > 0.1]
    check("SDV white-noise model predicts sign", all(agree), f"{sum(agree)}/{len(agree)}")
    # Counterexamples must exist: alternating attention -> SD worse than RTN; single spike -> no gain
    alt = [r for r in rows if r["profile"] == "alternating"]
    check("SDV counterexample alternating (SD worse)", all(r["meas_ratio_sd"] > 1.0 for r in alt),
          str([r["meas_ratio_sd"] for r in alt]))
    sp = [r for r in rows if r["profile"] == "single_spike"]
    check("SDV counterexample single spike (SD worse, pred sqrt2)", all(r["meas_ratio_sd"] > 1.2 for r in sp),
          str([r["meas_ratio_sd"] for r in sp]))
    bet = [r["meas_ratio_beta"] <= max(r["meas_ratio_sd"], 1.0) * 1.05 for r in rows]
    check("SDV-beta never much worse than min(RTN, SD)", all(bet), f"{sum(bet)}/{len(bet)}")
    # Key quantization breaks the fixed-attention assumption: error feedback on K inflates the positive tail of
    # score errors (internal KV_SD_MECHANISM.md). Toy check with an outlier channel:
    K = values(T, d, rng); q = rng.normal(size=d) * 3
    Kr, Ks = rtn(K, 2), sd_quantize(K, 2)[0]
    tail_r = np.quantile((Kr - K) @ q, 0.999); tail_s = np.quantile((Ks - K) @ q, 0.999)
    check("K-side counterexample: SD inflates score-error tail", tail_s > tail_r, f"q99.9 sd/rtn={tail_s / tail_r:.2f}")
    return rows


# ---------------------------------------------------------------- FRHTQ ----------------------------------------
TIERS = [2, 3, 4, 8]  # INT tiers with real kernels; FP4 handled as a separate tier set in W1-02


def group_bytes(n, bits, g=128, scale_bytes=2, zero_bits=None):
    """Exact bytes for n weights quantized in groups of g: packed codes (padded to bytes per group) + fp16 scale
    + zero-point packed at `bits` (asymmetric). Padding counted."""
    zb = bits if zero_bits is None else zero_bits
    ngroups = -(-n // g)
    code = ngroups * (-(-g * bits // 8))
    meta = ngroups * scale_bytes + (-(-ngroups * zb // 8))  # zero-points bit-packed across groups (GPTQ qzeros)
    return code + meta


def measured_curve(W, g=128):
    """Real asymmetric RTN distortion (sum of squared error) for each tier, per weight row block."""
    out = {}
    Wg = W.reshape(-1, g)
    for b in TIERS:
        lo, hi = Wg.min(1, keepdims=True), Wg.max(1, keepdims=True)
        s = (hi - lo) / (2 ** b - 1)
        Q = np.round((Wg - lo) / s) * s + lo
        out[b] = float(((Q - Wg) ** 2).sum())
    return out


def exact_mckp(costs, dists, budget):
    """Exact multiple-choice knapsack via DP over a byte grid (costs are multiples of `unit`)."""
    unit = np.gcd.reduce([c for cs in costs for c in cs])
    B = budget // unit
    INF = 1e300
    dp = np.full(B + 1, INF); dp[0] = 0.0
    choice = []
    for cs, ds in zip(costs, dists):
        nd = np.full(B + 1, INF); ch = np.full(B + 1, -1)
        for j, (c, dd) in enumerate(zip(cs, ds)):
            c //= unit
            cand = np.full(B + 1, INF); cand[c:] = dp[:B + 1 - c] + dd
            m = cand < nd; nd[m] = cand[m]; ch[m] = j
        dp = nd; choice.append(ch)
    b = int(np.argmin(dp)); best = dp[b]
    plan = []
    for ch, cs in zip(reversed(choice), reversed(costs)):
        j = int(ch[b]); plan.append(j); b -= cs[j] // unit
    return best, plan[::-1]


def lagrange_hull(costs, dists, budget):
    """Greedy on each group's lower convex hull (Lagrangian relaxation), legal tiers only."""
    plan = [int(np.argmin(cs)) for cs in costs]
    used = sum(cs[p] for cs, p in zip(costs, plan))
    while True:
        best, bj = None, None
        for i, (cs, ds) in enumerate(zip(costs, dists)):
            p = plan[i]
            for j in range(len(cs)):
                if cs[j] > cs[p] and used - cs[p] + cs[j] <= budget:
                    slope = (ds[p] - ds[j]) / (cs[j] - cs[p])
                    if best is None or slope > best:
                        best, bj = slope, (i, j)
        if bj is None or best <= 0:
            break
        i, j = bj; used += costs[i][j] - costs[i][plan[i]]; plan[i] = j
    return sum(ds[p] for ds, p in zip(dists, plan)), plan


def highrate_waterfill(var, n, budget_bits_avg):
    """Classic reverse water-filling: b_i = avg + 0.5*log2(var_i / geomean), then round to nearest legal tier."""
    b = budget_bits_avg + 0.5 * np.log2(var / np.exp(np.mean(np.log(var))))
    frac_below = float(np.mean(b < min(TIERS)))
    legal = np.array([min(TIERS, key=lambda t: abs(t - x)) for x in b])
    return legal, frac_below


def frhtq_tests():
    rng = np.random.default_rng(1)
    G, n = 24, 128 * 32  # 24 groups (blocks of weights) so the exact DP is cheap
    sig = np.exp(rng.normal(0, 1.0, G))
    Ws = [rng.standard_t(4, size=n) * s for s in sig]
    curves = [measured_curve(W) for W in Ws]
    costs = [[group_bytes(n, b) for b in TIERS] for _ in range(G)]
    dists = [[c[b] for b in TIERS] for c in curves]
    rows = []
    for bpw in (2.0, 2.25, 2.5, 3.0, 3.5, 4.0):
        budget = int(sum(group_bytes(n, 2) for _ in range(G)) * (bpw / 2.0 + 0.0)) if bpw < 2.01 else int(bpw * n * G / 8 + G * (n // 128) * 2.5)
        budget = max(budget, sum(min(cs) for cs in costs))
        ex, _ = exact_mckp(costs, dists, budget)
        lh, pl = lagrange_hull(costs, dists, budget)
        var = np.array([W.var() for W in Ws])
        legal, frac_below = highrate_waterfill(var, n, bpw - 0.15)
        # repair the rounded waterfilling plan to the budget by demoting the cheapest-loss groups
        plan = [TIERS.index(int(b)) for b in legal]
        while sum(costs[i][p] for i, p in enumerate(plan)) > budget:
            cand = [(dists[i][p - 1] - dists[i][p], i) for i, p in enumerate(plan) if p > 0]
            _, i = min(cand); plan[i] -= 1
        wf = sum(dists[i][p] for i, p in enumerate(plan))
        uni_t = max([t for t in TIERS if sum(group_bytes(n, t) for _ in range(G)) <= budget], default=2)
        uni = sum(c[uni_t] for c in curves)
        rows.append(dict(target_bpw=bpw, budget_bytes=budget, eff_bpw=round(budget * 8 / (n * G), 4),
                         frac_waterfill_below_min_tier=round(frac_below, 3),
                         regret_uniform=round(uni / ex - 1, 4), regret_waterfill_rounded=round(wf / ex - 1, 4),
                         regret_lagrange_hull=round(lh / ex - 1, 4)))
    with open(OUT / "frhtq_rcrit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    check("FRHTQ exact DP <= hull greedy <= uniform", all(r["regret_lagrange_hull"] >= -1e-9 and r["regret_uniform"] >= -1e-9 for r in rows))
    # exhaustive enumeration agrees with DP on a tiny subset (4 groups x 4 tiers = 256 plans)
    sub_c, sub_d = costs[:4], dists[:4]
    bud = sum(group_bytes(n, 3) for _ in range(4))
    brute = min(sum(sub_d[i][p] for i, p in enumerate(pl)) for pl in itertools.product(range(4), repeat=4)
                if sum(sub_c[i][p] for i, p in enumerate(pl)) <= bud)
    check("FRHTQ DP == exhaustive (4 groups)", abs(exact_mckp(sub_c, sub_d, bud)[0] - brute) < 1e-6 * brute)
    # byte accounting: 4-bit g128 must be 4 + (16+4)/128 = 4.156 bpw, not 4.0
    check("FRHTQ byte ledger W4g128 = 4.156 bpw", abs(group_bytes(128 * 1024, 4) * 8 / (128 * 1024) - 4.15625) < 1e-9)
    return rows


if __name__ == "__main__":
    r1 = sdv_tests()
    r2 = frhtq_tests()
    for r in r2:
        print(r)
    print("FAILED:", FAIL if FAIL else "none")
    sys.exit(1 if FAIL else 0)
