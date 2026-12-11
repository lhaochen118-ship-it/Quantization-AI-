# darq_cpu.py — V17 M1/DARQ step 3 on CPU (PDF §07 pseudocode), W3 T-jobs that carry u_s dumps.
# Candidates a = plans of the beta family + MoM8 (alloc_*.pt, same E). Contrast vs the tier anchor per row:
#   c_a[r] = E_r(b_a[r]) - E_r(b_tier[r]).
# Scoring uses the HELD-OUT fit-domain dump (independent C4 draw, fisher_seqZ__c4_multi_s{1000+seed}.pt), never NLL:
#   dJ_beta(a) = sum_s T_s^(1-beta) u_s . c_a   (u_s = z_s / T_s), relative to J_beta(tier) = sum_s T_s^(1-beta) u_s . e_tier
# scenario-robust UCB: UCB(a) = max_beta q95 over document bootstrap of dJ_beta(a)/J_beta(tier); tier has UCB 0.
# DARQ-K: the K lowest-UCB candidates (tier always kept as fallback) are "quantized" = their measured NLL on A is used,
# the best on A is locked and reported on B. K = 1 uses no NLL at all. Compared with the A-selector over all
# candidates (V17-A2) and with tier. Output: darq_cpu.json next to this file. Read-only on results.
import glob, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
sys.path.insert(0, os.path.join(HERE, "..", "..", "qlab"))
import analyze_v17 as A  # noqa: E402

CANDS = ["tierF__c4_multi__b25", "tierF__c4_multi__b50", "tierF__c4_multi__b75", "tierF__c4_multi__b100",
         "tierF__c4_multi__mom8"]
TIER = "tier_row_fisher_234"
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_vec(jd, keys, rows, name, E, tiers):
    al = torch.load(A._find(jd, f"alloc_{name}.pt"))
    out = []
    for k, r in zip(keys, rows):
        b = al[k].long().numpy()
        idx = np.array([tiers.index(int(x)) for x in range(10) if x in tiers])  # noqa: F841 (doc)
        e = E[k].double().numpy() if hasattr(E[k], "numpy") else np.asarray(E[k], dtype=np.float64)
        col = np.array([tiers.index(int(x)) for x in b])
        out.append(e[np.arange(r), col])
    return np.concatenate(out)


def cell(jd, n_boot=2000, seed=0):
    sd = int(os.path.basename(jd).rsplit("-s", 1)[1])
    zf = A._find(jd, f"fisher_seqZ__c4_multi_s{1000 + sd}.pt")
    dr = A._find(jd, "dr_curves.pt")
    if not (os.path.exists(zf) and os.path.exists(dr)):
        return None
    z = torch.load(zf, weights_only=False)
    d = torch.load(dr, weights_only=False)
    keys, rows, tiers = z["keys"], z["rows"], [int(t) for t in d["tiers"]]
    U = z["U"].float().numpy()                                   # [S, N]
    T = z["T"].double().numpy()
    names = [TIER] + [c for c in CANDS if os.path.exists(A._find(jd, f"alloc_{c}.pt"))]
    e = {n: load_vec(jd, keys, rows, n, d["E"], tiers) for n in names}
    proj_tier = U @ e[TIER]                                       # [S]
    proj = {n: U @ (e[n] - e[TIER]) for n in names if n != TIER}  # per-sequence contrast projections
    S = len(T); rng = np.random.default_rng(seed)
    boots = [rng.integers(0, S, S) for _ in range(n_boot)]
    ucb, point = {TIER: 0.0}, {}
    for n, p in proj.items():
        worst = -np.inf
        for b in BETAS:
            w = T ** (1.0 - b)
            rel = np.array([(w[i] * p[i]).sum() / (w[i] * proj_tier[i]).sum() for i in boots])
            worst = max(worst, float(np.quantile(rel, 0.95)))
            point.setdefault(n, {})[f"b{int(b * 100)}"] = float((w * p).sum() / (w * proj_tier).sum())
        ucb[n] = worst
    # measured NLL (A = [0,128), B = [128,n))
    L = {n: A.nll(jd, n) for n in names}
    if any(v is None for v in L.values()):
        return None
    nw = min(len(v) for v in L.values()); L = {k: np.asarray(v[:nw]) for k, v in L.items()}
    a_mean = {k: float(v[:128].mean()) for k, v in L.items()}
    b_vs_tier = {k: float((v[128:] - L[TIER][128:]).mean()) for k, v in L.items()}
    order = sorted(names, key=lambda n: ucb[n])
    res = {"ucb": ucb, "proxy_point": point, "order": order, "B_minus_tier": b_vs_tier}
    for K in (1, 2, 3):
        pool = list(dict.fromkeys(order[:K] + [TIER]))           # tier always kept as fallback
        pick = order[0] if K == 1 else min(pool, key=lambda n: a_mean[n])
        res[f"darq_K{K}"] = {"pick": pick, "B_minus_tier": b_vs_tier[pick], "forwards": len(pool) if K > 1 else 0}
    sel = min(names, key=lambda n: a_mean[n])
    res["selector_A_all"] = {"pick": sel, "B_minus_tier": b_vs_tier[sel], "forwards": len(names)}
    res["oracle_B"] = {"pick": min(names, key=lambda n: b_vs_tier[n]), "B_minus_tier": min(b_vs_tier.values())}
    return res


def main():
    out = {}
    for jd in sorted(glob.glob(os.path.join(RES, "v17-t-*"))):
        r = cell(jd)
        if r is not None:
            out[os.path.basename(jd)] = r
            print(os.path.basename(jd), {k: (v["pick"].split("__")[-1], round(v["B_minus_tier"], 4))
                                         for k, v in r.items() if k.startswith(("darq", "selector", "oracle"))})
    json.dump(out, open(os.path.join(HERE, "darq_cpu.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
