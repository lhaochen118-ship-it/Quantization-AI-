# analyze_v17_e02.py — H-E02 (PROTOCOL_V17_W1.md §4), computed after the fact on all E03 cells in results_v17.json.
# Target on A (selection split, fit-free): g = NLL_A(tier) - NLL_A(seqnorm)  (> 0: seqnorm better), y = 1[g > 0].
# Predictors (fit data only): delta_dec = J_f0(a_seqnorm)/J_f0(a_tier); controls: 1/ESS and top-1% sequence mass (top1_mass).
# Gate: delta_dec beats BOTH controls (Spearman with g) in >= 2 model families, else recorded as failed.
import json, os, collections
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
E = json.load(open(os.path.join(HERE, "..", "results_v17.json")))["e03"]
T, S = "b0(tier)", "b100(seqnorm)"
rows = []
for cell, r in E.items():
    a = r.get("A_nats", {}); tm = r.get("telemetry") or {}
    if T in a and S in a and r.get("delta_dec") is not None and tm.get("ESS"):
        fam = cell.split("-")[1] if cell.split("-")[0] in ("e08", "e09", "c", "e05", "e11", "far", "h", "t", "w2") else cell.split("-")[0]
        rows.append(dict(cell=cell, fam=fam, g=a[T] - a[S], dd=r["delta_dec"], iess=1.0 / tm["ESS"], top1=tm["top1_mass"]))

def auc(x, y):
    x, y = np.asarray(x), np.asarray(y, bool)
    if y.all() or (~y).all(): return None
    p, n = x[y], x[~y]
    return float((np.sum(p[:, None] > n[None, :]) + 0.5 * np.sum(p[:, None] == n[None, :])) / (len(p) * len(n)))

def stats(R):
    g = [r["g"] for r in R]; y = [r["g"] > 0 for r in R]
    out = {"n": len(R), "n_seqnorm_better": int(sum(y))}
    for k in ("dd", "iess", "top1"):
        x = [r[k] for r in R]
        rho = spearmanr(x, g).correlation if len(R) >= 3 and len(set(x)) > 1 else None
        out[k] = {"spearman_g": None if rho is None or np.isnan(rho) else float(rho), "auc_y": auc(x, y)}
    return out

res = {"all": stats(rows), "by_family": {}}
for f in sorted({r["fam"] for r in rows}):
    R = [r for r in rows if r["fam"] == f]
    res["by_family"][f] = stats(R)
wins = [f for f, s in res["by_family"].items()
        if s["dd"]["spearman_g"] is not None and all(s[c]["spearman_g"] is not None and s["dd"]["spearman_g"] > s[c]["spearman_g"] for c in ("iess", "top1"))]
res["families_where_delta_dec_beats_both"] = wins
res["gate_pass"] = len(wins) >= 2
res["cells"] = rows
json.dump(res, open(os.path.join(HERE, "..", "results_v17_e02.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1))
