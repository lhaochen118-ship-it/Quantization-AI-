"""Items 1-2: Fisher / marginal-value heterogeneity from dr_curves.pt and the proxy's predicted gains.
Loads one dr_curves.pt at a time."""
import json, sys, gc
import numpy as np, torch
from smol_diag_common import *

TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
J = lambda b: TIERS.index(b)
out = {}
for m in MODELS:
    p = dr_path(m)
    E, F = load_dr(p)
    keys = sorted(E, key=lambda k: (key_split(k)[0], TYPES.index(key_split(k)[1])))
    nL = max(key_split(k)[0] for k in keys) + 1
    shapes = {k: (E[k].shape[0], cols_of(m, k)) for k in keys}
    # consistency of F/E across jobs (other target, other worker)
    alt = sorted(glob.glob(os.path.join(RES, f"wq-{m}-w2g64*", "**", "dr_curves.pt"), recursive=True))[0]
    E2, F2 = load_dr(alt)
    cF = np.corrcoef(np.log(np.concatenate([F[k] for k in keys]) + 1e-30),
                     np.log(np.concatenate([F2[k] for k in keys]) + 1e-30))[0, 1]
    cE = np.corrcoef(np.log(np.concatenate([E[k][:, J(3)] for k in keys]) + 1e-30),
                     np.log(np.concatenate([E2[k][:, J(3)] for k in keys]) + 1e-30))[0, 1]
    del E2, F2; gc.collect()
    rec = {"dr": os.path.relpath(p, RES), "consistency_logcorr_F": cF, "consistency_logcorr_E3": cE}
    # ---- (1) within-matrix dispersion of F and of marginal value -------------------------------
    per = []
    for k in keys:
        li, t = key_split(k)
        f = F[k]; e = E[k]
        v23 = f * (e[:, J(2)] - e[:, J(3)]); v34 = f * (e[:, J(3)] - e[:, J(4)])
        per.append(dict(li=li, t=t, cvF=f.std() / f.mean(), giniF=gini(f), top1F=topshare(f, .01), top10F=topshare(f, .10),
                        giniV23=gini(np.clip(v23, 0, None)), top1V23=topshare(np.clip(v23, 0, None), .01),
                        giniV34=gini(np.clip(v34, 0, None)), giniE3=gini(e[:, J(3)]),
                        corr_logF_logE3=float(np.corrcoef(np.log(f + 1e-30), np.log(e[:, J(3)] + 1e-30))[0, 1]),
                        massV23=float(v23.sum()), massFE3=float((f * e[:, J(3)]).sum())))
    rec["per_type"] = {}
    for t in TYPES + ["ALL"]:
        P = [x for x in per if t == "ALL" or x["t"] == t]
        rec["per_type"][t] = {s: float(np.median([x[s] for x in P])) for s in
                              ["cvF", "giniF", "top1F", "top10F", "giniV23", "top1V23", "giniV34", "giniE3", "corr_logF_logE3"]}
        rec["per_type"][t]["share_FE3"] = float(sum(x["massFE3"] for x in P) / sum(x["massFE3"] for x in per))
    # by depth third
    rec["per_depth"] = {}
    for name, lo, hi in [("first", 0, nL // 3), ("mid", nL // 3, 2 * nL // 3), ("last", 2 * nL // 3, nL)]:
        P = [x for x in per if lo <= x["li"] < hi]
        rec["per_depth"][name] = {"giniF": float(np.median([x["giniF"] for x in P])),
                                  "giniV23": float(np.median([x["giniV23"] for x in P])),
                                  "share_FE3": float(sum(x["massFE3"] for x in P) / sum(x["massFE3"] for x in per))}
    # global heterogeneity of marginal value per bit (what the waterfilling actually exploits)
    v = np.concatenate([np.clip(F[k] * (E[k][:, J(2)] - E[k][:, J(3)]), 0, None) / shapes[k][1] for k in keys])
    w = np.concatenate([np.clip(F[k] * (E[k][:, J(3)] - E[k][:, J(4)]), 0, None) / shapes[k][1] for k in keys])
    rec["global"] = {"giniV23_perbit": gini(v), "top1V23": topshare(v, .01), "top10V23": topshare(v, .10),
                     "giniV34_perbit": gini(w), "top10V34": topshare(w, .10)}
    # top-mass matrices
    tops = sorted(per, key=lambda x: -x["massFE3"])[:8]
    rec["top_matrices_FE3"] = [(f"{x['li']}|{x['t']}", x["massFE3"] / sum(y["massFE3"] for y in per)) for y in [0] for x in tops]
    # ---- (2) proxy: predicted gain of row-tiers vs uniform-g128 at each budget ----------------------
    total_w = sum(r * c for r, c in shapes.values())
    fixed = sum(32 * c + 20 * r for (r, c) in shapes.values())
    rec["pred"] = {}
    for tiers in (TIERS, [2, 3, 4]):
        D = np.concatenate([E[k][:, [J(b) for b in tiers]] * F[k][:, None] for k in keys])
        C = np.concatenate([np.tile([row_bits_cost(b, shapes[k][1]) for b in tiers], (shapes[k][0], 1)) for k in keys])
        for b, g in CELLS:
            bud = bpw_uniform(shapes, b, g) * total_w - fixed
            try:
                ch = lagrangian_alloc(D, C, bud)
            except ValueError:
                continue
            pt = float(D[np.arange(len(ch)), ch].sum())
            pu = float(sum((F[k] * E[k][:, J(b)]).sum() for k in keys))       # uniform b, g128, act_order (E's quantizer)
            rec["pred"][f"{'full' if len(tiers) == 6 else '234'}|w{b}g{g}"] = {"pred_tier": pt, "pred_unif_g128": pu,
                                                                               "log_ratio": float(np.log(pt / pu))}
        del D, C
    out[m] = rec
    print(m, json.dumps({k: v for k, v in rec.items() if k not in ("pred",)}, indent=None)[:3000])
    print({k: round(v["log_ratio"], 3) for k, v in rec["pred"].items()})
    del E, F; gc.collect()
json.dump(out, open("smol_diag_dr.json", "w"), indent=1)
