# analyze_v17_e12.py — E12 FAR gate (PROTOCOL_V17_W3.md). Gains are tier(a0) - candidate on B (positive = better).
# Gate: mean gain(far) >= 1.15 * max(mean gain dswap_prox, dswap_rand) over 6 cells AND far significantly better
# than a0 (Holm within job, p < 0.05) in >= 3/6 cells. A-selector (min A-NLL over tier, b25..b100, mom8) informational.
import json, os, glob
import numpy as np
import analyze_v17_w2 as w

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
for jd in sorted(glob.glob(os.path.join(w.RES, "v17-far-*"))):
    t = w.job_table(jd)
    if t is None or "far" not in t["rows"]:
        continue
    r = t["rows"]
    g = {k: -r[k]["B_minus_tier"] for k in ("far", "dswap_prox", "dswap_rand")}
    pool = {"tier": 0.0, **{k: r[k]["A_minus_tier"] for k in r if k.startswith("tierF__")}}
    sel = min(pool, key=pool.get)
    fj = json.load(open(os.path.join(jd, "far.json")))
    OUT[os.path.basename(jd)] = {"gain_B": g, "far_p_better_holm": r["far"]["p_better_holm"],
        "far_ci95_B_minus_tier": r["far"]["ci95"], "A_selector": sel,
        "A_selector_gain_B": 0.0 if sel == "tier" else -r[sel]["B_minus_tier"],
        "queries": {k: fj[k].get("queries") for k in ("far", "dswap_prox", "dswap_rand") if k in fj}}
M = {k: float(np.mean([v["gain_B"][k] for v in OUT.values()])) for k in ("far", "dswap_prox", "dswap_rand")}
M["A_selector"] = float(np.mean([v["A_selector_gain_B"] for v in OUT.values()]))
nsig = sum(v["far_p_better_holm"] < 0.05 for v in OUT.values())
thr = 1.15 * max(M["dswap_prox"], M["dswap_rand"])
gate = bool(len(OUT) == 6 and M["far"] >= thr and M["far"] > 0 and nsig >= 3)
res = {"cells": OUT, "mean_gain_B": M, "threshold": thr, "n_sig_better": nsig, "gate_pass": gate}
json.dump(res, open(os.path.join(HERE, "..", "results_v17_e12.json"), "w"), indent=1, default=float)
print(json.dumps({"mean_gain_B": M, "thr": thr, "nsig": nsig, "gate": gate}, indent=1))
for k, v in OUT.items():
    print(k, {a: round(b, 4) for a, b in v["gain_B"].items()}, "p", round(v["far_p_better_holm"], 3),
          "Asel", v["A_selector"], round(v["A_selector_gain_B"], 4), v["queries"])
