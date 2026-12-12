# analyze_v17_e18.py — E18 Gate C (PROTOCOL_V17_W3.md): frozen A-selector and DARQ-K2 on new families
# (Mistral-7B-v0.3, Qwen2.5-7B, Llama-3.1-8B), W3g128 + W2g64, seeds 0-2. Candidates = tier + b25..b100 + mom8
# (same set as V17-A2 / darq_cpu.py). Selector = min mean NLL on A = windows [0,128); reported on B = [128,n).
# Gate: selector - tier on B <= +0.002 in every cell; mean <= 0 at W2 and at W3; DARQ-K2 (W3, needs u_s dump)
# keeps >= 80% of the selector gain with <= 50% of its NLL evaluations. Counterexample: any cell where the
# selector is significantly worse than tier after Holm (paired cluster bootstrap, clusters of 8).
import glob, json, os, sys
import numpy as np
import analyze_v17 as a

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis", "v17"))
import darq_cpu as D  # noqa: E402

RES = os.path.join(HERE, "..", "results")
names = [D.TIER] + D.CANDS
cells, pw = {}, []
for jd in sorted(glob.glob(os.path.join(RES, "v17-h-*"))):
    L = {n: a.nll(jd, n) for n in names}
    L = {k: np.asarray(v) for k, v in L.items() if v is not None}
    if D.TIER not in L or len(L) < len(names):
        print("incomplete", jd); continue
    n = min(len(v) for v in L.values()); L = {k: v[:n] for k, v in L.items()}
    cl = np.arange(n) // a.CL; B = slice(128, n)
    am = {k: float(v[:128].mean()) for k, v in L.items()}
    sel = min(am, key=am.get)
    d = L[sel][B] - L[D.TIER][B]
    m, ci, p = a.paired_cluster_boot(d, cl[B]) if sel != D.TIER else (0.0, (0.0, 0.0), 1.0)
    r = {"pick": sel, "sel_minus_tier_B": float(m), "ci95": list(ci), "p_worse": float(p),
         "oracle_B": float(min((v[B] - L[D.TIER][B]).mean() for v in L.values())),
         "gptq_minus_tier_B": float((np.asarray(a.nll(jd, "gptq")[:n])[B] - L[D.TIER][B]).mean()) if a.nll(jd, "gptq") is not None else None}
    if "w3g128" in jd:
        dc = D.cell(jd)
        if dc:
            r["darq_K2"] = dc["darq_K2"]; r["darq_K1"] = dc["darq_K1"]; r["selector_forwards"] = dc["selector_A_all"]["forwards"]
    cells[os.path.basename(jd)] = r
ks = list(cells)
for k, h in zip(ks, a.holm([cells[k]["p_worse"] for k in ks])):
    cells[k]["p_worse_holm"] = float(h)
g = {}
for w in ("w3g128", "w2g64"):
    v = [c["sel_minus_tier_B"] for k, c in cells.items() if w in k]
    g[w] = {"n": len(v), "mean": float(np.mean(v)) if v else None, "worst": float(max(v)) if v else None,
            "tier_pick_rate": float(np.mean([c["pick"] == D.TIER for k, c in cells.items() if w in k])) if v else None}
w3 = [c for k, c in cells.items() if "w3g128" in k and "darq_K2" in c]
sg = sum(-c["sel_minus_tier_B"] for c in w3); dg = sum(-c["darq_K2"]["B_minus_tier"] for c in w3)
darq = {"n": len(w3), "selector_gain_sum": sg, "darqK2_gain_sum": dg,
        "gain_retained": (dg / sg) if sg > 0 else None,
        "eval_ratio": float(np.mean([c["darq_K2"]["forwards"] / c["selector_forwards"] for c in w3])) if w3 else None}
gate = {"every_cell_le_0.002": all(c["sel_minus_tier_B"] <= 0.002 for c in cells.values()),
        "mean_le_0_W2_W3": all(g[w]["mean"] is not None and g[w]["mean"] <= 0 for w in g),
        "darq_K2_ok": bool(darq["gain_retained"] is not None and darq["gain_retained"] >= 0.8 and darq["eval_ratio"] <= 0.5),
        "counterexamples": [k for k, c in cells.items() if c.get("p_worse_holm", 1) < 0.05],
        "n_cells": len(cells)}
gate["pass_selector"] = gate["every_cell_le_0.002"] and gate["mean_le_0_W2_W3"] and len(cells) == 18
json.dump({"cells": cells, "by_width": g, "darq": darq, "gate": gate},
          open(os.path.join(HERE, "..", "results_v17_e18.json"), "w"), indent=1, default=float)
for k, c in cells.items():
    print(k, c["pick"].split("__")[-1], round(c["sel_minus_tier_B"], 4), "p_holm", round(c["p_worse_holm"], 3),
          "darqK2", (c["darq_K2"]["pick"].split("__")[-1], round(c["darq_K2"]["B_minus_tier"], 4)) if "darq_K2" in c else "")
print(json.dumps({"by_width": g, "darq": darq, "gate": gate}, indent=1, default=float))
