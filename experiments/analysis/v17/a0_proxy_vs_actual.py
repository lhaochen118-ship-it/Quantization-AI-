"""V17 A0 (CPU, 0 GPU-h): does the pooled-Fisher proxy J_f0(a) (= `pred_fisher_E` logged by job_wq for every plan,
always evaluated with the MAIN pooled C4 Fisher) rank plans of the same cell like the actual NLL does?
Prop. 2 of the V17 plan: estimator error only matters through plan contrasts. If J_f0 mis-ranks plans whose actual
NLL is better, the pooled estimand itself (not the solver) is the failure. Input: experiments/results/v16*/results.jsonl."""
import re, json, glob, os, math, collections, sys
import numpy as np
from scipy.stats import spearmanr, kendalltau

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
cells = collections.defaultdict(dict)
for f in sorted(glob.glob(os.path.join(R, "v16*", "results.jsonl"))):
    d = os.path.basename(os.path.dirname(f))
    if not re.match(r"v16(-fe|-bs|-zs|-slim|w3-agg|w4-conf|w4-zs|w3-zs)-", d):
        continue                               # only base GPTQ + C4-calibration runs (same main Fisher, bit-exact)
    key = "-".join(d.split("-")[-3:])          # model-cell-seed
    for line in open(f):
        r = json.loads(line)
        if r.get("pred_fisher_E") is None or "ppl_wikitext2" not in r:
            continue
        bpw, bud = r.get("bpw"), r.get("budget_bpw")
        tag = r["tag"].split("_at_")[0]
        prev = cells[key].get(tag)
        rec = dict(tag=tag, J0=r["pred_fisher_E"], wt=math.log(r["ppl_wikitext2"]), c4=math.log(r["ppl_c4"]),
                   bpw=bpw, budget=bud, src=d)
        if prev and abs(prev["wt"] - rec["wt"]) > 1e-9:
            rec["dup_mismatch"] = (prev["wt"], rec["wt"], prev["src"])  # must stay empty (bit-exact reruns)
        cells[key][tag] = rec
out = {}
for key, plans in sorted(cells.items()):
    P = [p for p in plans.values() if p["budget"] and abs(p["bpw"] - p["budget"]) / p["budget"] < 0.002]
    if len(P) < 4:
        continue
    J = np.array([p["J0"] for p in P]); wt = np.array([p["wt"] for p in P]); c4 = np.array([p["c4"] for p in P])
    best_J = P[int(J.argmin())]; best_wt = P[int(wt.argmin())]
    o = dict(n_plans=len(P), spearman_J_wt=float(spearmanr(J, wt)[0]), spearman_J_c4=float(spearmanr(J, c4)[0]),
             kendall_J_c4=float(kendalltau(J, c4)[0]),
             argminJ=best_J["tag"], argminJ_regret_c4_nats=float(best_J["c4"] - c4.min()),
             argminJ_regret_wt_nats=float(best_J["wt"] - wt.min()), best_wt=best_wt["tag"],
             best_c4=P[int(c4.argmin())]["tag"],
             tier_J=plans.get("tier_row_fisher_234", {}).get("J0"),
             seqnorm_J=plans.get("tierF__c4_seqnorm", {}).get("J0"),
             dup_mismatch=[(p["tag"], p["dup_mismatch"]) for p in plans.values() if "dup_mismatch" in p])
    out[key] = o
json.dump(out, open(os.path.join(os.path.dirname(__file__), "a0_proxy_vs_actual.json"), "w"), indent=1)
for k, o in out.items():
    print(f"{k:20s} n={o['n_plans']:2d} rhoJ,c4={o['spearman_J_c4']:+.2f} rhoJ,wt={o['spearman_J_wt']:+.2f} "
          f"argminJ={o['argminJ'][:22]:22s} regret_c4={o['argminJ_regret_c4_nats']:.4f} best_c4={o['best_c4'][:24]} "
          f"J tier/seqn={o['tier_J'] and round(o['tier_J'],3)}/{o['seqnorm_J'] and round(o['seqnorm_J'],3)} dup={len(o['dup_mismatch'])}")
