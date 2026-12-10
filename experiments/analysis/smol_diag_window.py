"""Item 5: per-window structure of dNLL (selected tier - best GPTQ) on WikiText-2 and C4."""
import json, math
import numpy as np
from smol_diag_common import *

pp = json.load(open("smol_diag_ppl.json"))["cells"]
out = {}
for m in MODELS:
    for b, g in CELLS:
        c = pp[f"{m}|w{b}g{g}"]
        R = rows(m, b, g)
        tw = nll(R[c["tier_sel"]][1], c["tier_sel"])
        gw = nll(R[c["gptq_best"]][1], c["gptq_best"])
        ga = nll(R[f"gptq_w{b}g{g}"][1], f"gptq_w{b}g{g}")
        rec = {}
        for i, ds in enumerate(("wt2", "c4")):
            d = tw[i] - gw[i]
            s = np.sort(d)[::-1]
            pos = np.clip(d, 0, None)
            rec[ds] = dict(n=len(d), mean=float(d.mean()), median=float(np.median(d)), frac_pos=float((d > 0).mean()),
                           top5_share_of_sum=float(s[:5].sum() / d.sum()) if d.sum() != 0 else None,
                           mean_wo_top5pct=float(np.sort(d)[: int(len(d) * .95)].mean()),
                           p10=float(np.quantile(d, .1)), p90=float(np.quantile(d, .9)),
                           corr_with_gptq_nll=float(np.corrcoef(d, gw[i])[0, 1]),
                           spearman_tier_vs_act=float(np.corrcoef(np.argsort(np.argsort(tw[i])), np.argsort(np.argsort(ga[i])))[0, 1]))
        out[f"{m}|w{b}g{g}"] = rec
        w = rec["wt2"]
        print(f"{MODELS[m]:13s} W{b}g{g:<3d} n={w['n']} mean={w['mean']:+.3f} median={w['median']:+.3f} frac>0={w['frac_pos']:.2f} "
              f"p10={w['p10']:+.3f} p90={w['p90']:+.3f} top5share={w['top5_share_of_sum'] if w['top5_share_of_sum'] is None else round(w['top5_share_of_sum'], 3)} "
              f"mean_wo_top5%={w['mean_wo_top5pct']:+.3f} corr(d,NLLgptq)={w['corr_with_gptq_nll']:+.2f} | c4 mean={rec['c4']['mean']:+.3f} frac>0={rec['c4']['frac_pos']:.2f}")
json.dump(out, open("smol_diag_window.json", "w"), indent=1)
