"""Exact decomposition of dNLL(tier_sel - best GPTQ at b,g) on wt2 (nats):
   = [T - A128]            allocation gain on the tier's own quantizer family (act_order, g128)
   + [A128 - best128]      act_order handicap of that family at g128 (0 if act_order is the best GPTQ at g128)
   + [best128 - best_g]    granularity gain of the competitor (0 at g=128)
 plus efficiency per extra bpw of the granularity step vs the tier."""
import json
from smol_diag_common import *
P = json.load(open("smol_diag_ppl.json"))["cells"]
rows_out = {}
for m in MODELS:
    for b, g in CELLS:
        c = P[f"{m}|w{b}g{g}"]; c128 = P[f"{m}|w{b}g128"]
        T = c["gptq_act"] + c["d_sel_vs_act"]
        A128 = c128["gptq_act"]; best128 = min(c128["gptq_act"], c128["gptq_noact"]); bestg = min(c["gptq_act"], c["gptq_noact"])
        dbpw = c["bpw_budget"] - c128["bpw_budget"]
        r = dict(alloc=T - A128, act_handicap=A128 - best128, gran=best128 - bestg, total=T - bestg,
                 vs_same_family_g=T - c["gptq_act"], extra_bpw=dbpw,
                 eff_gran=(best128 - bestg) / dbpw if dbpw else None, eff_tier=(best128 - T) / dbpw if dbpw else None)
        rows_out[f"{m}|w{b}g{g}"] = r
        print(f"{MODELS[m]:13s} W{b}g{g:<3d} alloc={r['alloc']:+.3f} act_handicap={r['act_handicap']:+.3f} gran={r['gran']:+.3f} "
              f"=> total={r['total']:+.3f} | tier vs GPTQ-act@g{g}={r['vs_same_family_g']:+.3f} | extra_bpw={dbpw:.3f} "
              + (f"eff_gran={r['eff_gran']:.2f} eff_tier={r['eff_tier']:.2f} nats/bpw" if dbpw else ""))
json.dump(rows_out, open("smol_diag_decomp.json", "w"), indent=1)
