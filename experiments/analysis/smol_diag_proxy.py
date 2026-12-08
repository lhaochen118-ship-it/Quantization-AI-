"""Item 2: proxy validity. kappa = realised dNLL(vs bf16) / proxy prediction sum F*E.
Proxy is defined for the quantizer E was measured with: GPTQ act_order, g128, FP inputs."""
import json, math
from smol_diag_common import *

dr = json.load(open("smol_diag_dr.json"))
pp = json.load(open("smol_diag_ppl.json"))["cells"]
out = {}
for m in MODELS:
    bf = None
    for b, g in CELLS:
        R = rows(m, b, g)
        if not R:
            continue
        bf = math.log(R["bf16"][0]["ppl_wikitext2"])
        c = pp[f"{m}|w{b}g{g}"]
        pu = dr[m]["pred"][f"full|w{b}g128"]["pred_unif_g128"]
        line = {}
        if g == 128:
            line["kappa_gptq_act"] = (c["gptq_act"] - bf) / pu
            line["kappa_gptq_noact"] = (c["gptq_noact"] - bf) / pu
        for v, key in (("tier_row_fisher", "tier_fisher"), ("tier_row_fisher_234", "tier_234")):
            t = R.get(f"{v}_at_w{b}g{g}")
            if t and not math.isnan(c[key]):
                pr = t[0]["pred_distortion"]
                line[f"kappa_{v}"] = (c[key] - bf) / pr
                line[f"pred_logratio_{v}_vs_unifg128"] = math.log(pr / pu)
        # realised: selected tier vs GPTQ-act g128 at same b (exactly the comparison the proxy is built for)
        g128 = pp[f"{m}|w{b}g128"]
        T = c["gptq_act"] + c["d_sel_vs_act"]
        line["realised_dNLL_tier_vs_gptqact_g128"] = T - g128["gptq_act"]
        line["realised_logratio_excess_tier_vs_gptqact_g128"] = math.log((T - bf) / (g128["gptq_act"] - bf))
        out[f"{m}|w{b}g{g}"] = line
        print(f"{MODELS[m]:13s} W{b}g{g:<3d} " + " ".join(f"{k.replace('tier_row_fisher', 'tF')}={v:+.3f}" for k, v in line.items()))
json.dump(out, open("smol_diag_proxy.json", "w"), indent=1)
