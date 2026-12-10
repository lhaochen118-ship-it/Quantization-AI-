"""Item 4 + coordinator hypothesis: byte-equality check, act_order effect, granularity gain vs tier gain.
All numbers in nats of mean per-window NLL (= ln PPL) on WikiText-2 (and C4)."""
import math, json, sys
import numpy as np
from smol_diag_common import *

out = {}
print("## byte accounting + raw ln-PPL table (wt2)")
for m in MODELS:
    for b, g in CELLS:
        R = rows(m, b, g)
        if not R:
            continue
        def get(tag):
            return R[tag][0] if tag in R else None
        ga, gn = get(f"gptq_w{b}g{g}"), get(f"gptq_w{b}g{g}_noact")
        tf, t2 = get(f"tier_row_fisher_at_w{b}g{g}"), get(f"tier_row_fisher_234_at_w{b}g{g}")
        cand = [t for t in (tf, t2) if t]
        sel = min(cand, key=lambda r: r["ppl_c4"]) if cand else None
        gbest = min([x for x in (ga, gn) if x], key=lambda r: r["ppl_c4"])
        L = lambda r, k="ppl_wikitext2": math.log(r[k]) if r else float("nan")
        bp = {t: R[t][0]["bpw"] for t in R if "bpw" in R[t][0] and R[t][0]["bpw"] < 16}
        rec = dict(gptq_act=L(ga), gptq_noact=L(gn), tier_fisher=L(tf), tier_234=L(t2),
                   tier_sel=sel["tag"] if sel else None, gptq_best=gbest["tag"],
                   d_sel_vs_best=L(sel) - L(gbest) if sel else None,
                   d_sel_vs_act=L(sel) - L(ga) if sel and ga else None,
                   bpw_max_minus_min=max(bp.values()) - min(bp.values()),
                   bpw_budget=gbest["bpw"], bpw_tier=sel["bpw"] if sel else None)
        out[f"{m}|w{b}g{g}"] = rec
        print(f"{MODELS[m]:13s} W{b}g{g:<3d} bpw={gbest['bpw']:.4f} tier_bpw={rec['bpw_tier']:.4f} "
              f"act={rec['gptq_act']:.3f} noact={rec['gptq_noact']:.3f} tF={rec['tier_fisher']:.3f} "
              f"t234={rec['tier_234']:.3f} sel={rec['tier_sel']} best={rec['gptq_best']} "
              f"dSel-best={rec['d_sel_vs_best']:+.3f} dSel-act={rec['d_sel_vs_act']:+.3f}")

print("\n## granularity gain vs tier gain (nats, wt2). Gbest(g)=min over act/noact of GPTQ at (b,g)")
dec = {}
for m in MODELS:
    for b in (2, 3):
        base = out.get(f"{m}|w{b}g128")
        if not base:
            continue
        G128 = min(base["gptq_act"], base["gptq_noact"])
        for g in (64, 32):
            c = out.get(f"{m}|w{b}g{g}")
            if not c:
                continue
            Gg = min(c["gptq_act"], c["gptq_noact"])
            T = c["gptq_act"] + c["d_sel_vs_act"]           # ln ppl of selected tier
            gain_gran = G128 - Gg                            # value of finer groups for uniform GPTQ
            gain_tier = G128 - T                             # value of spending the same extra bytes on g128 row tiers
            dec[f"{m}|w{b}g{g}"] = dict(gain_gran=gain_gran, gain_tier=gain_tier, delta=T - Gg)
            print(f"{MODELS[m]:13s} W{b}g{g:<3d} gain_gran(g128->g{g})={gain_gran:+.3f}  "
                  f"gain_tier(g128->tier@g{g} budget)={gain_tier:+.3f}  delta=tier-GPTQg{g}={T - Gg:+.3f}  "
                  f"ratio tier/gran={gain_tier / gain_gran:.2f}")
    # act_order penalty for GPTQ per cell
print("\n## act_order penalty (ln PPL act - noact, wt2); tier quantizer is always act_order=True")
for m in MODELS:
    s = []
    for b, g in CELLS:
        c = out.get(f"{m}|w{b}g{g}")
        if c:
            s.append(f"W{b}g{g}:{c['gptq_act'] - c['gptq_noact']:+.3f}")
    print(f"{MODELS[m]:13s} " + "  ".join(s))
json.dump({"cells": out, "decomp": dec}, open("smol_diag_ppl.json", "w"), indent=1)
