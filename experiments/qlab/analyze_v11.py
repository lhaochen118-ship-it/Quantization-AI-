# analyze_v11.py — implements the decision rule of experiments/qlab_docs/PROTOCOL_V11.md exactly (locked in 7aef825):
#   per cell x seed: dNLL = NLL(tier primary) - NLL(best-GPTQ of {act_order on, off}, chosen on wt2), paired
#   bootstrap over eval windows (10k) -> mean, SE; per cell: DerSimonian-Laird random-effects pooling over seeds,
#   two-sided z p; Holm over the 18 confirmation cells; C1 (>=4/6 sig. wins and no sig. loss per new model),
#   C2 (sign test on the 18 pooled dNLL). Seed arm (V10 models) and tier_group arm are reported, not tested.
# Output: experiments/qlab_docs/RESULTS_V11.md + experiments/results_v11.json. Pure CPU post-processing.
import json, math, os, re, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import RES, jl, job_files, jobs, pt, md_table  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTMD = os.environ.get("QLAB_REPORT_V11", os.path.join(HERE, "..", "qlab_docs", "RESULTS_V11.md"))
OUTJS = os.path.join(HERE, "..", "results_v11.json")
PRIMARY, FALLBACK = "tier_row_fisher_234", "tier_row_fisher"
NEW = {"l32": "Llama-3.2-3B", "q25": "Qwen2.5-3B", "phi35": "Phi-3.5-mini-instruct"}
OLD = {"q17b": "Qwen3-1.7B-Base", "smol17": "SmolLM2-1.7B", "q4b": "Qwen3-4B-Base"}
CONF_CELLS = ["w2g32", "w2g64", "w3g128", "w3g64", "w3g32", "w4g128"]
SEED_CELLS = ["w2g32", "w2g64", "w3g128", "w3g64"]
B = 10000


def boot(a, b, seed=0):
    d = np.asarray(b, np.float64) - np.asarray(a, np.float64)
    bs = d[np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(d.mean()), float(bs.std(ddof=1)), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def rows_of(jids):
    """tag -> row over the given job dirs (first job wins for a duplicated tag)."""
    out = {}
    for jid in jids:
        for f in job_files(jid, "results.jsonl"):
            for r in jl(f):
                r["_dir"] = os.path.dirname(f)
                out.setdefault(r["tag"], r)
    return out


def seed_jobs(short, cell, seed):
    """job dirs that make up (model, cell, seed). V10 seed 0 of the old models = main (or -rtx) + -gptqnoact jobs."""
    base = f"wq-{short}-{cell}"
    if seed == 0 and short in OLD:
        main = [base + "-rtx"] if short == "q4b" else [base]
        return [j for j in main + [base + "-gptqnoact"] if os.path.isdir(os.path.join(RES, j))]
    j = f"{base}-s{seed}"
    return [j] if os.path.isdir(os.path.join(RES, j)) else []


def cell_seed(short, cell, seed, metric="wikitext2"):
    rows = rows_of(seed_jobs(short, cell, seed))
    b, g = re.match(r"w(\d)g(\d+)", cell).groups()
    gq = [rows[t] for t in (f"gptq_w{b}g{g}", f"gptq_w{b}g{g}_noact") if t in rows]
    tier = rows.get(f"{PRIMARY}_at_w{b}g{g}") or rows.get(f"{FALLBACK}_at_w{b}g{g}")
    if not gq or tier is None:
        return None
    ref = min(gq, key=lambda r: r["ppl_wikitext2"])          # best-GPTQ chosen on wt2 (conservative, as locked)
    A = pt(os.path.join(ref["_dir"], f"nll_{ref['tag']}.pt"))[metric]
    T = pt(os.path.join(tier["_dir"], f"nll_{tier['tag']}.pt"))[metric]
    m, se, lo, hi = boot(A, T)
    return {"seed": seed, "dnll": m, "se": se, "ci": [lo, hi], "ref": ref["tag"], "tier": tier["tag"],
            "ppl_ref": ref["ppl_wikitext2"], "ppl_tier": tier["ppl_wikitext2"], "bpw_tier": tier.get("bpw"),
            "bpw_ref": ref.get("bpw")}


def dl_pool(ests):
    """DerSimonian-Laird random-effects pooling of (mean, se) pairs -> (mu, se, tau2, z, p)."""
    y = np.array([e["dnll"] for e in ests]); v = np.array([max(e["se"], 1e-12) ** 2 for e in ests])
    w = 1 / v; mu_f = (w * y).sum() / w.sum()
    Q = (w * (y - mu_f) ** 2).sum(); k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
    ws = 1 / (v + tau2); mu = (ws * y).sum() / ws.sum(); se = math.sqrt(1 / ws.sum())
    z = mu / se; p = math.erfc(abs(z) / math.sqrt(2))
    return {"mu": float(mu), "se": float(se), "tau2": float(tau2), "z": float(z), "p": float(p), "k": int(k),
            "ci": [float(mu - 1.96 * se), float(mu + 1.96 * se)]}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def sign_test(xs):
    n_neg = sum(x < 0 for x in xs); n = sum(x != 0 for x in xs); k = min(n_neg, n - n_neg)
    return n_neg, n, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def arm(models, cells, seeds, metric="wikitext2"):
    out = []
    for short in models:
        for cell in cells:
            ests = [e for s in seeds if (e := cell_seed(short, cell, s, metric)) is not None]
            pooled = dl_pool(ests) if len(ests) >= 2 else None        # < 2 seeds: excluded from pooling (locked)
            out.append({"model": short, "cell": cell, "seeds": ests, "pooled": pooled,
                        "sign_agree": len(ests) >= 2 and len({e["dnll"] < 0 for e in ests}) == 1})
    return out


def fmt_e(x):
    return "—" if x is None else f"{x:+.4f}"


def main():
    res = {"protocol": "experiments/qlab_docs/PROTOCOL_V11.md", "primary": PRIMARY}
    conf = arm(NEW, CONF_CELLS, (0, 1, 2))
    tested = [c for c in conf if c["pooled"]]
    for c, a in zip(tested, holm([c["pooled"]["p"] for c in tested])):
        c["p_holm"] = a
    res["confirmation"] = conf
    md = ["# RESULTS V11 — calibration seeds + confirmation on unseen models\n",
          "_Generated by `qlab/analyze_v11.py` following `PROTOCOL_V11.md` (locked before running). "
          "ΔNLL = tier (`tier_row_fisher_234`, fallback `tier_row_fisher`) − best GPTQ {act, noact} chosen on wt2; "
          "negative = tier wins. Per seed: paired bootstrap over wt2 windows. Pooled: DerSimonian–Laird over seeds; "
          "Holm over the confirmation cells._\n",
          f"\n## Confirmation ({len(tested)}/{len(conf)} cells with ≥2 seeds)\n"]
    trows = []
    for c in conf:
        p = c["pooled"]
        trows.append([NEW[c["model"]], c["cell"], " ".join(fmt_e(e["dnll"]) for e in c["seeds"]) or "—",
                      fmt_e(p["mu"]) if p else "—", f"[{p['ci'][0]:+.4f},{p['ci'][1]:+.4f}]" if p else "—",
                      f"{p['tau2']:.2e}" if p else "—", f"{c['p_holm']:.2g}" if "p_holm" in c else "—",
                      ("WIN" if p["mu"] < 0 else "LOSS") if p and c.get("p_holm", 1) < 0.05 else ("tie" if p else "n/a")])
    md.append(md_table(["model", "cell", "ΔNLL per seed", "pooled", "95% CI", "τ²", "p (Holm)", "verdict"], trows))
    verdict = {}
    for short in NEW:
        cs = [c for c in conf if c["model"] == short and c["pooled"]]
        wins = sum(c["pooled"]["mu"] < 0 and c["p_holm"] < .05 for c in cs)
        losses = sum(c["pooled"]["mu"] > 0 and c["p_holm"] < .05 for c in cs)
        verdict[short] = {"cells": len(cs), "sig_wins": wins, "sig_losses": losses,
                          "C1": len(cs) == len(CONF_CELLS) and wins >= 4 and losses == 0}
    n_neg, n, p_sign = sign_test([c["pooled"]["mu"] for c in tested])
    med = float(np.median([c["pooled"]["mu"] for c in tested])) if tested else None
    res["C1"] = verdict
    res["C2"] = {"median_pooled": med, "n_neg": n_neg, "n": n, "p_sign": p_sign,
                 "holds": med is not None and med < 0 and p_sign < .05}
    md.append("\n**C1** (per new model: ≥4/6 significant wins after Holm, no significant loss):\n")
    md.append(md_table(["model", "cells pooled", "sig. wins", "sig. losses", "C1"],
                       [[NEW[k], v["cells"], v["sig_wins"], v["sig_losses"], "HOLDS" if v["C1"] else "not met"]
                        for k, v in verdict.items()]))
    md.append(f"\n**C2** (median pooled ΔNLL < 0 over the confirmation cells, sign test): median = {fmt_e(med)}, "
              f"{n_neg}/{n} negative, p = {p_sign:.3g} → {'HOLDS' if res['C2']['holds'] else 'not met'}\n")
    # ---- seed arm (robustness report, no confirmatory test)
    seeds = arm(OLD, SEED_CELLS, (0, 1, 2)); res["seed_arm"] = seeds
    md.append("\n## Seed robustness on the V10 models (report only)\n")
    md.append(md_table(["model", "cell", "ΔNLL per seed (0,1,2)", "pooled", "95% CI", "sign agrees"],
                       [[OLD[c["model"]], c["cell"], " ".join(fmt_e(e["dnll"]) for e in c["seeds"]) or "—",
                         fmt_e(c["pooled"]["mu"]) if c["pooled"] else "—",
                         f"[{c['pooled']['ci'][0]:+.4f},{c['pooled']['ci'][1]:+.4f}]" if c["pooled"] else "—",
                         "yes" if c["sign_agree"] else "no"] for c in seeds]))
    # ---- secondary: C4 val with the same machinery (no claims)
    c4 = arm(NEW, CONF_CELLS, (0, 1, 2), metric="c4"); res["confirmation_c4"] = c4
    md.append("\n## Secondary metric: C4 validation (same machinery, no claims)\n")
    md.append(md_table(["model", "cell", "pooled ΔNLL c4", "95% CI"],
                       [[NEW[c["model"]], c["cell"], fmt_e(c["pooled"]["mu"]) if c["pooled"] else "—",
                         f"[{c['pooled']['ci'][0]:+.4f},{c['pooled']['ci'][1]:+.4f}]" if c["pooled"] else "—"]
                        for c in c4]))
    # ---- exploratory tier_group = g arm vs primary (seed 0)
    tg = []
    for short in NEW:
        for cell in ["w2g32", "w2g64", "w3g64", "w3g32"]:
            b, g = re.match(r"w(\d)g(\d+)", cell).groups()
            p0, rows = cell_seed(short, cell, 0), rows_of([f"wq-{short}-{cell}-tg{g}"])
            alt = rows.get(f"{PRIMARY}_at_w{b}g{g}_tg{g}") or rows.get(f"{FALLBACK}_at_w{b}g{g}_tg{g}")
            if p0 is None or alt is None:
                continue
            ref = rows_of(seed_jobs(short, cell, 0))[p0["ref"]]
            A = pt(os.path.join(ref["_dir"], f"nll_{ref['tag']}.pt"))["wikitext2"]
            T = pt(os.path.join(alt["_dir"], f"nll_{alt['tag']}.pt"))["wikitext2"]
            m, se, lo, hi = boot(A, T)
            tg.append([NEW[short], cell, fmt_e(p0["dnll"]), fmt_e(m), f"[{lo:+.4f},{hi:+.4f}]"])
    res["tier_group_arm"] = tg
    md.append("\n## Exploratory: tier variants at the target group size (tier_group = g), seed 0\n")
    md.append(md_table(["model", "cell", "ΔNLL (tier_group 128)", "ΔNLL (tier_group = g)", "95% CI"], tg)
              if tg else "_no results yet_\n")
    # ---- exploratory (deviation 1): tier path with GPTQ act_order off; matched-quantizer comparisons, seed 0
    ex = []
    for short, cells in [("smol17", ["w2g32", "w2g64", "w2g128", "w3g32", "w3g64", "w3g128", "w4g128"]),
                         *[(k, CONF_CELLS) for k in NEW]]:
        for cell in cells:
            b, g = re.match(r"w(\d)g(\d+)", cell).groups()
            rows = rows_of(seed_jobs(short, cell, 0)); alt = rows_of([f"wq-{short}-{cell}-tnoact"])
            tna = alt.get(f"{PRIMARY}_at_w{b}g{g}_tnoact"); ta = rows.get(f"{PRIMARY}_at_w{b}g{g}")
            ga, gn = rows.get(f"gptq_w{b}g{g}"), rows.get(f"gptq_w{b}g{g}_noact")
            if tna is None or not (ga or gn):
                continue
            nll = lambda r: pt(os.path.join(r["_dir"], f"nll_{r['tag']}.pt"))["wikitext2"]
            best = min([x for x in (ga, gn) if x], key=lambda r: r["ppl_wikitext2"])
            d = lambda x, y: (lambda m: f"{m[0]:+.4f} [{m[2]:+.4f},{m[3]:+.4f}]")(boot(nll(y), nll(x))) if x and y else "—"
            name = NEW.get(short) or OLD.get(short)
            ex.append([name, cell, d(tna, best), d(ta, ga), d(tna, gn),
                       "act" if best is ga else "noact"])
    res["tier_noact_arm"] = ex
    md.append("\n## Exploratory (deviation 1): tier with GPTQ act_order off, seed 0\n")
    md.append("Columns: tier(act off) − best GPTQ; matched comparisons tier(act on) − GPTQ(act on) and "
              "tier(act off) − GPTQ(act off).\n")
    md.append(md_table(["model", "cell", "tier_noact − best GPTQ", "tier_act − GPTQ_act", "tier_noact − GPTQ_noact",
                        "best GPTQ"], ex) if ex else "_no results yet_\n")
    open(OUTMD, "w").write("\n".join(md) + "\n")
    json.dump(res, open(OUTJS, "w"), indent=1, default=float)
    print(f"wrote {OUTMD}: {len(tested)} pooled confirmation cells; C1={ {k: v['C1'] for k, v in verdict.items()} } "
          f"C2={res['C2']['holds']}")


if __name__ == "__main__":
    main()
