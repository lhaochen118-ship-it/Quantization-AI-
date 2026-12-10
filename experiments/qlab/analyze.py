# analyze.py — turns experiments/results/<job-id>/... into experiments/qlab_docs/RESULTS_V10.md (+ results_tables.json).
# Pure post-processing: reads results.jsonl / audit.jsonl / *.pt saved by jobs.py. No GPU needed.
import glob, json, math, os, sys, itertools
from collections import defaultdict
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("QLAB_RESULTS", os.path.join(HERE, "..", "results"))
OUTMD = os.environ.get("QLAB_REPORT", os.path.join(HERE, "..", "qlab_docs", "RESULTS_V10.md"))


def jl(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def job_files(jid, name):
    return sorted(glob.glob(os.path.join(RES, jid, "**", name), recursive=True))


def jobs(prefix):
    return sorted(d for d in os.listdir(RES) if d.startswith(prefix) and os.path.isdir(os.path.join(RES, d))) \
        if os.path.isdir(RES) else []


def boot(a, b, B=10000, seed=0):
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def mcnemar(a, b):
    """exact two-sided McNemar on paired booleans; returns (b_only, a_only, p)."""
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum()); n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return n01, n10, min(1.0, p)


def fmt(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def md_table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows:
        s += "| " + " | ".join(fmt(x) for x in r) + " |\n"
    return s


def pt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------- WQ
def best_gptq(rows):
    """Strongest GPTQ baseline of a cell (act_order on/off, fp16/fp32, damping): lowest WikiText-2 PPL.
    Comparing against the best of several GPTQ settings is the conservative choice for the tier methods."""
    g = [r for t, r in rows.items() if t.startswith("gptq_")]
    return min(g, key=lambda r: r["ppl_wikitext2"]) if g else None


def analyze_wq(out):
    md = ["## A. Weight quantization: SA-01 tiered waterfilling × M04-02 PGRE\n",
          "PPL on WikiText-2 test / C4 val (2048-token windows). Δ = method − best GPTQ setting of the cell (same bpw budget) "
          "with a paired bootstrap 95% CI over windows on mean NLL (negative = tier better).\n"]
    table = defaultdict(dict)
    # "-rtx" re-runs come FIRST so that, for a tag present in both, the complete RTX run wins over rows salvaged
    # from a killed T4 job (different Fisher ctx 2048 vs 512): one cell = one consistent run per method.
    for jid0 in sorted(jobs("wq-") + jobs("diag-gptq-"), key=lambda x: (not x.endswith("-rtx"), x)):
        # supplement jobs merge into their base cell: wq-X-kcal, wq-X-gptqnoact, diag-gptq-X-<suffix> -> wq-X
        jid = jid0
        for suf in ("-kcal", "-gptqnoact", "-rtx"):
            if jid.endswith(suf):
                jid = jid[: -len(suf)]
        if jid.startswith("diag-gptq-"):
            jid = "wq-" + "-".join(jid.split("-")[2:4])
        for f in job_files(jid0, "results.jsonl"):
            d = os.path.dirname(f)
            for r in jl(f):
                r["_dir"] = d
                if r["tag"] not in table[jid]:
                    table[jid][r["tag"]] = r
    if not table:
        md.append("_no WQ results yet_\n"); return "\n".join(md)
    by_model = defaultdict(list)
    for jid, rows in table.items():
        model = next(iter(rows.values()))["model"]
        by_model[model].append((jid, rows))
    for model, lst in sorted(by_model.items()):
        md.append(f"\n### {model}\n")
        trows = []
        for jid, rows in sorted(lst, key=lambda x: x[0]):
            gptq = best_gptq(rows)
            for tag, r in sorted(rows.items(), key=lambda kv: (kv[1].get("bpw", 99), kv[0])):
                if tag == "bf16" and jid != sorted(lst)[0][0]:
                    continue
                dwt = dc4 = None
                if gptq is not None and r is not gptq and tag != "bf16" and not tag.startswith("rtn_"):
                    try:
                        A = pt(os.path.join(gptq["_dir"], f"nll_{gptq['tag']}.pt"))
                        Bn = pt(os.path.join(r["_dir"], f"nll_{tag}.pt"))
                        dwt = boot(A["wikitext2"], Bn["wikitext2"]); dc4 = boot(A["c4"], Bn["c4"])
                    except Exception as e:  # missing per-window file
                        dwt = dc4 = None
                cell = lambda d: "—" if d is None else f"{d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]"
                trows.append([jid.split("-")[-1], tag, r.get("bpw"), r["ppl_wikitext2"], r["ppl_c4"], cell(dwt), cell(dc4)])
                out["wq"].append({"job": jid, "model": model, "tag": tag, "bpw": r.get("bpw"),
                                  "ppl_wt2": r["ppl_wikitext2"], "ppl_c4": r["ppl_c4"],
                                  "dnll_vs_gptq_wt2": dwt, "dnll_vs_gptq_c4": dc4})
        md.append(md_table(["target", "method", "bpw", "PPL wt2", "PPL c4", "ΔNLL wt2 vs best GPTQ [95% CI]", "ΔNLL c4 vs best GPTQ"], trows))
        # phase-transition view: gain of the best tier variant over GPTQ as a function of bpw
        pts = []
        for jid, rows in lst:
            g = best_gptq(rows)
            tiers = [r for t, r in rows.items() if t.startswith("tier_")]
            if g and tiers:
                # variant SELECTED ON C4 and REPORTED ON WikiText-2 (no test-set selection); GPTQ stays selected
                # on wt2 itself, which favours the baseline (conservative)
                best = min(tiers, key=lambda r: r["ppl_c4"])
                pts.append((g["bpw"], g["ppl_wikitext2"], best["ppl_wikitext2"], best["tag"]))
        if pts:
            md.append("\nGain of the tier variant selected on C4 over the best (wt2-selected) GPTQ, reported on wt2 "
                      "(ratio < 1 = tier wins):\n")
            md.append(md_table(["bpw", "GPTQ wt2", "best tier wt2", "ratio", "variant"],
                               [[a, b, c, c / b, t] for a, b, c, t in sorted(pts)]))
        # proxy validity: predicted (theory grid) vs realised
        for jid, rows in lst:
            for f in job_files(jid, "summary.json"):
                s = json.load(open(f))
                if "uniform_pred_points" in s:
                    out.setdefault("wq_pred", []).append({"job": jid, "points": s["uniform_pred_points"]})
    return "\n".join(md)


# ---------------------------------------------------------------- FORQ
def analyze_forq(out):
    md = ["## B. X-FORQ / SEA-lite / X-B on GSM8K (Qwen3 non-thinking, greedy)\n",
          "acc = exact-match on GSM8K test subset; flips vs the bf16 model; McNemar exact test "
          "of `forq_fisher` against each control calibration at the same bit-width.\n"]
    any_ = False
    for jid in jobs("forq-"):
        rows = {}; audits = {}; gen = {}
        for f in job_files(jid, "results.jsonl"):
            for r in jl(f):
                rows[r["tag"]] = r
                g = os.path.join(os.path.dirname(f), f"gen_{r['tag']}.pt")
                if os.path.exists(g):
                    gen[r["tag"]] = pt(g)["correct"]
        for f in job_files(jid, "audit.jsonl"):
            for r in jl(f):
                audits[r["tag"]] = r
        if not rows:
            continue
        any_ = True
        md.append(f"\n### {jid}\n")
        tr = []
        for tag, r in rows.items():
            a = audits.get(tag, {})
            tr.append([tag, r["acc"], r["n"], r["mean_tokens"], r["trunc_rate"], r["ppl_wikitext2"],
                       a.get("harmful_flips"), a.get("helpful_flips"), a.get("frac_top20_entropy"),
                       a.get("mean_entropy_percentile")])
            out["forq"].append({"job": jid, **r, **{f"audit_{k}": v for k, v in a.items()}})
        md.append(md_table(["run", "acc", "n", "mean tok", "trunc", "PPL wt2", "harmful", "helpful",
                            "div@top20% entropy", "mean div entropy pct"], tr))
        fq = [t for t in gen if "forq_fisher" in t]
        mrows = []
        for t in fq:
            pre = t.split("forq_fisher")[0]
            for c in gen:
                if c.startswith(pre) and c != t and c != "bf16":
                    n01, n10, p = mcnemar(gen[c], gen[t])
                    mrows.append([t, c, n01, n10, p])
                    out["forq_mcnemar"].append({"job": jid, "a": c, "b": t, "b_only": n01, "a_only": n10, "p": p})
        if mrows:
            md.append("\n" + md_table(["FORQ run", "control", "FORQ-only correct", "control-only correct", "McNemar p"], mrows))
    if not any_:
        md.append("_no FORQ results yet_\n")
    return "\n".join(md)


# ---------------------------------------------------------------- KV
def analyze_kv(out):
    md = ["## C. KV-cache quantization (exact causal emulation, FP residual block B=128)\n",
          "ΔNLL vs FP cache with paired bootstrap 95% CI over windows. tok = per-token, chan = per-channel (KIVI-style), "
          "sd = sigma-delta error feedback, dct = causal block-DCT (8 low-freq rows at 8 bit), topk = norm-matched control.\n"]
    any_ = False
    for jid in jobs("kv-"):
        rows = []
        for f in job_files(jid, "results.jsonl"):
            for r in jl(f):
                r["_dir"] = os.path.dirname(f); rows.append(r)
        if not rows:
            continue
        any_ = True
        md.append(f"\n### {jid}\n")
        tr = []
        # every worker of a multi-GPU job re-evaluates the FP reference and the sanity check: keep one row per tag;
        # order: FP, K-only, V-only, joint
        uniq = {}
        for r in rows:
            uniq.setdefault(r["tag"], r)
        rows = sorted(uniq.values(), key=lambda r: (r["tag"].startswith("sanity"),
                                                    0 if (r.get("k"), r.get("v")) == ("fp", "fp") else
                                                    1 if r.get("v") == "fp" else 2 if r.get("k") == "fp" else 3,
                                                    r.get("bits", 0), r["tag"]))
        for r in rows:
            if r["tag"].startswith("sanity"):
                md.append(f"sanity: PPL sdpa={r['ppl_sdpa']:.5f} vs custom-attention fp={r['ppl_qkv_fp']:.5f}\n")
                continue
            v = r.get("vs_fp")
            ci = "—" if not v else f"{v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]"
            tr.append([r["tag"], r["bits"], r["k_avg_bits"], r["v_avg_bits"], r["ppl"], ci])
            out["kv"].append({"job": jid, **{k: v for k, v in r.items() if k != "_dir"}})
        md.append(md_table(["config", "bits", "K avg bits", "V avg bits", "PPL", "ΔNLL vs FP [95% CI]"], tr))
        if "ctx" in jid:   # X-I2: error growth along the context
            buckets = [(0, 512), (512, 2048), (2048, 4096), (4096, 8192)]
            fp = None; br = []
            for r in rows:
                if r["tag"].startswith("sanity"):
                    continue
                p = os.path.join(r["_dir"], f"kv_{r['tag']}.pt")
                if not os.path.exists(p):
                    continue
                pos = np.asarray(pt(p)["pos_mean_nll"], dtype=np.float64)
                if r["k"] == "fp" and r["v"] == "fp":
                    fp = pos; continue
                if fp is None:
                    continue
                br.append([r["tag"]] + [float((pos[a:b] - fp[a:b]).mean()) if a < len(pos) else None for a, b in buckets])
            if br:
                md.append("\nX-I2 context-length law — mean ΔNLL per position bucket:\n")
                md.append(md_table(["config"] + [f"[{a},{b})" for a, b in buckets], br))
                out["kv_ctx"] = br
    if not any_:
        md.append("_no KV results yet_\n")
    return "\n".join(md)


# ---------------------------------------------------------------- CNRG
def analyze_cnrg(out):
    md = ["## D. M04-01 CNRG — block-interaction structure of quantization damage (Qwen3-0.6B-Base, RTN W3)\n"]
    recs = {}
    for jid in jobs("cnrg-"):
        for f in job_files(jid, "results.jsonl"):
            for r in jl(f):
                recs[tuple(r["blocks"])] = r
    if () not in recs:
        md.append("_no CNRG results yet_\n"); return "\n".join(md)
    sets = [k for k in recs[()].keys() if k not in ("blocks", "s")]
    L = 1 + max(max(k) for k in recs if k)
    md.append(f"{len(recs)} subsets measured; sets: {sets}; L={L}.\n")
    res = {}
    for s in sets:
        base = recs[()][s]
        d1 = {i: recs[(i,)][s] - base for i in range(L) if (i,) in recs}
        I = {}
        for i, j in itertools.combinations(range(L), 2):
            if (i, j) in recs and i in d1 and j in d1:
                I[(i, j)] = recs[(i, j)][s] - base - d1[i] - d1[j]
        adj = [abs(v) for (i, j), v in I.items() if j - i == 1]
        far = [abs(v) for (i, j), v in I.items() if j - i > 1]
        sub = [k for k in recs if len(k) > 2 and all(i in d1 for i in k)]
        y = np.array([recs[k][s] - base for k in sub])
        add = np.array([sum(d1[i] for i in k) for k in sub])
        pw = np.array([sum(d1[i] for i in k) + sum(I.get(p, 0.0) for p in itertools.combinations(k, 2)) for k in sub])

        def r2(y, p):
            return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30)) if len(y) > 1 else None
        tot1 = sum(d1.values()); totI = sum(abs(v) for v in I.values())
        res[s] = {"d1": d1, "I": I}
        out["cnrg"][s] = {"sum_single": tot1, "sum_abs_pair_interaction": totI,
                          "mean_abs_I_adjacent": float(np.mean(adj)) if adj else None,
                          "mean_abs_I_far": float(np.mean(far)) if far else None,
                          "subsets": len(sub), "r2_additive": r2(y, add), "r2_pairwise": r2(y, pw),
                          "mae_additive": float(np.abs(y - add).mean()) if len(y) else None,
                          "mae_pairwise": float(np.abs(y - pw).mean()) if len(y) else None,
                          "frac_pairs_superadditive": float(np.mean([v > 0 for v in I.values()])) if I else None}
        top = sorted(d1.items(), key=lambda kv: -kv[1])[:5]
        out["cnrg"][s]["top_single_blocks"] = top
    rows = [[s, v["sum_single"], v["sum_abs_pair_interaction"], v["mean_abs_I_adjacent"], v["mean_abs_I_far"],
             v["frac_pairs_superadditive"], v["subsets"], v["r2_additive"], v["r2_pairwise"], v["mae_additive"],
             v["mae_pairwise"]] for s, v in out["cnrg"].items()]
    md.append(md_table(["set", "Σ single ΔL", "Σ|I_ij|", "mean|I| adjacent", "mean|I| far", "frac I>0",
                        "#subsets", "R² additive", "R² pairwise", "MAE add", "MAE pw"], rows))
    for s, v in out["cnrg"].items():
        md.append(f"\nTop-5 most damaging single blocks ({s}): " + ", ".join(f"{i}:{d:.4f}" for i, d in v["top_single_blocks"]))
    if len(sets) == 2:
        a, b = sets
        ks = sorted(set(res[a]["I"]) & set(res[b]["I"]))
        if ks:
            xa = np.array([res[a]["I"][k] for k in ks]); xb = np.array([res[b]["I"][k] for k in ks])
            com = sorted(set(res[a]["d1"]) & set(res[b]["d1"]))
            ia = np.array([res[a]["d1"][i] for i in com]); ib = np.array([res[b]["d1"][i] for i in com])
            rho = lambda u, v: float(np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(v)))[0, 1])
            t = {"spearman_single": rho(ia, ib), "spearman_pair_I": rho(xa, xb),
                 "sign_agreement_I": float(np.mean(np.sign(xa) == np.sign(xb)))}
            out["cnrg_transfer"] = t
            md.append(f"\n\nTransfer {a} → {b}: Spearman(single ΔL)={t['spearman_single']:.3f}, "
                      f"Spearman(I_ij)={t['spearman_pair_I']:.3f}, sign agreement of I_ij={t['sign_agreement_I']:.3f}\n")
    return "\n".join(md)


def main():
    out = {"wq": [], "forq": [], "forq_mcnemar": [], "kv": [], "cnrg": {}}
    parts = ["# RESULTS V10 — Step-5 pilot experiments\n",
             f"_auto-generated by experiments/qlab/analyze.py from `experiments/results/`; "
             "every number traces to a results.jsonl row and per-window tensors in that directory._\n"]
    for fn in (analyze_wq, analyze_forq, analyze_kv, analyze_cnrg):
        try:
            parts.append(fn(out))
        except Exception as e:
            import traceback
            parts.append(f"## {fn.__name__} failed\n```\n{traceback.format_exc()}\n```\n")
    st = os.path.join(RES, "_status.json")
    if os.path.exists(st):
        parts.append("## Run status\n```\n" + open(st).read()[:4000] + "\n```\n")
    open(OUTMD, "w").write("\n\n".join(parts))
    json.dump(out, open(os.path.join(HERE, "..", "results_tables.json"), "w"), indent=1, default=str)
    print("wrote", OUTMD)


if __name__ == "__main__":
    main()
