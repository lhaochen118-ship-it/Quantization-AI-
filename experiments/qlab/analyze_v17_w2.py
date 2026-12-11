# analyze_v17_w2.py — V17 wave 2 (PROTOCOL_V17_W2.md). Per job: every candidate vs the in-job tier anchor on
# B = C4-val windows [128, n) (paired cluster bootstrap, clusters of 8, Holm within the experiment);
# parity: in-job tier == W1 tier of the same cell (same seed, same code path) on the C4 NLL vector.
# Writes qlab_docs/RESULTS_V17_W2.md and results_v17_w2.json. Read-only on results.
import json, os, glob, sys
import numpy as np
import analyze_v17 as a

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
TIER = "tier_row_fisher_234"


def tags_of(jd):
    t = set()
    for p in glob.glob(os.path.join(jd, "nll_*_at_*.pt")) + glob.glob(os.path.join(jd, "w[01]", "nll_*_at_*.pt")):
        t.add(os.path.basename(p)[4:].split("_at_")[0])
    return sorted(t)


def short(t):
    return t.replace("tierF__", "").replace("c4_multi__", "")


def job_table(jd):
    tags = tags_of(jd)
    L = {t: a.nll(jd, t) for t in tags}
    L = {t: v for t, v in L.items() if v is not None and len(v) >= 192}
    if TIER not in L:
        return None
    n = min(len(v) for v in L.values())
    L = {t: np.asarray(v[:n]) for t, v in L.items()}
    cl = np.arange(n) // a.CL
    B = slice(128, n)
    rows, ps = {}, []
    for t, v in L.items():
        if t == TIER:
            continue
        m, ci, p = a.paired_cluster_boot(v[B] - L[TIER][B], cl[B])
        mb, _, pb = a.paired_cluster_boot(L[TIER][B] - v[B], cl[B])      # P(tier - cand <= 0): p for "better"
        rows[t] = {"B_minus_tier": m, "ci95": list(ci), "p_worse": p, "p_better": pb,
                   "A_minus_tier": float((v[:128] - L[TIER][:128]).mean())}
    ks = list(rows)
    if ks:
        for key in ("p_better", "p_worse"):
            for t, h in zip(ks, a.holm([rows[t][key] for t in ks])):
                rows[t][key + "_holm"] = float(h)
    return {"n_windows": n, "rows": rows, "tier_B": float(L[TIER][B].mean())}


def w1_parity(jd):
    """c-jobs: the in-job tier plan must equal the W1 T-/W2-job tier plan of the same cell (bit-exact)."""
    cid = os.path.basename(jd).split("-", 2)[2]                     # q4b-w3g128-s0
    w1 = os.path.join(RES, ("v17-t-" if "w3g128" in cid else "v17-w2-") + cid)
    fa, fb = a._find(jd, f"alloc_{TIER}.pt"), a._find(w1, f"alloc_{TIER}.pt")
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return None
    import torch
    x, y = torch.load(fa), torch.load(fb)
    return int(sum(int((x[k] != y[k]).sum()) for k in x))


def e11(jd):
    """d(a) = NLL_seqnorm(a) - NLL_tier(a) on B; W(a) = W_fp + a (W_q - W_fp). Fit d = c1 a + c2 a^2 on a <= 0.5,
    extrapolate to a = 1: residual = d(1) - fit(1) (finite-bit part the second-order proxy cannot see)."""
    T, S = TIER, "tierF__c4_multi__b100"
    al = [0.125, 0.25, 0.5, 0.75, 1.0]
    d, ok = {}, True
    for x in al:
        sfx = "" if x == 1.0 else f"__a{int(round(x * 1000)):04d}"
        u, v = a.nll(jd, S + sfx), a.nll(jd, T + sfx)
        if u is None or v is None:
            ok = False; break
        n = min(len(u), len(v)); d[x] = np.asarray(u[:n]) - np.asarray(v[:n])
    if not ok:
        return None
    n = min(len(v) for v in d.values()); B = slice(128, n); cl = np.arange(n) // a.CL
    mean = {x: float(d[x][B].mean()) for x in al}
    X = np.array([[x, x * x] for x in al if x <= 0.5]); y = np.array([mean[x] for x in al if x <= 0.5])
    c1, c2 = np.linalg.lstsq(X, y, rcond=None)[0]
    pred1 = float(c1 + c2)
    # residual uncertainty: bootstrap the same fit over clusters
    rng = np.random.default_rng(0); uc = np.unique(cl[B]); res = []
    for _ in range(2000):
        pick = rng.choice(uc, len(uc)); idx = np.concatenate([np.where(cl == c)[0] for c in pick])
        idx = idx[idx >= 128]
        yy = np.array([d[x][idx].mean() for x in al if x <= 0.5]); cc = np.linalg.lstsq(X, yy, rcond=None)[0]
        res.append(float(d[1.0][idx].mean() - cc.sum()))
    lo, hi = np.percentile(res, [2.5, 97.5])
    return {"d_by_alpha": mean, "c1": float(c1), "c2": float(c2), "pred_d1_quadratic": pred1,
            "d1": mean[1.0], "residual": mean[1.0] - pred1, "residual_ci95": [float(lo), float(hi)]}


def main():
    out, md = {}, ["# RESULTS V17 — Wave 2 (tự sinh bởi `analyze_v17_w2.py`)", "",
                   "So mọi ứng viên với tier **của cùng job** trên B = C4-val windows [128, n); âm = tốt hơn tier. "
                   "CI95 bootstrap theo cụm 8 window; p một phía có hiệu chỉnh +1, Holm trong từng job. Protocol: `PROTOCOL_V17_W2.md`.", ""]
    for exp, pat in (("E10/E04 (c-jobs)", "v17-c-*"), ("E11", "v17-e11-*"), ("E09", "v17-e09-*"), ("E08", "v17-e08-*"),
                     ("E05", "v17-e05-*"), ("E12 FAR (W3)", "v17-far-*"), ("E18 họ mới (W3)", "v17-h-*")):
        jobs = sorted(d for d in glob.glob(os.path.join(RES, pat)) if os.path.isdir(d))
        if not jobs:
            continue
        md += [f"## {exp}", ""]
        for jd in jobs:
            r = job_table(jd)
            if r is None:
                continue
            name = os.path.basename(jd)
            if name.startswith("v17-e11-"):
                r["e11"] = e11(jd)
                if r["e11"]:
                    e = r["e11"]
                    md.append(f"**{name} — E11:** d(α) = seqnorm − tier trên B: " +
                              ", ".join(f"α={k}: {v:+.4f}" for k, v in e["d_by_alpha"].items()) +
                              f". Fit α ≤ 0,5: c1 = {e['c1']:+.4f}, c2 = {e['c2']:+.4f} → dự báo d(1) = "
                              f"{e['pred_d1_quadratic']:+.4f}; thật {e['d1']:+.4f}; **phần dư {e['residual']:+.4f}** "
                              f"[{e['residual_ci95'][0]:+.4f}, {e['residual_ci95'][1]:+.4f}]")
                    md.append("")
            if name.startswith("v17-c-"):
                r["w1_tier_rows_differ"] = w1_parity(jd)
            out[name] = r
            par = f" · tier = W1 tier: {'✓' if r.get('w1_tier_rows_differ') == 0 else r.get('w1_tier_rows_differ')}" \
                if "w1_tier_rows_differ" in r else ""
            md.append(f"**{name}** (n={r['n_windows']}{par})")
            md.append("")
            md.append("| ứng viên | B − tier | CI95 | p tốt hơn (Holm) | p tệ hơn (Holm) |")
            md.append("|---|---|---|---|---|")
            for t, x in sorted(r["rows"].items(), key=lambda kv: kv[1]["B_minus_tier"]):
                md.append(f"| {short(t)} | {x['B_minus_tier']:+.4f} | [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] | "
                          f"{x['p_better_holm']:.4f} | {x['p_worse_holm']:.4f} |")
            md.append("")
    json.dump(out, open(os.path.join(HERE, "..", "results_v17_w2.json"), "w"), indent=1, default=float)
    open(os.path.join(HERE, "..", "qlab_docs", "RESULTS_V17_W2.md"), "w").write("\n".join(md) + "\n")
    print(f"{len(out)} W2 jobs analysed")


if __name__ == "__main__":
    main()
