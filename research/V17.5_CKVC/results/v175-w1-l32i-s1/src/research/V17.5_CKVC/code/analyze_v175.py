"""Phân tích E01/E02 V17.5: tỉ lệ SSE so với RTN, bootstrap theo document.
Dùng: python analyze_v175.py <results_dir>... -> in bảng + ghi analysis_v175.json"""
import sys, json, glob, os
import numpy as np, pandas as pd

def load(dirs):
    rec, feat = [], []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "e02_records.parquet"), recursive=True):
            r = pd.read_parquet(f); r["run"] = os.path.relpath(os.path.dirname(f)); rec.append(r)
        for f in glob.glob(os.path.join(d, "**", "e01_features.parquet"), recursive=True):
            r = pd.read_parquet(f); r["run"] = os.path.relpath(os.path.dirname(f)); feat.append(r)
    return (pd.concat(rec) if rec else None), (pd.concat(feat) if feat else None)

def boot_ratio(df, num, den, B=2000, seed=0):
    """ratio-of-sums SSE, resample documents (run,doc) with replacement."""
    g = df.groupby(["run", "doc"])[[num, den]].sum().values
    rng = np.random.default_rng(seed); n = len(g)
    est = g[:, 0].sum() / g[:, 1].sum()
    bs = [(lambda i: g[i, 0].sum() / g[i, 1].sum())(rng.integers(0, n, n)) for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi), n

def main(dirs):
    rec, feat = load(dirs); out = {}
    if rec is None: print("no e02_records"); return
    key = ["run", "doc", "layer", "kvh", "s", "bp", "set"]
    base = rec[rec.variant == "rtn"][key + ["sse"]].rename(columns={"sse": "sse_rtn"})
    m = rec.merge(base, on=key)
    rows = []
    for (bp, st, v), g in m.groupby(["bp", "set", "variant"]):
        if v == "rtn": continue
        est, lo, hi, n = boot_ratio(g, "sse", "sse_rtn")
        rows.append(dict(bp=bp, set=st, variant=v, ratio=est, lo=lo, hi=hi, ndoc=n))
    tab = pd.DataFrame(rows).sort_values(["bp", "set", "ratio"])
    print(tab.to_string(index=False, float_format="%.4f")); out["ratios"] = rows
    # controls: real causal proxy must beat shuffled/sign-flipped proxy
    ctl = []
    for (bp, st), g in tab.groupby(["bp", "set"]):
        d = g.set_index("variant")
        for a, b in [("ck_mix", "shuf_mix"), ("ck_mix", "wsign_mix"), ("ck_mix", "vonly_mix"), ("kq_ck_mix", "kq_mix")]:
            if a in d.index and b in d.index:
                ctl.append(dict(bp=bp, set=st, a=a, b=b, a_hi=d.loc[a, "hi"], b_lo=d.loc[b, "lo"],
                                sep=bool(d.loc[a, "hi"] < d.loc[b, "lo"])))
    out["controls"] = ctl; print(pd.DataFrame(ctl).to_string(index=False))
    if feat is not None and "rho_fit" in feat:   # H175-5: transfer obstruction vs ybar dispersion
        f = feat.dropna(subset=["rho_fit", "ybar_disp"])
        if len(f) > 10:
            from scipy.stats import spearmanr
            r, p = spearmanr(f["ybar_disp"], f["rho_fit"]); out["H175_5"] = dict(spearman=float(r), p=float(p), n=len(f))
            print("H175-5 spearman(ybar_disp, rho_fit) =", r, "p =", p, "n =", len(f))
    json.dump(out, open("analysis_v175.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main(sys.argv[1:] or ["../results"])


def guard(dirs, B=2000, seed=0):
    """G2: guard accepts ck_gfit on a tile iff its held-out-proxy SSE beats RTN (gv_new < gv_rtn, causal).
    Report per bitpair & set: accept rate, ratio(guarded)/RTN with doc-bootstrap CI, same-coverage random gate."""
    rec, feat = load(dirs)
    key = ["run", "doc", "layer", "kvh", "s", "bp"]
    f = feat[key + ["gv_new", "gv_rtn"]].drop_duplicates(key)
    r = rec[rec.variant.isin(["rtn", "ck_gfit"])].pivot_table(index=key + ["set"], columns="variant", values="sse").reset_index()
    m = r.merge(f, on=key)
    m["acc"] = m.gv_new < m.gv_rtn
    rng = np.random.default_rng(seed); out = []
    for (bp, st), g in m.groupby(["bp", "set"]):
        g = g.copy()
        g["sse_g"] = np.where(g.acc, g.ck_gfit, g.rtn)
        p = g.acc.mean()
        g["sse_r"] = np.where(rng.random(len(g)) < p, g.ck_gfit, g.rtn)
        est, lo, hi, n = boot_ratio(g, "sse_g", "rtn", B)
        er, lr, hr, _ = boot_ratio(g, "sse_r", "rtn", B)
        eu, lu, hu, _ = boot_ratio(g, "ck_gfit", "rtn", B)
        out.append(dict(bp=bp, set=st, accept=round(float(p), 3), guarded=est, g_lo=lo, g_hi=hi,
                        random_gate=er, unguarded=eu, u_hi=hu, ndoc=n))
    t = pd.DataFrame(out)
    print(t.to_string(index=False, float_format="%.4f"))
    return t


if __name__ == "__main__" and os.environ.get("GUARD"):
    guard(sys.argv[1:])
