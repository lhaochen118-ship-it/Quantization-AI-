# analyze_v15.py — implements experiments/qlab_docs/PROTOCOL_V15.md (E00, K1/H-CTL, K2-a, H-BE, H-AO, H-K0, H-C1,
# H-AW, H-70B-S, E07 slice, E09 cliff). Pure CPU post-processing of experiments/results/v15-*. Missing jobs -> "pending".
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import job_files, pt, md_table, RES  # noqa: E402
from analyze_v11 import boot, holm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTMD = os.path.join(HERE, "..", "qlab_docs", "RESULTS_V15.md"); OUTJS = os.path.join(HERE, "..", "results_v15.json")
NAMES = {"l8": "Llama-3-8B", "q25": "Qwen2.5-3B", "q4b": "Qwen3-4B-Base", "smol": "SmolLM2-1.7B", "q17": "Qwen3-1.7B",
         "l32": "Llama-3.2-3B", "q17b": "Qwen3-1.7B-Base", "q4": "Qwen3-4B"}
T = "tier_row_fisher_234"
CELLS = [(m, c) for m in ("l8", "q25", "q4b") for c in ("w3g128", "w2g64")]
RIVALS = ["rule_hmse_234", "rule_closedform_234", "rule_salience_234", "rule_outlier_234"]
E00_REF = {"gptq_w3g128": 10.4147, "tier_row_fisher_234_at_w3g128": 7.8008}   # v13-l3b8-w3g128-slim-s0 (V12 numbers)


# ------------------------------------------------------------------ rows
def rows_in(jid, sub=None):
    out = {}
    for f in job_files(jid, "results.jsonl"):
        if sub is not None and f"/{sub}/" not in f:
            continue
        for line in open(f):
            r = json.loads(line)
            if "tag" in r:
                r["_dir"] = os.path.dirname(f)
                out.setdefault(r["tag"], r)
    return out


def seed_rows(short, cell, prefix="v15-wq"):
    """list (one per finished seed) of tag -> row"""
    if short == "l8":
        rs = [rows_in(f"{prefix}-l8-{cell}-s{s}") for s in (0, 1, 2)]
    else:
        rs = [rows_in(f"{prefix}-{short}-{cell}", f"s{s}") for s in (0, 1, 2)]
    return [r for r in rs if r]


def nll(r, m="wikitext2"):
    return np.asarray(pt(os.path.join(r["_dir"], f"nll_{r['tag']}.pt"))[m], np.float64)


def best_gptq(rows, cell, sfx=""):
    """best-GPTQ = min{act, noact} by C4-val of the same job (chosen on C4, reported on WikiText-2, A23)"""
    c = [rows[t] for t in (f"gptq_{cell}{sfx}", f"gptq_{cell}_noact{sfx}") if t in rows]
    return min(c, key=lambda r: r["ppl_c4"]) if c else None


def vtag(v, cell, sfx=""):
    return f"{v}_at_{cell}{sfx}"


def cmp_rows(pairs):
    """pairs: [(ref_row, alt_row)] one per seed -> pooled per-window dNLL (alt - ref), windows resampled jointly (A33)"""
    d = np.mean([nll(a) - nll(r) for r, a in pairs], 0)
    m, se, lo, hi = boot(np.zeros_like(d), d)
    p = math.erfc(abs(m / se) / math.sqrt(2)) if se > 0 else 1.0
    return {"dnll": m, "ci": [lo, hi], "p": p, "n_seeds": len(pairs),
            "ppl_ref": float(np.mean([r["ppl_wikitext2"] for r, _ in pairs])),
            "ppl_alt": float(np.mean([a["ppl_wikitext2"] for _, a in pairs])),
            "bpw_ref": float(np.mean([r["bpw"] for r, _ in pairs])), "bpw_alt": float(np.mean([a["bpw"] for _, a in pairs]))}


def vs_best(srows, cell, v, sfx=""):
    pairs = [(best_gptq(r, cell, sfx), r[vtag(v, cell, sfx)]) for r in srows
             if best_gptq(r, cell, sfx) and vtag(v, cell, sfx) in r]
    return cmp_rows(pairs) if pairs else None


def vs_variant(srows, cell, ref_v, alt_v):
    pairs = [(r[vtag(ref_v, cell)], r[vtag(alt_v, cell)]) for r in srows if vtag(ref_v, cell) in r and vtag(alt_v, cell) in r]
    return cmp_rows(pairs) if pairs else None


def fmt(c):
    if c is None:
        return ["pending"] * 4
    return [f"{c['ppl_ref']:.3f} → {c['ppl_alt']:.3f}", f"{c['dnll']:+.4f} [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}]",
            f"{c.get('p_holm', c['p']):.2g}", c["n_seeds"]]


def verdict(holds, complete):
    return "HOLDS" if holds and complete else ("not met" if complete else "pending")


# ------------------------------------------------------------------ E00
def e00(res, md):
    r = rows_in("v15-wq-l8-w3g128-s0")
    out = {}
    for t, ref in E00_REF.items():
        if t in r:
            out[t] = {"v15": r[t]["ppl_wikitext2"], "ref": ref, "rel": r[t]["ppl_wikitext2"] / ref - 1}
    ok = len(out) == 2 and all(abs(v["rel"]) <= 0.005 for v in out.values())
    res["E00"] = {"rows": out, "holds": verdict(ok, len(out) == 2)}
    md += ["## E00 — tái lập pipeline (Llama-3-8B W3g128 seed 0, ±0,5% PPL)\n",
           md_table(["tag", "PPL V15", "PPL V12/V13", "lệch"],
                    [[t, f"{v['v15']:.4f}", f"{v['ref']:.4f}", f"{100 * v['rel']:+.3f}%"] for t, v in out.items()]) or "pending",
           f"\n**E00: {res['E00']['holds']}**\n"]


# ------------------------------------------------------------------ E01 / K1 and E20(a) / K2-a
def k1_k2(res, md):
    allv = [T, "ctl_random_234", "ctl_shuffled_234", "ctl_module_234", "ctl_oracle_234", "tier_layer_fisher_234"] + RIVALS
    tab, k1rows, k2 = [], [], {v: [] for v in RIVALS}
    ctl = []
    for m, c in CELLS:
        sr = seed_rows(m, c)
        if not sr:
            continue
        g = {v: vs_best(sr, c, v) for v in allv}
        for v in allv:
            if g[v]:
                tab.append([NAMES[m], c, v] + fmt(g[v]))
        gt = -g[T]["dnll"] if g[T] else None
        ratio = {v: (-g[v]["dnll"] / gt if g[v] and gt and gt > 0 else None) for v in ("ctl_shuffled_234", "ctl_random_234", "ctl_oracle_234")}
        for v in ("ctl_random_234", "ctl_shuffled_234"):
            cc = vs_variant(sr, c, v, T)
            if cc:
                ctl.append(dict(cc, cell=(m, c), vs=v))
        for v in RIVALS:
            cc = vs_variant(sr, c, v, T)
            if cc:
                k2[v].append(dict(cc, cell=(m, c)))
        k1rows.append({"cell": (m, c), "gain_tier": gt, "ratio": ratio, "n_seeds": len(sr)})
    adj_ctl = holm([c["p"] for c in ctl])
    for c, a in zip(ctl, adj_ctl):
        c["p_holm"] = a
    for v in RIVALS:
        for c, a in zip(k2[v], holm([c["p"] for c in k2[v]])):
            c["p_holm"] = a
    complete = len(k1rows) == 6 and all(r["n_seeds"] == 3 for r in k1rows)
    beats = {}
    for c in ctl:
        beats.setdefault(c["cell"], []).append(c["p_holm"] < .01 and c["dnll"] < 0)
    h_ctl = sum(all(v) and len(v) == 2 for v in beats.values()) >= 5
    shuf_ok = sum(1 for r in k1rows if r["ratio"]["ctl_shuffled_234"] is not None and r["ratio"]["ctl_shuffled_234"] < .7) >= 4
    rand_ok = sum(1 for r in k1rows if r["ratio"]["ctl_random_234"] is not None and r["ratio"]["ctl_random_234"] < .5) >= 4
    res["K1"] = {"H-CTL": verdict(h_ctl, complete), "K1": verdict(shuf_ok and rand_ok, complete), "cells": k1rows,
                 "tier_vs_ctl": ctl}
    k2v = {v: sum(1 for c in k2[v] if c["p_holm"] < .05 and c["dnll"] < 0) for v in RIVALS}
    res["K2-a"] = {"wins": k2v, "holds": verdict(all(w >= 4 for w in k2v.values()), complete), "cells": k2}
    md += ["## E01 / E20(a) — biến thể so với best-GPTQ (gộp seed)\n",
           md_table(["model", "cell", "variant", "PPL best-GPTQ → variant", "ΔNLL [95% CI]", "p", "seeds"], tab) or "pending",
           "\n### K1 (Fisher có thật không)\n",
           md_table(["cell", "lợi tier (−ΔNLL)", "shuffled/tier", "random/tier", "oracle/tier"],
                    [[f"{NAMES[r['cell'][0]]} {r['cell'][1]}", f"{r['gain_tier']:.4f}" if r["gain_tier"] is not None else "-"]
                     + [f"{r['ratio'][v]:.2f}" if r["ratio"][v] is not None else "-" for v in
                        ("ctl_shuffled_234", "ctl_random_234", "ctl_oracle_234")] for r in k1rows]) or "pending",
           f"\n**H-CTL: {res['K1']['H-CTL']} · K1: {res['K1']['K1']}**\n",
           "### K2-a (tier vs quy tắc phân bổ khác, cùng backend, cùng byte)\n",
           md_table(["rival", "cell", "PPL rival → tier", "ΔNLL tier − rival [95% CI]", "p (Holm)", "seeds"],
                    [[v, f"{NAMES[c['cell'][0]]} {c['cell'][1]}"] + fmt(c) for v in RIVALS for c in k2[v]]) or "pending",
           f"\n**K2-a: {res['K2-a']['holds']}** (thắng ở ≥ 4/6 ô cho từng rival: {k2v})\n"]


# ------------------------------------------------------------------ E03 / H-BE
def hbe(res, md):
    vs = [T, "tier_row_fisher_2345", "tier_row_fisher_345", "tier_row_fisher_3456"]
    out, tab = {}, []
    for m in ("l8", "q4b"):
        sr = [rows_in(f"v15-w4-l8-s{s}") for s in (0, 1, 2)] if m == "l8" else [rows_in("v15-w4-q4b", f"s{s}") for s in (0, 1, 2)]
        sr = [r for r in sr if r]
        out[m] = {v: vs_best(sr, "w4g128", v) for v in vs} if sr else {}
        out[m]["n_seeds"] = len(sr)
        for v in vs:
            if out[m].get(v):
                tab.append([NAMES[m], v] + fmt(out[m][v]))
    complete = all(out[m]["n_seeds"] == 3 for m in out)
    be1 = all(out[m].get(T) and not (out[m][T]["ci"][1] < 0) for m in out)
    be2 = any(all(out[m].get(v) and out[m][v]["ci"][1] < 0 for m in out) for v in ("tier_row_fisher_345", "tier_row_fisher_3456"))
    res["H-BE"] = {"H-BE1": verdict(be1, complete), "H-BE2": verdict(be2, complete), "cells": out}
    md += ["## E03 — break-even 4 bit\n",
           md_table(["model", "variant", "PPL best-GPTQ W4 → variant", "ΔNLL [95% CI]", "p", "seeds"], tab) or "pending",
           f"\n**H-BE1: {res['H-BE']['H-BE1']} · H-BE2: {res['H-BE']['H-BE2']}**\n"]


# ------------------------------------------------------------------ E19 / H-AO
def hao(res, md):
    tab, cells = [], []
    for m in ("smol", "q17", "l32"):
        for c in ("w2g64", "w3g64"):
            pairs = []
            for s in (0, 1, 2):
                a, b = rows_in(f"v15-ao-{m}-{c}-s{s}", "act"), rows_in(f"v15-ao-{m}-{c}-s{s}", "noact")
                ta, tb = a.get(vtag(T, c)), b.get(vtag(T, c, "_tnoact"))
                bg = best_gptq(a, c)
                if ta and tb and bg:
                    pairs.append((bg, min((ta, tb), key=lambda r: r["ppl_c4"])))
            if pairs:
                cc = cmp_rows(pairs); cc["cell"] = (m, c); cells.append(cc)
    for c, a in zip(cells, holm([c["p"] for c in cells])):
        c["p_holm"] = a
    for c in cells:
        tab.append([NAMES[c["cell"][0]], c["cell"][1]] + fmt(c))
    loses = [c for c in cells if c["p_holm"] < .05 and c["dnll"] > 0]
    complete = len(cells) == 6 and all(c["n_seeds"] == 3 for c in cells)
    res["H-AO"] = {"holds": verdict(not loses, complete), "cells": cells}
    md += ["## E19 — tier chọn act/noact theo C4 so với best-GPTQ\n",
           md_table(["model", "cell", "PPL best-GPTQ → tier(chọn)", "ΔNLL [95% CI]", "p (Holm)", "seeds"], tab) or "pending",
           f"\n**H-AO: {res['H-AO']['holds']}**\n"]


# ------------------------------------------------------------------ E04 / H-K0
def hk0(res, md):
    out, tab = {}, []
    for m in ("l8", "q25", "q4b", "q17b"):
        fs = job_files(f"v15-kd-{m}", "kdiag_L*_s*.json")
        if not fs:
            continue
        ds = [json.load(open(f)) for f in fs]
        pm = [v for d in ds for v in d["per_matrix"].values()]
        r2 = float(np.median([v["r2_additive_log"] for v in pm]))
        od = [v for v in pm if v["type"] in ("o_proj", "down_proj")]
        rowcol = float(np.median([v["var_log_row"] / max(v["var_log_col"], 1e-12) for v in od])) if od else float("nan")
        kv = [v for v in pm if v["type"] in ("k_proj", "v_proj")]
        tok0 = float(np.median([v["share_g_tok0"] for v in kv])) if kv else float("nan")
        ok = r2 >= .9 and rowcol < .2 and tok0 >= .5
        out[m] = {"r2_add_median": r2, "row_over_col_var_o_down": rowcol, "g_tok0_share_kv": tok0, "ok": ok, "runs": len(ds)}
        tab.append([NAMES[m], f"{r2:.3f}", f"{rowcol:.3f}", f"{tok0:.3f}", len(ds), "✓" if ok else "✗"])
    complete = len(out) == 4 and all(v["runs"] == 4 for v in out.values())
    res["H-K0"] = {"holds": verdict(sum(v["ok"] for v in out.values()) >= 3, complete), "models": out}
    md += ["## E04 — cấu trúc Kronecker / sink\n",
           md_table(["model", "median R² log-cộng tính", "var hàng / var cột (o, down)", "tỉ trọng g token 0 (k, v)", "runs", "đạt"],
                    tab) or "pending", f"\n**H-K0: {res['H-K0']['holds']}**\n"]


# ------------------------------------------------------------------ E11 / H-C1
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def hc1(res, md):
    out, tab = {}, []
    for m in ("l8", "q25", "q17b"):
        rs = []
        for f in job_files(f"v15-kv-{m}", "results.jsonl"):
            rs += [json.loads(l) for l in open(f)]
        for b in (2, 3):
            k = [r for r in rs if r.get("side") == "k" and r.get("bits") == b and r["stats"].get("tv") is not None
                 and r["stats"].get("k_mse") is not None]
            if len(k) < 4:
                continue
            d = [r["dnll"] for r in k]
            rho_tv, rho_kl = spearman(d, [r["stats"]["tv"] for r in k]), spearman(d, [r["stats"]["kl"] for r in k])
            rho_mse = spearman(d, [r["stats"]["k_mse"] for r in k])
            out[f"{m}-b{b}"] = {"rho_tv": rho_tv, "rho_kl": rho_kl, "rho_mse": rho_mse, "n": len(k),
                                "ok": max(rho_tv, rho_kl) >= .8 and max(rho_tv, rho_kl) > rho_mse}
            tab.append([NAMES[m], b, len(k), f"{rho_tv:.2f}", f"{rho_kl:.2f}", f"{rho_mse:.2f}"])
    complete = len(out) == 6
    res["H-C1"] = {"holds": verdict(all(v["ok"] for v in out.values()) and out, complete), "cells": out}
    md += ["## E11 — thứ hạng ΔNLL của quantizer K so với TV/KL attention và MSE key\n",
           md_table(["model", "bits", "quantizers", "ρ(ΔNLL, TV)", "ρ(ΔNLL, KL)", "ρ(ΔNLL, MSE)"], tab) or "pending",
           f"\n**H-C1: {res['H-C1']['holds']}**\n"]


# ------------------------------------------------------------------ E17 / H-AW
def haw(res, md):
    out, tab = {}, []
    for base, seeds in (("rot", (0, 1)), ("awq", (0,))):
        for s in seeds:
            a, b = rows_in(f"v15-aw-l8-{base}-s{s}-res"), rows_in(f"v15-aw-l8-{base}-s{s}-off")
            for t in (f"gptq_w3g128_{base}", vtag(T, "w3g128", f"_{base}")):
                if t in a and t in b:
                    rel = b[t]["ppl_wikitext2"] / a[t]["ppl_wikitext2"] - 1
                    fa, fb = glob.glob(os.path.join(a[t]["_dir"], "fisher*.pt")), glob.glob(os.path.join(b[t]["_dir"], "fisher*.pt"))
                    fr = None
                    if fa and fb:
                        A, B = pt(fa[0]), pt(fb[0])
                        if isinstance(A, dict):
                            fr = max(float(((A[k].double() - B[k].double()).abs().max() /
                                            A[k].double().abs().max().clamp_min(1e-30))) for k in A if k in B)
                    out[f"{base}-s{s}-{t}"] = {"ppl_res": a[t]["ppl_wikitext2"], "ppl_off": b[t]["ppl_wikitext2"], "rel": rel,
                                              "fisher_max_rel": fr}
                    tab.append([base, s, t, f"{a[t]['ppl_wikitext2']:.4f}", f"{b[t]['ppl_wikitext2']:.4f}", f"{100 * rel:+.3f}%",
                                f"{fr:.1e}" if fr is not None else "-"])
    ok = out and all(abs(v["rel"]) <= .001 and (v["fisher_max_rel"] is None or v["fisher_max_rel"] <= 1e-3) for v in out.values())
    res["H-AW"] = {"holds": verdict(bool(ok), len(out) == 6), "rows": out}
    md += ["## E17 — AWQ / rotation có và không offload\n",
           md_table(["base", "seed", "tag", "PPL resident", "PPL offload", "lệch", "Fisher max rel"], tab) or "pending",
           f"\n**H-AW: {res['H-AW']['holds']}**\n"]


# ------------------------------------------------------------------ E02 / H-70B-S
def h70s(res, md):
    cells = []
    for s in (1, 2):
        r = rows_in(f"v15-l70-s{s}")
        g, t = r.get("gptq_w3g128"), r.get(vtag(T, "w3g128"))
        if g and t:
            c = cmp_rows([(g, t)]); c["seed"] = s; cells.append(c)
    ok = len(cells) == 2 and all(c["dnll"] < 0 for c in cells)
    res["H-70B-S"] = {"holds": verdict(ok, len(cells) == 2), "seeds": cells,
                      "note": "gộp DL với seed 0 (V14) và zero-shot: xem analyze_v14 H-70B-ZS cho định dạng"}
    md += ["## E02 — Llama-3-70B W3g128 seed 1, 2\n",
           md_table(["seed", "PPL GPTQ → tier", "ΔNLL [95% CI]", "p", "n"], [[c["seed"]] + fmt(c) for c in cells]) or "pending",
           f"\n**H-70B-S (phần ΔNLL theo seed): {res['H-70B-S']['holds']}**\n"]


# ------------------------------------------------------------------ E07 slice (deviation D1) and E09
def e07(res, md):
    tab, out = [], {}
    for cal in ("c4", "gsm8k"):
        for s in (0, 1, 2):
            r = rows_in(f"v15-rs-q4-{cal}-s{s}")
            for t, row in r.items():
                if "gsm8k" in row:
                    out[f"{cal}-s{s}-{t}"] = row["gsm8k"]
                    tab.append([cal, s, t, f"{100 * row['gsm8k']['acc']:.2f}", row["gsm8k"]["n"],
                                f"{row['gsm8k']['mean_new_tokens']:.0f}", f"{row['ppl_wikitext2']:.3f}"])
    res["E07-slice"] = out
    md += ["## E07 (lát cắt sớm, deviation D1) — Qwen3-4B W3g128 GSM8K\n",
           md_table(["calib", "seed", "tag", "acc %", "n", "token TB", "PPL wt2"], tab) or "pending", ""]


def e09(res, md):
    tab, out = [], {}
    for f in sorted(glob.glob(os.path.join(RES, "v15-mg-*", "**", "margin.json"), recursive=True)):
        d = json.load(open(f)); jid = os.path.relpath(f, RES).split(os.sep)[0]
        out[jid] = [{k: r[k] for k in ("name", "bits", "kl", "tv", "flip", "dnll")} for r in d["runs"]]
        for r in d["runs"]:
            tab.append([jid, r["name"], r["bits"], f"{r['kl']:.4f}", f"{r['flip']:.4f}", f"{r['dnll']:+.4f}"])
    res["E09"] = out
    md += ["## E09 — tỉ lệ đổi top-1 theo bit\n", md_table(["job", "cấu hình", "bits", "KL", "flip", "ΔNLL"], tab) or "pending", ""]


def status(res, md):
    st = os.path.join(os.environ.get("QLAB_WORK", "/tmp/qlab_work"), "state.json")
    if os.path.exists(st):
        bad = [(j["id"], j["status"]) for j in json.load(open(st)) if j["status"] in ("FAILED", "BLOCKED")]
        res["failed"] = bad
        md += ["## Job FAILED / BLOCKED\n", md_table(["job", "status"], [list(b) for b in bad]) or "không có", ""]


def main():
    res = {}
    md = ["# RESULTS V15 — Master Plan V10.0 wave 1\n",
          "_Generated by `qlab/analyze_v15.py` following `PROTOCOL_V15.md`. ΔNLL = alt − ref trên cửa sổ WikiText-2; âm = alt "
          "tốt hơn. Ô nhiều seed gộp ΔNLL theo cửa sổ (cửa sổ lấy mẫu lại chung, A33)._\n"]
    for f in (e00, k1_k2, hbe, hao, hk0, hc1, haw, h70s, e07, e09, status):
        try:
            f(res, md)
        except Exception as e:            # one broken block must not hide the others
            md.append(f"\n> {f.__name__}: lỗi phân tích `{type(e).__name__}: {e}`\n")
            res[f.__name__ + "_error"] = repr(e)
    json.dump(res, open(OUTJS, "w"), indent=1, default=float)
    open(OUTMD, "w").write("\n".join(md) + "\n")
    print("wrote", OUTMD, {k: (v.get("holds") if isinstance(v, dict) and "holds" in v else "") for k, v in res.items()})


if __name__ == "__main__":
    main()
