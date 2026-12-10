# analyze_v16.py — wave 2 (DIRECTIONS_V16.md): Fisher-estimator study (D1-D10), GSM8K (D11), zero-shot (D12), bit sets
# (D13), rate sweep (D14), additivity (D15), rot/awq/slim (D16-D18). Pure CPU post-processing of results/v16-*.
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import job_files, pt, md_table, RES  # noqa: E402
from analyze_v15 import rows_in, nll, cmp_rows, fmt, NAMES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTMD = os.path.join(HERE, "..", "qlab_docs", "RESULTS_V16.md"); OUTJS = os.path.join(HERE, "..", "results_v16.json")
T = "tier_row_fisher_234"
FE_CELLS = [("q4b", "w3g128"), ("q4b", "w2g64"), ("q17b", "w3g128"), ("q25", "w3g128"), ("l8", "w3g128"),
            ("l32", "w3g128")]
FSRC = ["c4_true", "c4_skip1", "c4_skip4", "wikitext2", "mixwt", "c4_n512", "oracle"]
VFE = [T] + [f"tierF__{f}" for f in FSRC] + ["tierP__25", "tierP__50", "tierP__75", "tierS__50", "tierC__99", "tierM",
                                             "tier_row_kcal_234", "tier_refish_234", "tier_refishgm_234"]


def fe_rows(m, c, prefix="v16-fe"):
    return [r for r in (rows_in(f"{prefix}-{m}-{c}-s{s}") for s in (0, 1, 2)) if r]


def pair(srows, c, ref, alt):
    ps = [(r[ref], r[alt]) for r in srows if ref in r and alt in r]
    return cmp_rows(ps) if ps else None


def fe_study(res, md, prefix="v16-fe", VFE=VFE, title="## D1–D9 — ước lượng Fisher (cùng E/Hessian C4; chỉ đổi Fisher)\n",
             key="fe"):
    md.append(title)
    out, summ = {}, {v: {} for v in VFE}
    for m, c in FE_CELLS:
        sr = fe_rows(m, c, prefix)
        if not sr:
            continue
        g, tags = f"gptq_{c}", {v: (f"gptq_{c}_noact" if v == "gptq_noact" else f"{v}_at_{c}") for v in VFE}
        orc = pair(sr, c, tags[T], tags["tierF__oracle"]) if "tierF__oracle" in tags else None
        rows = []
        for v in VFE:
            a = pair(sr, c, g, tags[v]); b = pair(sr, c, tags[T], tags[v]) if v != T else None
            close = (b["dnll"] / orc["dnll"]) if (b and orc and abs(orc["dnll"]) > 1e-9) else None
            out[f"{m}/{c}/{v}"] = {"vs_gptq": a, "vs_tier": b, "gap_closed": close}
            summ[v][f"{m}/{c}"] = {"vs_gptq": a, "vs_tier": b, "gap_closed": close}
            rows.append([v, *(fmt(a)[:2]), (f"{b['dnll']:+.4f} [{b['ci'][0]:+.4f},{b['ci'][1]:+.4f}]" if b else "-"),
                         (f"{close:.2f}" if close is not None else "-"), a["n_seeds"] if a else 0])
        md += [f"### {NAMES.get(m, m)} {c}\n", md_table(["variant", "PPL GPTQ → variant", "ΔNLL vs GPTQ [95% CI]",
                                                          "ΔNLL vs tier [95% CI]", "khoảng tier→oracle đã lấp", "seeds"], rows)]
    # headline criterion (DIRECTIONS_V16 §6)
    head = []
    for v in VFE:
        if v in (T, "tierF__oracle"):
            continue
        cells = summ[v]
        if not cells:
            continue
        no_loss = all(x["vs_gptq"] and x["vs_gptq"]["ci"][0] <= 0 for x in cells.values())
        keep = [(-cells[k]["vs_gptq"]["dnll"]) / max(-summ[T][k]["vs_gptq"]["dnll"], 1e-9)
                for k in cells if k.split("/")[0] in ("l8", "q25", "l32") and summ[T].get(k) and cells[k]["vs_gptq"]]
        q3 = [cells[k]["gap_closed"] for k in cells if k.startswith(("q4b", "q17b")) and cells[k]["gap_closed"] is not None]
        ok = no_loss and keep and min(keep) >= 0.9 and q3 and np.mean(q3) >= 0.5
        head.append([v, "✓" if no_loss else "✗", f"{min(keep):.2f}" if keep else "-", f"{np.mean(q3):.2f}" if q3 else "-",
                     "**ĐẠT**" if ok else ""])
    md += ["### Tiêu chí headline (không thua GPTQ ở ô nào · giữ ≥ 90% lợi tier trên Llama/Qwen2.5 · lấp ≥ 50% khoảng "
           "tier→oracle trên Qwen3)\n", md_table(["variant", "không thua", "min giữ lợi", "TB lấp khoảng Qwen3", ""], head)]
    res[key] = out


def flat(F, keys):
    return np.concatenate([np.asarray(F[k], np.float64).ravel() for k in keys])


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / math.sqrt((ra * ra).sum() * (rb * rb).sum()))


def fisher_drift(res, md):
    """D10: rank correlation of every estimator with the oracle Fisher, vs its gap closure"""
    rows, pts = [], []
    for m, c in FE_CELLS:
        for s in (0, 1, 2):
            fs = job_files(f"v16-fe-{m}-{c}-s{s}", "fisher_alt.pt")
            if not fs:
                continue
            A = pt(fs[0])
            if "oracle" not in A:
                continue
            keys = sorted(A["oracle"])
            o = flat(A["oracle"], keys)
            sub = np.random.default_rng(0).choice(len(o), min(len(o), 200000), replace=False)
            dj = job_files(f"v16-fe-{m}-{c}-s{s}", "fisher_diag.json")
            dg = json.load(open(dj[0])) if dj else {}
            r = {sp: spearman(o[sub], flat(F, keys)[sub]) for sp, F in A.items() if sp != "oracle"}
            rows.append([f"{NAMES.get(m, m)} {c} s{s}", f"{dg.get('main', {}).get('top1_mass', float('nan')):.3f}",
                         *[f"{r.get(sp, float('nan')):.3f}" for sp in FSRC if sp != "oracle"]])
            res.setdefault("drift", {})[f"{m}/{c}/s{s}"] = r
    md += ["## D10 — độ trôi Fisher: Spearman (hàng) của từng ước lượng với Fisher oracle\n",
           md_table(["job", "top-1% khối lượng (C4)", *[sp for sp in FSRC if sp != "oracle"]], rows) if rows else "pending\n"]


def gsm(res, md):
    rows = []
    for s in (0, 1, 2):
        base = rows_in(f"v15-rs-q4-c4-s{s}"); new = rows_in(f"v16-gsm-q4-s{s}")
        for t, r in list(base.items()) + list(new.items()):
            if "gsm8k" in r:
                rows.append([s, t, f"{100 * r['gsm8k']['acc']:.2f}", f"{r['ppl_wikitext2']:.3f}", f"{r['ppl_c4']:.3f}"])
    md += ["## D11 — Qwen3-4B instruct GSM8K: Hessian C4, Fisher theo nguồn (gptq/tier từ V15 rs-c4 cùng seed)\n",
           md_table(["seed", "tag", "GSM8K %", "PPL wt2", "PPL c4"], rows) if rows else "pending\n"]


def simple(res, md, title, pattern):
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, pattern))):
        jid = os.path.basename(d)
        for f in sorted(glob.glob(os.path.join(d, "**", "results.jsonl"), recursive=True)):
            sub = os.path.relpath(os.path.dirname(f), d)
            for line in open(f):
                r = json.loads(line)
                if "tag" not in r:
                    continue
                zs = r.get("zeroshot")
                zsm = (f"{100 * np.mean([v.get('acc_norm', v.get('acc', 0)) for v in zs.values()]):.2f}" if zs else "")
                rows.append([jid + ("" if sub == "." else f"/{sub}"), r["tag"], f"{r.get('bpw', 0):.4f}",
                             f"{r['ppl_wikitext2']:.3f}", f"{r['ppl_c4']:.3f}", zsm])
    md += [f"## {title}\n", md_table(["job", "tag", "bpw", "PPL wt2", "PPL c4", "zero-shot TB %"], rows) if rows else "pending\n"]


def additivity(res, md):
    """D15: across allocations of one job, does the Fisher x E proxy rank the measured PPL?"""
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "v1[56]-*", "**", "results.jsonl"), recursive=True)):
        rs = [json.loads(l) for l in open(f)]
        rs = [r for r in rs if r.get("pred_fisher_E") is not None and "_at_" in r.get("tag", "")]
        if len(rs) < 5:
            continue
        p = np.array([r["pred_fisher_E"] for r in rs]); y = np.log([r["ppl_wikitext2"] for r in rs])
        rows.append([os.path.relpath(os.path.dirname(f), RES), len(rs), f"{spearman(p, y):.2f}"])
    md += ["## D15 — tính cộng tính: Spearman(dự đoán Fisher×E, log PPL đo) giữa các phân bổ của cùng job\n",
           md_table(["job", "n phân bổ", "ρ"], rows) if rows else "pending\n"]


def main():
    res, md = {}, ["# RESULTS V16 — wave 2 (DIRECTIONS_V16.md)\n",
                   "_Sinh bởi `qlab/analyze_v16.py`. ΔNLL = alt − ref trên cửa sổ WikiText-2, âm = alt tốt hơn; seed gộp "
                   "theo cửa sổ (A33). 'khoảng đã lấp' = ΔNLL(variant − tier) / ΔNLL(oracle − tier)._\n"]
    fe_study(res, md)
    fe_study(res, md, "v16w3-agg", [T] + [f"tierF__{f}" for f in ("c4_seqnorm", "c4_mom", "c4_true_seqnorm",
                                                                  "wikitext2_seqnorm", "oracle")],
             "## D23 — gộp Fisher bền vững theo chuỗi (seqnorm, median-of-means), C4\n", "agg")
    fe_study(res, md, "v16w3-wtcal", [T, "gptq_noact"],
             "## D24 — công bằng: MỌI phương pháp calib WikiText-2 train (GPTQ act làm ref)\n", "wtcal")
    fisher_drift(res, md)
    gsm(res, md)
    simple(res, md, "D12 — zero-shot Qwen3-4B-Base W3g128", "v16-zs-*")
    simple(res, md, "D13 — tập bit ở W3", "v16-bs-*")
    simple(res, md, "D14 — quét tốc độ W2g64 + Δbpw", "v16-rate-*")
    simple(res, md, "D16/D17 — rotation / AWQ base trên Qwen3", "v16-[ra][ow][tq]-*")
    simple(res, md, "D18 — SliM-LLM trên Qwen3", "v16-slim-*")
    additivity(res, md)
    open(OUTMD, "w").write("\n".join(md))
    json.dump(res, open(OUTJS, "w"), indent=1, default=float)
    print("wrote", OUTMD)


if __name__ == "__main__":
    main()
