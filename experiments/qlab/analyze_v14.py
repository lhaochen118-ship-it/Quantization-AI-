# analyze_v14.py — implements experiments/qlab_docs/PROTOCOL_V14.md (H-70B, H-70B-ZS, VAL-70B, H-2D, H-2D-b, H-SEED8B,
# H-SPEED, T1, S3 reuse anchors). Pure CPU post-processing of experiments/results/. Missing jobs -> "pending".
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import job_files, pt, md_table  # noqa: E402
from analyze_v11 import boot, holm, rows_of  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTMD = os.path.join(HERE, "..", "qlab_docs", "RESULTS_V14.md"); OUTJS = os.path.join(HERE, "..", "results_v14.json")
NAMES = {"q25": "Qwen2.5-3B", "l3b8": "Llama-3-8B", "l70": "Llama-3-70B"}
T = "tier_row_fisher_234"
CELLS2D = [("q25", "w2g64"), ("q25", "w3g128"), ("l3b8", "w2g64"), ("l3b8", "w3g128")]
TGS = (64, 128)
ZS_METRIC = {"arc_easy": "acc_norm", "arc_challenge": "acc_norm", "hellaswag": "acc_norm", "piqa": "acc_norm",
             "winogrande": "acc", "lambada_openai": "acc"}


def nll(r, m="wikitext2"):
    return np.asarray(pt(os.path.join(r["_dir"], f"nll_{r['tag']}.pt"))[m], np.float64)


def prov(jid, sub=None):
    fs = [f for f in job_files(jid, "provenance.json") if sub is None or f"/{sub}/" in f]
    fs = [f for f in fs if json.load(open(f)).get("calib_sha256")] or fs
    return json.load(open(fs[0])) if fs else None


def cmp(seed_rows, ref_tag, alt_tag, metric="wikitext2"):
    """per-window dNLL (alt - ref) averaged over seeds, windows resampled jointly (A33)."""
    d = np.mean([nll(r[alt_tag], metric) - nll(r[ref_tag], metric) for r in seed_rows], 0)
    m, se, lo, hi = boot(np.zeros_like(d), d)
    p = math.erfc(abs(m / se) / math.sqrt(2)) if se > 0 else 1.0
    avg = lambda t, k="ppl_wikitext2": float(np.mean([r[t][k] for r in seed_rows]))
    return {"ref": ref_tag, "alt": alt_tag, "dnll": m, "ci": [lo, hi], "p": p, "ppl_ref": avg(ref_tag), "ppl_alt": avg(alt_tag),
            "c4_ref": avg(ref_tag, "ppl_c4"), "c4_alt": avg(alt_tag, "ppl_c4"), "bpw_ref": avg(ref_tag, "bpw"),
            "bpw_alt": avg(alt_tag, "bpw"), "n_seeds": len(seed_rows)}


def adjust(cells):
    for c, a in zip(cells, holm([c["p"] for c in cells])):
        c["p_holm"] = a
    return cells


def sig(c, sign):
    return c["p_holm"] < .05 and (c["dnll"] < 0 if sign < 0 else c["dnll"] > 0)


def table(cells):
    return md_table(["model", "cell", "ref", "alt", "PPL wt2 ref → alt", "PPL c4 ref → alt", "ΔNLL [95% CI]", "p (Holm)",
                     "bpw alt / ref", "seeds"],
                    [[NAMES[c["model"]], c["cell"], c["ref"], c["alt"], f"{c['ppl_ref']:.3f} → {c['ppl_alt']:.3f}",
                      f"{c['c4_ref']:.3f} → {c['c4_alt']:.3f}", f"{c['dnll']:+.4f} [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}]",
                      f"{c['p_holm']:.2g}", f"{c['bpw_alt']:.4f} / {c['bpw_ref']:.4f}", c["n_seeds"]] for c in cells])


def verdict(holds, complete):
    return "HOLDS" if holds and complete else ("not met" if complete else "pending")


# ---------------- 2-D block: seed rows = V13 rows (slim, gptq, tier) + V14 rows (anchor gptq, tier_slim) ----------
def v14_2d_jid(short, cell, s):
    return f"v14-q25-2d-s{s}" if short == "q25" else f"v14-l3b8-2d-{cell}-s{s}"


def seed_rows_2d(short, cell):
    out, anchors = [], []
    for s in (0, 1, 2):
        v14 = {t: r for t, r in rows_of([v14_2d_jid(short, cell, s)]).items() if t.endswith(cell) or f"_at_{cell}" in t}
        if not v14:
            return None, anchors
        reuse = short == "q25" or s == 0
        if reuse:
            v13j = f"v13-{short}-{cell}-slim-s{s}"
            v13 = rows_of([v13j])
            g = f"gptq_{cell}"
            ok = g in v13 and g in v14 and np.array_equal(nll(v13[g]), nll(v14[g])) and \
                np.array_equal(nll(v13[g], "c4"), nll(v14[g], "c4"))
            p13, p14 = prov(v13j), prov(v14_2d_jid(short, cell, s), cell if short == "q25" else None)
            ok = ok and p13 and p14 and p13.get("calib_sha256") == p14.get("calib_sha256") and \
                p13.get("eval_sha256") == p14.get("eval_sha256")
            anchors.append({"model": short, "cell": cell, "seed": s, "identical": bool(ok)})
            rows = {**v13, **{t: r for t, r in v14.items() if t.startswith("tier_slim")}}
        else:
            rows = v14
        out.append(rows)
    return out, anchors


def h2d(res, md):
    cells, cells_b, seed8, anchors, missing = [], [], [], [], []
    for short, cell in CELLS2D:
        rows, an = seed_rows_2d(short, cell)
        anchors += an
        tags = [f"tier_slim_tg{tg}_at_{cell}" for tg in TGS]
        if rows is not None:     # a tier group size whose fixed cost exceeds the budget is skipped in-job ("infeasible
            ok_t = [t for t in tags if all(t in r for r in rows)]       # budget"); the cell is decided by the others
            dropped = [t for t in tags if t not in ok_t]
            if dropped:
                res.setdefault("tg_infeasible", []).append({"model": short, "cell": cell, "dropped": dropped})
            tags = ok_t
        if rows is None or not tags or not all(all(t in r for t in tags + [f"slim_{cell}", f"gptq_{cell}", f"{T}_at_{cell}"]) for r in rows):
            missing.append(f"{short}-{cell}"); continue
        for t in tags:
            c = cmp(rows, f"slim_{cell}", t); c.update(model=short, cell=cell); cells.append(c)
        best = min(tags, key=lambda t: cmp(rows, f"slim_{cell}", t)["dnll"])
        c = cmp(rows, f"{T}_at_{cell}", best); c.update(model=short, cell=cell); cells_b.append(c)
        if short == "l3b8":
            c = cmp(rows, f"gptq_{cell}", f"{T}_at_{cell}"); c.update(model=short, cell=cell); seed8.append(c)
    bad_anchor = [a for a in anchors if not a["identical"]]
    adjust(cells); adjust(cells_b); adjust(seed8)
    per_cell = {}
    for c in cells:
        k = (c["model"], c["cell"]); per_cell.setdefault(k, []).append(c)
    wins = sum(any(sig(c, -1) for c in v) and not any(sig(c, 1) for c in v) for v in per_cell.values())
    losses = sum(any(sig(c, 1) for c in v) for v in per_cell.values())
    complete = not missing and not bad_anchor
    res["S3-anchors"] = anchors
    res["H-2D"] = {"cells": cells, "wins": wins, "losses": losses, "missing": missing, "holds": wins >= 3 and losses == 0,
                   "complete": complete}
    res["H-2D-b"] = {"cells": cells_b, "wins": sum(sig(c, -1) for c in cells_b), "losses": sum(sig(c, 1) for c in cells_b)}
    res["H-SEED8B"] = {"cells": seed8, "holds": len(seed8) == 2 and all(sig(c, -1) for c in seed8)}
    md.append("\n## S3 reuse anchors (V14 gptq per-window NLL, calibration and eval sha256 vs V13)\n")
    md.append(md_table(["model", "cell", "seed", "identical"], [[NAMES[a["model"]], a["cell"], a["seed"], a["identical"]]
                                                                 for a in anchors]) if anchors else "_pending_")
    if bad_anchor:
        md.append(f"\n**Anchor mismatch in {bad_anchor}: these cells must be rerun in full (protocol B).**\n")
    md.append(f"\n## H-2D — tier_slim vs SliM-LLM (Holm over {len(cells)})\n")
    md.append(table(cells) if cells else "_pending_")
    md.append(f"\n**H-2D: {wins}/4 cells won, {losses} lost → {verdict(res['H-2D']['holds'], complete)}**\n")
    if res.get("tg_infeasible"):
        md.append(f"\n_Tier group sizes skipped in-job as infeasible at the byte budget (cell decided by the rest): "
                  f"{res['tg_infeasible']}_\n")
    md.append("\n## H-2D-b — tier_slim (better tg) vs tier (GPTQ)\n")
    md.append(table(cells_b) if cells_b else "_pending_")
    md.append("\n## H-SEED8B — Llama-3-8B tier vs GPTQ, seeds 0–2 pooled\n")
    md.append(table(seed8) if seed8 else "_pending_")
    md.append(f"\n**H-SEED8B: {verdict(res['H-SEED8B']['holds'], len(seed8) == 2)}**\n")


# ---------------- 70B ----------------
def zs_cmp(dref, dalt, B=10000, seed=0):
    """mean accuracy over tasks (alt - ref), items resampled within each task."""
    rng = np.random.default_rng(seed)
    diffs, boots = [], []
    for task, met in ZS_METRIC.items():
        key = "correct_norm" if met == "acc_norm" else "correct"
        if task not in dref or key not in dref[task]:
            continue
        a, b = np.asarray(dref[task][key], float), np.asarray(dalt[task][key], float)
        d = b - a
        diffs.append(d.mean()); boots.append(d[rng.integers(0, len(d), size=(B, len(d)))].mean(1))
    if not diffs:
        return None
    m, bs = float(np.mean(diffs)) * 100, np.mean(boots, 0) * 100
    return {"d_acc_pt": m, "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "n_tasks": len(diffs)}


def h70(res, md):
    rows = rows_of(["v14-l70-b", "v14-l70-g", "v14-l70-a", "v14-l70-a2", "v14-l70-r"])
    c3 = "w3g128"
    pairs = [(f"gptq_{c3}", f"{T}_at_{c3}"), (f"awq_rtn_{c3}_awq", f"{T}_rtnq_at_{c3}_awq"),
             (f"gptq_{c3}_awq", f"{T}_at_{c3}_awq"), (f"gptq_{c3}_rot", f"{T}_at_{c3}_rot")]
    cells, missing = [], []
    for ref, alt in pairs:
        if ref in rows and alt in rows:
            c = cmp([rows], ref, alt); c.update(model="l70", cell=c3); cells.append(c)
        else:
            missing.append(alt)
    adjust(cells)
    w = sum(sig(c, -1) for c in cells); l = sum(sig(c, 1) for c in cells)
    res["H-70B"] = {"cells": cells, "wins": w, "losses": l, "missing": missing, "holds": w >= 3 and l == 0}
    md.append("\n## H-70B — Llama-3-70B W3g128 (Holm over 4)\n")
    md.append(table(cells) if cells else "_pending_")
    md.append(f"\n**H-70B: {w} wins, {l} losses → {verdict(res['H-70B']['holds'], not missing)}**\n")
    # zero-shot
    zs = None
    g, t = f"gptq_{c3}", f"{T}_at_{c3}"
    if g in rows and t in rows:
        zf = lambda tag: os.path.join(rows[tag]["_dir"], f"zs_{tag}.pt")
        if os.path.exists(zf(g)) and os.path.exists(zf(t)):
            zs = zs_cmp(pt(zf(g)), pt(zf(t)))
    res["H-70B-ZS"] = {"cmp": zs, "non_inferior": bool(zs and zs["ci"][0] > -0.5)}
    md.append("\n## H-70B-ZS — mean zero-shot accuracy, tier − GPTQ (pt, items resampled per task)\n")
    md.append(f"{zs['d_acc_pt']:+.2f} pt [{zs['ci'][0]:+.2f}, {zs['ci'][1]:+.2f}] over {zs['n_tasks']} tasks → non-inferior: "
              f"{res['H-70B-ZS']['non_inferior']}\n" if zs else "_pending_\n")
    zrows = [[tag, *[f"{rows[tag]['zeroshot'][k][ZS_METRIC[k]]:.4f}" if k in rows[tag].get('zeroshot', {}) else "" for k in ZS_METRIC]]
             for tag in ("bf16", g, t) if tag in rows and rows[tag].get("zeroshot")]
    if zrows:
        md.append(md_table(["config", *ZS_METRIC], zrows))
    # VAL
    val = []
    for tag, lo, hi, pub in (("bf16", 2.80, 2.95, 2.9), (g, 0, 6.5, 5.2), (f"awq_rtn_{c3}_awq", 0, 6.0, 4.8)):
        if tag in rows:
            x = rows[tag]["ppl_wikitext2"]; val.append([tag, pub, f"{x:.3f}", f"[{lo}, {hi}]", "yes" if lo <= x <= hi else "**no**"])
    res["VAL-70B"] = val
    md.append("\n## VAL-70B (Huang et al. 2024, arXiv:2404.14047v1 Table 2; ours C4 calibration)\n")
    md.append(md_table(["config", "published wt2", "ours", "allowed", "ok"], val) if val else "_pending_")
    # Fisher consistency (reported)
    fc = {}
    try:
        import torch
        F = {j: torch.load(job_files(j, "dr_curves.pt")[0])["F"] for j in ("v14-l70-g", "v14-l70-a", "v14-l70-r")
             if job_files(j, "dr_curves.pt")}
        if "v14-l70-g" in F:
            for j in ("v14-l70-a", "v14-l70-r"):
                if j in F:
                    keys = [k for k in F[j] if k.split("|")[1] in ("self_attn.q_proj", "self_attn.k_proj", "mlp.gate_proj")]
                    rel = [float(((F[j][k] - F["v14-l70-g"][k]).abs().sum() / F["v14-l70-g"][k].abs().sum())) for k in keys]
                    fc[j] = {"n": len(rel), "median_rel_l1": float(np.median(rel)), "max_rel_l1": float(np.max(rel))}
    except Exception as e:                       # reported, never fatal
        fc["error"] = repr(e)
    res["fisher_consistency_70b"] = fc
    md.append("\n## 70B Fisher consistency (q/k/gate rows, whose outputs AWQ and rotation leave unchanged)\n")
    md.append(f"```\n{json.dumps(fc, indent=1)}\n```\n" if fc else "_pending_\n")


def speed_t1(res, md):
    sp = {}
    rows = []
    for j, when in (("v14-gate-dry70b", "pre-registered (gate, before lock)"), ("v14-bench-rtx", "pre-registered (gate, before lock)"),
                    ("v14-bench-l4", "pre-registered (gate, before lock)"),
                    ("v14-postlock-speed-rtx", "post-lock kernel iteration (deviation)"),
                    ("v14-postlock-speed-l4", "post-lock kernel iteration (deviation)")):
        fs = job_files(j, "bench_v14.json")
        if not fs:
            continue
        h = json.load(open(fs[0])).get("hspeed") or {}
        sp[j] = h
        for cell, v in (h.get("primary") or {}).items():
            rows.append([when, h.get("gpu", "?"), cell, f"{v['tier_ms']:.4f}", f"{v['uniform_best_ms']:.4f}",
                         f"{v['ratio']:.3f}", "pass" if v["pass"] else "FAIL"])
    res["H-SPEED"] = sp
    md.append("\n## H-SPEED — tier_dispatch / best uniform (layer time) at M = 1, criterion ratio ≤ 1.05\n")
    md.append(md_table(["run", "GPU", "cell", "tier ms", "best uniform ms", "ratio", ""], rows) if rows else "_pending_\n")
    if rows:
        md.append("\n_Post-lock runs: wider autotune space + layer-level config choice applied equally to uniform and tier "
                  "(uniform became ~20 % faster); low-plane-in-row-order kernel. Report both; the pre-registered test is "
                  "the gate run._\n")
    t1 = job_files("v14-l3b8-2d-w3g128-s1", "t1_check.json")
    if t1:
        d = json.load(open(t1[0]))
        res["T1"] = {k: d[k] for k in ("spearman_rho", "cross_row_share_median", "pass_rho", "pass_share", "n_windows")}
    md.append("\n## T1 — measured ΔL vs ½ Σ f_r E_r (Llama-3-8B seed 1, RTN one matrix at a time)\n")
    md.append(f"```\n{json.dumps(res.get('T1'), indent=1)}\n```\n" if t1 else "_pending_\n")


def main():
    res = {}
    md = ["# RESULTS V14 — Llama-3-70B, 2-D allocation (tier × SliM), kernel parity, theory checks\n",
          "_Generated by `qlab/analyze_v14.py` following `PROTOCOL_V14.md`. ΔNLL = alt − ref on WikiText2 windows; negative "
          "= alt better. Multi-seed cells pool per-window ΔNLL over seeds (windows resampled jointly)._\n"]
    h70(res, md)
    h2d(res, md)
    speed_t1(res, md)
    json.dump(res, open(OUTJS, "w"), indent=1, default=float)
    open(OUTMD, "w").write("\n".join(md) + "\n")
    print("wrote", OUTMD, {k: (v.get("holds") if isinstance(v, dict) else len(v)) for k, v in res.items()})


if __name__ == "__main__":
    main()
