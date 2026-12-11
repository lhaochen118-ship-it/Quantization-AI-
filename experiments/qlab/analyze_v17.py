# analyze_v17.py — V17 wave 1 (PROTOCOL_V17_W1.md): E01 parity gate, E03 beta family on the A/B split,
# H-E02 (Delta_dec vs ESS / top-1% row mass), predictions P1-P4. Output: qlab_docs/RESULTS_V17.md + results_v17.json.
# CPU only. Never edit RESULTS_V17.md by hand: rerun this script.
import json, os, glob, math, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, os.path.join(HERE, "..", "analysis", "v17"))
from v17lib import paired_cluster_boot, holm  # noqa: E402

CL = 8                                   # bootstrap cluster = 8 contiguous C4-val windows (protocol §3)
A, B = slice(0, 128), slice(128, 256)   # Llama-3 tokenizer gives only 252 C4 windows: B = [128, n) (QL-A66)
EST = ["tier_row_fisher_234", "tierF__c4_multi__b25", "tierF__c4_multi__b50", "tierF__c4_multi__b75",
       "tierF__c4_multi__b100", "tierF__c4_multi__mom8"]
NAME = {"tier_row_fisher_234": "b0(tier)", "tierF__c4_multi__b25": "b25", "tierF__c4_multi__b50": "b50",
        "tierF__c4_multi__b75": "b75", "tierF__c4_multi__b100": "b100(seqnorm)", "tierF__c4_multi__mom8": "mom8"}
V16_TWIN = {"q4b-w3g128": "v16w3-agg-q4b-w3g128", "l8-w3g128": "v16w3-agg-l8-w3g128", "q4b-w2g64": "v16w3-agg-q4b-w2g64",
            "q25-w3g128": "v16w3-agg-q25-w3g128", "q17b-w3g128": "v16w3-agg-q17b-w3g128", "l8-w2g64": "v16w4-conf-l8-w2g64",
            "q25-w2g64": "v16w4-conf-q25-w2g64"}


def _find(d, name):
    """T4 x2 jobs split the variants over two GPUs: files live in d/w0, d/w1 (QL-A64/A67)."""
    for sub in ("", "w0", "w1"):
        p = os.path.join(d, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(d, name)


def rows_of(d):
    out = {}
    for p in [q for q in (os.path.join(d, "results.jsonl"), os.path.join(d, "w0", "results.jsonl"),
                          os.path.join(d, "w1", "results.jsonl")) if os.path.exists(q)]:
        for l in open(p):
            r = json.loads(l); t = r["tag"].split("_at_")[0]
            if t.startswith("gptq_w") and "noact" not in t:          # gptq_w3g128 -> gptq
                t = "gptq"
            out[t] = r
    return out


def nll(d, tag):
    f = (glob.glob(os.path.join(d, f"nll_{tag}_at_*.pt")) + glob.glob(os.path.join(d, "w[01]", f"nll_{tag}_at_*.pt"))
         if tag != "gptq" else [p for p in glob.glob(os.path.join(d, "nll_gptq_w*.pt")) +
                                glob.glob(os.path.join(d, "w[01]", "nll_gptq_w*.pt")) if "noact" not in p])
    if not f:
        return None
    x = torch.load(f[0], map_location="cpu")
    return np.asarray(x["c4"], dtype=np.float64)


def e01(jobs):
    out = []
    for jd in jobs:
        cid = "-".join(os.path.basename(jd).split("-")[2:])          # q4b-w3g128-s0
        cell, seed = cid.rsplit("-", 1)
        tw = V16_TWIN.get(cell)
        if not tw:
            continue
        td = os.path.join(RES, f"{tw}-{seed}")
        r17, r16 = rows_of(jd), rows_of(td)
        for t in ("gptq", "tier_row_fisher_234"):
            if t in r17 and t in r16:
                for m in ("ppl_wikitext2", "ppl_c4"):
                    rel = r17[t][m] / r16[t][m] - 1
                    out.append({"cell": cid, "tag": t, "metric": m, "v17": r17[t][m], "v16": r16[t][m], "rel": rel,
                                "pass": abs(rel) <= 0.005})
        for a, b in (("tier_row_fisher_234", "tier_row_fisher_234"), ("tierF__c4_multi__b100", "tierF__c4_seqnorm")):
            fa, fb = _find(jd, f"alloc_{a}.pt"), _find(td, f"alloc_{b}.pt")
            if os.path.exists(fa) and os.path.exists(fb):
                x, y = torch.load(fa), torch.load(fb)
                diff = sum(int((x[k] != y[k]).sum()) for k in x); n = sum(x[k].numel() for k in x)
                out.append({"cell": cid, "tag": f"plan {a} vs V16 {b}", "metric": "rows_differ", "v17": diff, "v16": n,
                            "rel": diff / n, "pass": diff / n < (1e-12 if a == b else 1e-3)})
    return out


def e03(jobs):
    res = {}
    for jd in jobs:
        _p = os.path.basename(jd).split("-")
        cid = "-".join(_p[2:]) if _p[1] in ("t", "w2") else "-".join(_p[1:])   # W3 far/h jobs: keep the prefix
        r = rows_of(jd)
        L = {t: nll(jd, t) for t in EST + ["gptq"]}
        L = {t: v for t, v in L.items() if v is not None and len(v) >= 192}
        n_w = min((len(v) for v in L.values()), default=0)
        L = {t: np.asarray(v[:n_w]) for t, v in L.items()}
        if "tier_row_fisher_234" not in L or "tierF__c4_multi__b100" not in L:
            continue
        cl = np.arange(n_w) // CL
        meanA = {t: float(v[A].mean()) for t, v in L.items()}
        cand = [t for t in EST if t in L] + (["gptq"] if "gptq" in L else [])
        pick = min(cand, key=lambda t: meanA[t])                     # locked selection on A
        tier, seq = L["tier_row_fisher_234"], L["tierF__c4_multi__b100"]
        o = {"n_windows": n_w, "pick_on_A": NAME.get(pick, pick), "B_nats": {NAME.get(t, t): float(v[B].mean()) for t, v in L.items()},
             "A_nats": {NAME.get(t, t): meanA[t] for t in L}}
        for t in L:
            m, ci, p = paired_cluster_boot(L[t][B] - tier[B], cl[B])
            o.setdefault("B_vs_tier", {})[NAME.get(t, t)] = {"mean": m, "ci": ci, "p_le0": p}
        gs = float((seq[B] - tier[B]).mean()); gp = float((L[pick][B] - tier[B]).mean())
        o["seqnorm_minus_tier_B"] = gs; o["pick_minus_tier_B"] = gp
        # E03 gates: W2 L8 regain >=80% of seqnorm's loss vs tier; W3 Q4B keep >=90% of seqnorm's gain
        if gs > 0:
            o["regain_of_seqnorm_loss"] = (gs - (gp - 0.0)) / gs if gs else None
        elif gs < 0:
            o["kept_of_seqnorm_gain"] = gp / gs
        jr = {t: r[t].get("pred_fisher_E") for t in EST if t in r}
        if jr.get("tier_row_fisher_234") and jr.get("tierF__c4_multi__b100"):
            o["delta_dec"] = jr["tierF__c4_multi__b100"] / jr["tier_row_fisher_234"]
        fd = _find(jd, "fisher_sequence_diag.json")
        if os.path.exists(fd):
            o["telemetry"] = json.load(open(fd)).get("c4_multi", {}).get("summary")
        res[cid] = o
    return res


def main():
    jobs = sorted(d for d in glob.glob(os.path.join(RES, "v17-*")) if os.path.isdir(d))
    E1 = e01(jobs); E3 = e03(jobs)
    json.dump({"e01": E1, "e03": E3}, open(os.path.join(HERE, "..", "results_v17.json"), "w"), indent=1)
    L = ["# RESULTS V17 — wave 1 (tự sinh bởi `analyze_v17.py`; không sửa tay)", "",
         f"Job có kết quả: {len(jobs)}. Protocol: `PROTOCOL_V17_W1.md`. A = C4-val windows [0,128), B = [128,256); "
         "bootstrap cụm 8 window, B=10000, p một phía có +1.", "", "## E01 — parity với V16", "",
         "| ô | tag | metric | V17 | V16 | lệch | đạt |", "|---|---|---|---|---|---|---|"]
    for e in E1:
        L.append(f"| {e['cell']} | {e['tag']} | {e['metric']} | {e['v17']:.4f} | {e['v16']:.4f} | {e['rel']:+.2e} | "
                 f"{'✓' if e['pass'] else '✗'} |")
    gate = all(e["pass"] for e in E1) if E1 else None
    L += ["", f"**Gate E01: {'ĐẠT' if gate else ('TRƯỢT' if gate is False else 'chưa có dữ liệu')}.** "
          "Kết quả E02/E03 bên dưới chỉ hợp lệ khi gate đạt.", "", "## E03 — họ β, chọn trên A, báo trên B", "",
          "| ô | chọn trên A | Δ_dec | seqnorm−tier (B) | chọn−tier (B) | gate | ESS | top1 T |", "|---|---|---|---|---|---|---|---|"]
    for c, o in sorted(E3.items()):
        g = (f"regain {o['regain_of_seqnorm_loss']:.2f}" if "regain_of_seqnorm_loss" in o else
             f"keep {o['kept_of_seqnorm_gain']:.2f}" if "kept_of_seqnorm_gain" in o else "-")
        t = o.get("telemetry") or {}
        L.append(f"| {c} | {o['pick_on_A']} | {o.get('delta_dec', float('nan')):.2f} | {o['seqnorm_minus_tier_B']:+.4f} | "
                 f"{o['pick_minus_tier_B']:+.4f} | {g} | {t.get('ESS', float('nan')):.1f} | {t.get('top1_mass', float('nan')):.3f} |")
    L += ["", "### Chi tiết B so với tier (mean nats, CI95, p[mean ≤ 0])", ""]
    for c, o in sorted(E3.items()):
        L.append(f"- **{c}:** " + "; ".join(f"{k} {v['mean']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] p={v['p_le0']:.4f}"
                                          for k, v in o["B_vs_tier"].items()))
    open(os.path.join(HERE, "..", "qlab_docs", "RESULTS_V17.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
