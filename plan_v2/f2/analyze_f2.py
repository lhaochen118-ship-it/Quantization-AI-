"""F2/A2 analysis: does the quality ranking flip when the x-axis is serialized bytes instead of nominal bits?
Operationalisation FIXED BEFORE SEEING RESULTS (D-V2-15):
- Reference frontier R(x) on each axis (linear-bpw, whole-bpw) = piecewise-linear interpolation of log PPL over the GGUF
  k/i-quant ladder (Q2_K, IQ2_M, Q3_K_M, IQ4_XS, Q4_K_S, Q4_K_M), linear extrapolation outside its range.
- Byte-matched excess e_X = log PPL_X - R(bpw_X)  (lower = better per serialized byte).
- FLIP on an axis: pair (A, B) with the SAME nominal bits, A better nominally (PPL_A < PPL_B), but
  e_B < e_A - log(1.01), i.e. byte-matched, B beats A by >= 1% PPL. Reported for wiki and c4 separately;
  a flip counts only if it holds on BOTH datasets (robustness). G-A: >= 1 flip on either axis.
Usage: python3 analyze_f2.py <f2_results.jsonl> <f1_results.csv> <out.md>"""
import csv, json, math, sys
from itertools import combinations

NAME2LABEL = {
    "bf16": "BF16 reference (unsloth mirror)", "gptq-hq": "GPTQ int4 (hugging-quants)", "gptq-mc": "GPTQ 4bit (ModelCloud)",
    "awq-hq": "AWQ int4 (hugging-quants)", "autoround-4b": "AutoRound gptq 4bit sym", "autoround-2b": "AutoRound gptq 2bit",
    "nvfp4-nv": "NVFP4 (nvidia)", "nvfp4-rh": "NVFP4 (RedHatAI)", "mxfp4-fpq": "FPQuant GPTQ MXFP4 (ISTA)",
    "bnb-nf4": "bnb nf4 (unsloth)", "bnb-dyn": "unsloth dynamic bnb 4bit", "hqq-g64": "HQQ 4bit gs64 (dropbox)",
    "aqlm-2x8": "AQLM-PV 2bit 2x8", "aqlm-1x16": "AQLM-PV 2bit 1x16",
    **{f"gguf-{q}": f"GGUF {q}" for q in ("Q4_K_M", "Q4_K_S", "IQ4_XS", "Q3_K_M", "IQ2_M", "Q2_K")}}
LADDER = [f"gguf-{q}" for q in ("Q2_K", "IQ2_M", "Q3_K_M", "IQ4_XS", "Q4_K_S", "Q4_K_M")]
NPARAM = 8030261248


def interp(xs, ys, x):
    pts = sorted(zip(xs, ys))
    if x <= pts[0][0]: (x0, y0), (x1, y1) = pts[0], pts[1]
    elif x >= pts[-1][0]: (x0, y0), (x1, y1) = pts[-2], pts[-1]
    else:
        i = next(i for i in range(1, len(pts)) if pts[i][0] >= x); (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else y0


def main(res_p, f1_p, out_p):
    f1 = {r["label"]: r for r in csv.DictReader(open(f1_p))}
    R = {}
    for l in open(res_p):
        r = json.loads(l)
        if "error" in r or r["name"] not in NAME2LABEL: continue
        a = f1[NAME2LABEL[r["name"]]]
        R[r["name"]] = dict(nominal=float(a["declared_bits"]), lin=float(a["serialized_linear_bpw"]),
                            whole=float(a["all_tensor_bytes"]) * 8 / NPARAM,
                            wiki=r["wiki"]["ppl"], c4=r["c4"]["ppl"], kl=r["c4"].get("kl"), top1=r["c4"].get("top1"))
    errs = [json.loads(l) for l in open(res_p) if "error" in json.loads(l)]
    lines = ["# F2 results — byte-exact Pareto (Llama-3.1-8B-Instruct)", "",
             "| name | nominal | linear bpw | whole bpw | PPL wiki | PPL c4 | KL c4 | top-1 c4 |", "|---|---|---|---|---|---|---|---|"]
    for n, x in sorted(R.items(), key=lambda kv: (kv[1]["nominal"], kv[1]["lin"])):
        kl = "" if x["kl"] is None else f"{x['kl']:.4f}"
        t1 = "" if x["top1"] is None else f"{x['top1']:.4f}"
        lines.append(f"| {n} | {x['nominal']:g} | {x['lin']:.3f} | {x['whole']:.3f} | {x['wiki']:.3f} | {x['c4']:.3f} | {kl} | {t1} |")
    if errs: lines += ["", "Errors: " + "; ".join(f"{e['name']}: {e['error'][:120]}" for e in errs)]
    ladder = [n for n in LADDER if n in R]
    flips = []
    if len(ladder) >= 2:
        for axis in ("lin", "whole"):
            ex = {}
            for ds in ("wiki", "c4"):
                xs = [R[n][axis] for n in ladder]; ys = [math.log(R[n][ds]) for n in ladder]
                ex[ds] = {n: math.log(x[ds]) - interp(xs, ys, x[axis]) for n, x in R.items() if n != "bf16"}
            for a, b in combinations([n for n in R if n != "bf16"], 2):
                if R[a]["nominal"] != R[b]["nominal"]: continue
                ok = True; win = None
                for ds in ("wiki", "c4"):
                    A, B = (a, b) if R[a][ds] < R[b][ds] else (b, a)
                    w = (A, B) if ex[ds][B] < ex[ds][A] - math.log(1.01) else None
                    win = w if win is None else win
                    ok = ok and w is not None and w == win
                if ok:
                    flips.append((axis, win[0], win[1], {ds: round(100 * (math.exp(ex[ds][win[0]] - ex[ds][win[1]]) - 1), 2) for ds in ("wiki", "c4")}))
    lines += ["", f"## Flips (preregistered definition, both datasets): {len(flips)}", ""]
    lines += [f"- {ax}: nominal winner **{A}** loses byte-matched to **{B}** by {d}% PPL" for ax, A, B, d in flips] or ["- none"]
    lines += ["", f"G-A: {'PASS' if flips else 'FAIL'}"]
    open(out_p, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-4:]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
