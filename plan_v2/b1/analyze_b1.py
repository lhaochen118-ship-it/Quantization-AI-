"""B1 analysis vs preregistered G-B1: dither beats RTN beyond seed noise (PPL, mean of 3 seeds < RTN - 2*std) on >= 2/3
models for the 2-bit V config, AND Spearman(per-layer gain, per-layer V rho_eff at 2 bits from B0) >= 0.5 (pooled over models
with >= 5 attention layers; also per model). Usage: python3 analyze_b1.py > B1_REPORT.md"""
import json, math, statistics as st
M = [("Qwen3-1.7B", "qwen3-17b"), ("Llama-3.2-3B", "llama32-3b"), ("Qwen3.5-4B", "qwen35-4b")]
def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0] * len(x)
    for k, i in enumerate(o): r[i] = k
    return r
def spearman(a, b):
    ra, rb = rank(a), rank(b); n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
print("# B1 — PPL with simulated KV quantization (KIVI layout), RTN vs position-seeded dither\n")
print("PPL; dither = mean ± std over 3 seeds. ctx 2048, 128 windows each of WikiText-2 test and C4-val. Δ = dither − RTN.\n")
print("| model | config | dataset | fp | RTN | dither | Δ | Δ/σ |\n|---|---|---|---|---|---|---|---|")
wins, allg, allr = {}, [], []
for name, d in M:
    r = json.load(open(f"{name}.json".replace(name, f"b1_{name}")))
    C = r["configs"]
    for tag in ("K16V2", "K2V2", "K4V2", "K3V3", "K2V16"):
        for ds in ("wiki", "c4"):
            fp = math.exp(C["fp|none"][ds]); rt = math.exp(C[f"{tag}|rtn"][ds])
            dd = [math.exp(C[f"{tag}|d{s}"][ds]) for s in range(3)]; m, s = st.mean(dd), st.stdev(dd)
            print(f"| {name} | {tag} | {ds} | {fp:.3f} | {rt:.3f} | {m:.3f} ± {s:.3f} | {m-rt:+.3f} | {(m-rt)/max(s,1e-9):+.1f} |")
            if tag == "K16V2": wins.setdefault(name, []).append(m < rt - 2 * s)
    acc = json.load(open(f"../b0/{d}/b0_acc.json"))["acc"]
    rho = {}
    for k, a in acc.items():
        li, h, bits, meth = k.split("|")
        if bits == "2" and meth == "rtn":
            x = rho.setdefault(int(li), [0, 0]); x[0] += a[0]; x[1] += a[1]
    P = r["per_layer"]; L = sorted(int(k.split("|")[0]) for k in P if k.endswith("|rtn"))
    g = [P[f"{l}|rtn"] - P[f"{l}|d0"] for l in L]; rr = [rho[l][0] / rho[l][1] for l in L]
    wins[name + "_sp"] = spearman(g, rr) if len(L) >= 5 else None
    allg += g; allr += rr
print("\n## Gate G-B1\n")
for name, _ in M:
    print(f"- {name}: K16V2 dither beats RTN beyond 2σ on wiki/c4 = {wins[name]}; per-layer Spearman(gain, ρ_eff) = {wins[name+'_sp'] if wins[name+'_sp'] is None else round(wins[name+'_sp'], 3)}")
sp = spearman(allg, allr)
n_win = sum(all(wins[n]) for n, _ in M)
print(f"- pooled Spearman over all attention layers = {sp:.3f} (n = {len(allg)})")
print(f"- models where dither wins on BOTH datasets: {n_win}/3")
print(f"\n**G-B1: {'PASS' if n_win >= 2 and sp >= 0.5 else 'FAIL'}**")
