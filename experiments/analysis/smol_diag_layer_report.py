"""Summarise smol_diag_layer_<model>.json: per (layer, group) log-ratios of Fisher-weighted distortion."""
import json, sys, math, glob
for f in sorted(glob.glob("smol_diag_layer_*.json")):
    if "report" in f:
        continue
    d = json.load(open(f)); m = f.split("_")[-1][:-5]
    units = sorted({tuple(k.split("|")[:2]) for k in d}, key=lambda x: (int(x[0]), x[1]))
    tot = {}
    for u in units:
        g = lambda meth, b, gg: d.get(f"{u[0]}|{u[1]}|{meth}|b{b}|g{gg}")
        line = []
        for b in (2, 3):
            A128, A64, A32 = g("gptqA", b, 128), g("gptqA", b, 64), g("gptqA", b, 32)
            N128, N64, N32 = g("gptqN", b, 128), g("gptqN", b, 64), g("gptqN", b, 32)
            if None in (A128, A64, N128, N64):
                continue
            for k, v in (("A128", A128), ("A64", A64), ("A32", A32), ("N128", N128), ("N64", N64), ("N32", N32),
                         ("R128", g("rtn", b, 128)), ("R64", g("rtn", b, 64))):
                tot[(b, k)] = tot.get((b, k), 0) + v
            line.append(f"b{b}: gran(A128->N64)={math.log(A128 / N64):+.2f} gran(N128->N64)={math.log(N128 / N64):+.2f} "
                        f"gran(A128->A64)={math.log(A128 / A64):+.2f} act_pen@128=ln(A/N)={math.log(A128 / N128):+.2f} @64={math.log(A64 / N64):+.2f}")
        print(m, u[0], u[1][:14].ljust(14), " | ".join(line))
    for b in (2, 3):
        if (b, "A128") in tot:
            T = {k: v for (bb, k), v in tot.items() if bb == b}
            print(f"{m} SUM b{b}: ln(A128/N64)={math.log(T['A128'] / T['N64']):+.3f} ln(N128/N64)={math.log(T['N128'] / T['N64']):+.3f} "
                  f"ln(A128/A64)={math.log(T['A128'] / T['A64']):+.3f} ln(N64/N32)={math.log(T['N64'] / T['N32']):+.3f} "
                  f"act_pen128={math.log(T['A128'] / T['N128']):+.3f} act_pen64={math.log(T['A64'] / T['N64']):+.3f} "
                  f"RTN ln(R128/R64)={math.log(T['R128'] / T['R64']):+.3f} GPTQ-vs-RTN128 ln(R/N)={math.log(T['R128'] / T['N128']):+.3f}")
