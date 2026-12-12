"""E02/E04 analysis: ratio vs identity (sum of per-layer MSE) per method and eval set, with bootstrap over (run, layer).
Usage: python analyze_e24.py <result dirs...>   [env BITS=4 MODE=static]"""
import sys, os, glob, json, random

BITS, MODE = int(os.environ.get("BITS", 4)), os.environ.get("MODE", "static")
EXCL = {int(x) for x in os.environ.get("EXCL_LAYERS", "").split()}   # E05d protocol: layers kept FP (post-hoc, D-176-22)
recs = []
for i, d in enumerate(sys.argv[1:]):
    f = glob.glob(f"{d}/**/e24_records.json", recursive=True)
    if f:
        recs += [dict(r, run=i) for r in json.load(open(f[0])) if r["bits"] == BITS and r["mode"] == MODE and r["layer"] not in EXCL]
cells = {}      # (pkg, set, method) -> {(run, layer): mse}
for r in recs:
    cells.setdefault((r["pkg"], r["set"], r["method"]), {})[(r["run"], r["layer"])] = r["mse"]


def ratio(pkg, st, m, keys):
    a, b = cells[(pkg, st, m)], cells[(pkg, st, "identity")]
    return sum(a[k] for k in keys) / sum(b[k] for k in keys)


rng = random.Random(0)
for pkg in ("E02", "E04"):
    sets = sorted({k[1] for k in cells if k[0] == pkg})
    meths = sorted({k[2] for k in cells if k[0] == pkg})
    keys = sorted(cells[(pkg, sets[0], "identity")])
    boots = [[rng.choice(keys) for _ in keys] for _ in range(1000)]
    print(f"== {pkg} bits={BITS} {MODE} units={len(keys)}  ratio vs identity [95% CI]")
    print("method".ljust(14) + "".join(s.rjust(24) for s in sets))
    for m in meths:
        row = m.ljust(14)
        for s in sets:
            v = ratio(pkg, s, m, keys)
            bs = sorted(ratio(pkg, s, m, b) for b in boots)
            row += f"{v:8.3f} [{bs[25]:.3f},{bs[974]:.3f}]".rjust(24)
        print(row)
    if pkg == "E04":    # worst eval domain per bootstrap
        ev = [s for s in ("iid", "math", "code") if s in sets]
        print("worst-domain ratio:", {m: round(max(ratio(pkg, s, m, keys) for s in ev), 3) for m in meths})
    if pkg == "E02":    # solver vs strongest control (best control on fit, judged on iid)
        ctrl = [m for m in meths if not m.startswith("grid")]
        best = min(ctrl, key=lambda m: ratio(pkg, "fit", m, keys) if m != "identity" else 9)
        for sol in ("grid257", "grid257_s"):
            bs = sorted(ratio(pkg, "iid", sol, b) / ratio(pkg, "iid", best, b) for b in boots)
            print(f"{sol} / strongest control ({best}) on iid: {ratio(pkg, 'iid', sol, keys) / ratio(pkg, 'iid', best, keys):.3f} "
                  f"[{bs[25]:.3f},{bs[974]:.3f}]")
