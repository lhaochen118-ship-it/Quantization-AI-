"""E10 analysis: per-task accuracy per method, and paired item-bootstrap deltas vs a reference.

usage: python3 analyze_e10.py <result_dir> [ref=rot] [cand=rot_cg]
"""
import json, os, random, sys
from collections import defaultdict


def load(d):
    for p in (os.path.join(d, "out", "e10_records.json"), os.path.join(d, "e10_records.json")):
        if os.path.exists(p):
            return json.load(open(p))
    sys.exit(f"missing e10_records.json in {d}")


def boot(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(diffs)
    s = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n)]


def main():
    d = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else "rot"
    cand = sys.argv[3] if len(sys.argv) > 3 else "rot_cg"
    R = load(d)
    acc = defaultdict(dict)          # (method,bits) -> task -> {id: correct}
    for r in R:
        acc[(r["method"], r["bits"])].setdefault(r["task"], {})[r["id"]] = float(r["correct"])
    tasks = sorted({r["task"] for r in R})
    print("method/bits".ljust(22) + "".join(t[:9].rjust(10) for t in tasks) + "      zs-avg")
    for k in sorted(acc, key=lambda k: (k[0], k[1] or 0)):
        a = [sum(acc[k][t].values()) / len(acc[k][t]) if t in acc[k] else float("nan") for t in tasks]
        zs = [x for t, x in zip(tasks, a) if t != "gsm8k"]
        print(f"{k[0]}/W{k[1]}".ljust(22) + "".join(f"{x:10.3f}" for x in a) + f"{sum(zs) / len(zs):12.3f}")
    for bits in sorted({k[1] for k in acc if k[1] is not None}):
        A, B = acc.get((ref, bits)), acc.get((cand, bits))
        if not A or not B:
            continue
        print(f"\nW{bits}: {cand} - {ref} (paired, 95% item bootstrap)")
        pooled = []
        for t in tasks:
            ids = sorted(set(A.get(t, {})) & set(B.get(t, {})))
            if not ids:
                continue
            diffs = [B[t][i] - A[t][i] for i in ids]
            pooled += [x for x in diffs] if t != "gsm8k" else []
            lo, hi = boot(diffs)
            print(f"  {t:12s} n={len(ids):4d}  {100 * sum(diffs) / len(diffs):+6.1f} pp  [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        if pooled:
            lo, hi = boot(pooled)
            print(f"  {'zs-pooled':12s} n={len(pooled):4d}  {100 * sum(pooled) / len(pooled):+6.1f} pp  [{100 * lo:+.1f}, {100 * hi:+.1f}]")


if __name__ == "__main__":
    main()
