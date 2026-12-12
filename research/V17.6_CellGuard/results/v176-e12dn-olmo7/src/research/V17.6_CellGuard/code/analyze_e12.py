"""E12 confirmatory analysis (PREREG_E12.md section 4).

For each held-out model, take the excess NLL vs FP per (seed, eval window) on the `iid` set at the primary bits.
Comparator = the best (lowest mean excess) of {rot, lrot, flat} *on the test windows*. This choice is conservative:
the selection favours the comparator. The difference rot_cg - comparator is paired per (seed, window), with a
2000-resample bootstrap (seed 0).
Success per model: reduction >= 10%, >= 0.02 nats, upper CI < 0. Collapse: any method excess >= 0.5 for rot_cg.

usage: python3 analyze_e12.py <results_dir> [bits=6] [set=iid]
"""
import json, os, random, sys
from collections import defaultdict

COMPARATORS = ("rot", "lrot", "flat")
CAND = "rot_cg"


def load(d):
    p = os.path.join(d, "out", "e05_records.json")
    return json.load(open(p)) if os.path.exists(p) else None


def excess(recs, bits, st):
    fp = {x["win"]: x["nll"] for x in recs if x["method"] == "fp" and x["set"] == st}
    ex = defaultdict(dict)
    for x in recs:
        if x["set"] == st and x.get("bits") == bits and x.get("mode", "static") == "static" and x["win"] in fp:
            ex[x["method"]][x["win"]] = x["nll"] - fp[x["win"]]
    return ex


def boot_ci(d, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(d)
    s = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n)]


def main():
    root = sys.argv[1]
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    st = sys.argv[3] if len(sys.argv) > 3 else "iid"
    by_model = defaultdict(lambda: defaultdict(dict))     # model -> method -> (seed, win) -> excess
    for name in sorted(os.listdir(root)):
        if not name.startswith("v176-e12-"):
            continue
        recs = load(os.path.join(root, name))
        if recs is None:
            print(f"{name}: MISSING (reported as failure)")
            continue
        mk, sd = name.split("-")[2], name.split("-")[3]
        for m, w in excess(recs, bits, st).items():
            for win, v in w.items():
                by_model[mk][m][(sd, win)] = v
    passed = []
    for mk, M in sorted(by_model.items()):
        means = {m: sum(M[m].values()) / len(M[m]) for m in M}
        comp = min((c for c in COMPARATORS if c in M), key=lambda c: means[c])
        keys = sorted(set(M[comp]) & set(M[CAND]))
        diff = [M[CAND][k] - M[comp][k] for k in keys]
        dm = sum(diff) / len(diff)
        lo, hi = boot_ci(diff)
        red = -dm / means[comp] if means[comp] > 0 else float("nan")
        ok = red >= 0.10 and -dm >= 0.02 and hi < 0 and means[CAND] < 0.5
        passed.append(ok)
        print(f"{mk} W{bits} {st}: n={len(keys)} comparator={comp} ({means[comp]:+.4f}) {CAND} {means[CAND]:+.4f} "
              f"diff {dm:+.4f} [{lo:+.4f}, {hi:+.4f}] reduction {100 * red:.0f}% -> {'PASS' if ok else 'FAIL'}")
        print("   all methods:", {m: round(v, 4) for m, v in sorted(means.items(), key=lambda t: t[1])})
    print(f"\nE12 primary: {sum(passed)}/{len(passed)} held-out models pass (need >= 2, 2 families, no collapse)")


if __name__ == "__main__":
    main()
