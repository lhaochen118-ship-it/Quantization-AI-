"""E05 full-model: mean excess NLL vs FP per (bits, mode, method, set); usage: analyze_e05.py <dirs>"""
import sys, json, glob, collections
A, FP = collections.defaultdict(list), {}
recs = []
for d in sys.argv[1:]:
    for f in glob.glob(f"{d}/**/e05_records.json", recursive=True):
        recs += [dict(r, run=d) for r in json.load(open(f))]
for r in recs:
    if r["method"] == "fp": FP[(r["run"], r["set"], r["win"])] = r["nll"]
for r in recs:
    if r["method"] != "fp": A[(r.get("bits", 4), r["mode"], r["method"], r["set"])].append(r["nll"] - FP[(r["run"], r["set"], r["win"])])
for k in sorted({k[:3] for k in A}):
    print(f"W{k[0]} {k[1]:6s} {k[2]:13s}", "  ".join(f"{s} {sum(A[k + (s,)]) / len(A[k + (s,)]):+.4f}" for s in ("iid", "math", "code") if A[k + (s,)]))
