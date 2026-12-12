"""E05 task analysis: NIAH / GSM8K accuracy and wikitext dNLL per (model, bitpair, method);
paired ckvc_mix - rtn with item bootstrap (pairs keyed by run, task, id, bitpair).
Usage: python3 -I analyze_e05.py <result dir> [...]  (dirs grouped by model tag in the dir name: v175-e05-<model>-s<k>)"""
import collections
import json
import os
import random
import sys


def main(dirs):
    by = collections.defaultdict(dict)        # (model, task, bp, method) -> {(run, id): value}
    for d in dirs:
        f = os.path.join(d, "e05_records.json")
        if not os.path.exists(f):
            f = os.path.join(d, "out", "e05_records.json")
        if not os.path.exists(f):
            print("missing", d)
            continue
        run = os.path.basename(d.rstrip("/"))
        mk = run.split("-")[2]
        for r in json.load(open(f)):
            v = r.get("dnll_closed") if r["task"] == "wiki" else r.get("correct")
            if v is None:
                continue
            by[(mk, r["task"], r["bp"], r["method"])][(run, r["id"])] = v
    rng = random.Random(0)
    for mk in sorted({k[0] for k in by}):
        for task in ("niah", "gsm8k", "wiki"):
            fp = by.get((mk, task, "FP", "bf16"), {})
            if fp and task != "wiki":
                print(f"{mk:5s} {task:5s} FP   bf16     n={len(fp):3d} mean {sum(fp.values()) / len(fp):.3f}")
            for bp in sorted({k[2] for k in by if k[0] == mk and k[1] == task and k[2] != "FP"}):
                a, b = by.get((mk, task, bp, "rtn"), {}), by.get((mk, task, bp, "ckvc_mix"), {})
                ks = sorted(set(a) & set(b))
                if not ks:
                    continue
                diff = [b[k] - a[k] for k in ks]
                bs = sorted(sum(diff[rng.randrange(len(ks))] for _ in ks) / len(ks) for _ in range(2000))
                ma, mb = sum(a[k] for k in ks) / len(ks), sum(b[k] for k in ks) / len(ks)
                print(f"{mk:5s} {task:5s} {bp} n={len(ks):3d} rtn {ma:+.4f} ckvc_mix {mb:+.4f} "
                      f"diff {mb - ma:+.4f} [{bs[50]:+.4f},{bs[1949]:+.4f}]")


if __name__ == "__main__":
    main(sys.argv[1:])
