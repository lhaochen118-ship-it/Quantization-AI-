# W1-01 split lock (CPU). Deterministic, tokenizer-independent document splits + sha256 + near-dup removal.
import glob, hashlib, json, os, re, time
import pandas as pd
t0 = time.time()
IN = glob.glob("/kaggle/input/**/qv1data", recursive=True)[0]
OUT = "/kaggle/working/qv1splits"; os.makedirs(OUT, exist_ok=True)
H = lambda s: hashlib.sha256(s.encode()).hexdigest()
SEED = "qv1-2026-12-12"
def shingles(t, k=50):
    t = re.sub(r"\s+", " ", t.lower())
    return {H(t[i:i + k])[:16] for i in range(0, max(1, len(t) - k), 25)}
def dump(name, rows):
    p = f"{OUT}/{name}.jsonl"
    with open(p, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n": len(rows), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
man = {"seed": SEED, "splits": {}}
# eval sets first (they define what calibration must not contain)
wt = pd.read_parquet(f"{IN}/wikitext2_test.parquet")["text"].tolist()
man["splits"]["wikitext2_test"] = dump("wikitext2_test", [{"text": "".join(wt)}])  # standard: one joined stream
c4v = [json.loads(l) for _, l in zip(range(1100), open(f"{IN}/c4_validation_00000.jsonl"))]
man["splits"]["c4_val_eval"] = dump("c4_val_eval", [{"id": f"c4v{i}", "text": d["text"]} for i, d in enumerate(c4v)])
eval_sh = set().union(*[shingles(d["text"]) for d in c4v]) | shingles("".join(wt))
# calibration pool: C4 train docs in seeded-hash order, near-dups vs eval removed
c4t = [json.loads(l)["text"] for _, l in zip(range(60000), open(f"{IN}/c4_train_00000.jsonl"))]
order = sorted(range(len(c4t)), key=lambda i: H(f"{SEED}|c4t|{i}"))
cal, dropped = [], 0
for i in order:
    if len(cal) >= 4000: break
    s = shingles(c4t[i])
    if len(s & eval_sh) > 0.2 * len(s): dropped += 1; continue
    cal.append({"id": f"c4t{i}", "text": c4t[i]})
man["splits"]["c4_train_calib_pool"] = dump("c4_train_calib_pool", cal); man["neardup_dropped_calib"] = dropped
# long-context: LongBench english tasks, per task 30% dev (beta fit / tuning) / 70% test (held-out, frozen)
for p in sorted(glob.glob(f"{IN}/longbench/*.jsonl")):
    task = os.path.basename(p)[:-6]
    rows = [json.loads(l) for l in open(p)]
    for r in rows: r["_key"] = H(f"{SEED}|lb|{task}|{r.get('_id', r['context'][:200])}")
    rows.sort(key=lambda r: r["_key"])
    k = int(0.3 * len(rows))
    keep = ["input", "context", "answers", "length", "_id", "_key"]
    man["splits"][f"lb_{task}_dev"] = dump(f"lb_{task}_dev", [{x: r.get(x) for x in keep} for r in rows[:k]])
    man["splits"][f"lb_{task}_test"] = dump(f"lb_{task}_test", [{x: r.get(x) for x in keep} for r in rows[k:]])
# disjointness check dev/test by _key
man["elapsed_s"] = round(time.time() - t0, 1)
json.dump(man, open(f"{OUT}/split_hashes.json", "w"), indent=1)
print(json.dumps({k: v for k, v in man.items() if k != "splits"}), len(man["splits"]), "splits ] DONE", flush=True)
