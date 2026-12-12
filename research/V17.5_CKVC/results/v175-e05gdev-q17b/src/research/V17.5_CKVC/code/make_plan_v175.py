"""Physical job plan for V17.5 wave 1 (CPU Kaggle first; see DECISION_LOG D-175-01/02)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"q17b": "Qwen/Qwen3-1.7B-Base", "q4": "Qwen/Qwen3-4B", "l32i": "unsloth/Llama-3.2-3B-Instruct"}
EST_DOC_MIN = {"q17b": 4, "q4": 9, "l32i": 7}      # rough CPU minutes per document, refined after E00
BASE = {"entry": "research/V17.5_CKVC/code/ckvc/e1.py", "code_dirs": ["research/V17.5_CKVC/code"],
        "datasets": ["@SHARED"], "results_dir": "research/V17.5_CKVC/results", "track": "V17.5", "kind": "cpu"}
T4 = {"q17b"}          # QR-A01/T4 rule: 1.7B fp32 fits one T4 (16 GB); runs on the T4-only account, CUDA
RTX = {"q4", "l32i", "q4b", "q25", "l32"}   # D-175-RTX: offline assets (@SHARED + @EXTRA), no internet, no pip
def lane(mk, job):
    if mk in T4 and job["id"].split("-")[1] != "e00":   # QR-A04: T4 on RTX accounts never starts -> RTX, T4 fallback ok
        job.update(kind="gpu", accel="rtx", t4_ok=True, pip=[], datasets=["@SHARED", "@EXTRA"] if "V17.6" in job["track"] else ["@SHARED"])
        job["cfg"]["device"] = "cuda"
    if job["id"].split("-")[1] != "e00":
        job["deps"] = []          # speed-up (11/12): every w1 job records its own G0 checks in meta.json
    if mk in RTX and job["id"].split("-")[1] != "e00":
        job.update(kind="gpu", accel="rtx", datasets=["@SHARED"] + (["@EXTRA"] if mk == "l32i" else []), pip=[])
        job["cfg"]["device"] = "cuda"
        job["cfg"]["time_budget_s"] = int(9 * 3600)
    elif mk in T4 and job["id"].split("-")[1] == "e00":
        job.update(kind="gpu", accel="t4")
        job["cfg"]["device"] = "cuda"
    return job
plan = []
for mk, mid in MODELS.items():
    plan.append(lane(mk, {**BASE, "id": f"v175-e00-{mk}", "prio": 0, "est_h": 1,
                 "cfg": {"model": mid, "seed": 100, "n_docs": 2, "n_dict_docs": 2, "time_budget_s": 3 * 3600}}))
    for sd in (0, 1, 2):
        plan.append(lane(mk, {**BASE, "id": f"v175-w1-{mk}-s{sd}", "prio": 1, "est_h": 11, "deps": [f"v175-e00-{mk}"],
                     "cfg": {"model": mid, "seed": sd, "n_docs": 12, "n_dict_docs": 4,
                             "time_budget_s": int(10.3 * 3600)}}))
json.dump(plan, open(os.path.join(HERE, "plan_v175.json"), "w"), indent=1)
print(len(plan), "jobs")
# E04 streaming end-to-end NLL (G1 signal on Llama E00 near-set, D-175-07); RTX, offline
for mk, mid in MODELS.items():
  for sd in (0, 1, 2):      # wave-2 early start (owner rule: launch matching wave-2 once wave-1 passes)
    plan.append({**BASE, "id": f"v175-e04-{mk}" + ("" if sd == 0 else f"-s{sd}"), "entry": "research/V17.5_CKVC/code/ckvc/e4.py", "prio": 1, "est_h": 4,
                 "kind": "gpu", "accel": "rtx", "datasets": ["@SHARED"] + (["@EXTRA"] if mk == "l32i" else []), "pip": [],
                 "cfg": {"model": mid, "seed": sd, "n_docs": 24, "device": "cuda", "time_budget_s": 8 * 3600,
                         "bitpairs": [[2, 2], [2, 3], [3, 3]]}})
json.dump(plan, open(os.path.join(HERE, "plan_v175.json"), "w"), indent=1)
print(len(plan), "jobs (with E04)")
# Wave 2 E08 (long context 8K/16K) for the family that passed G1+G2 (Qwen; D-175-08). Guard dropped (no better than random).
E08_TILES = {8192: [0, 1024, 2048, 4096, 6144], 16384: [0, 2048, 4096, 8192, 12288, 14336]}
for mk in ("q4", "q17b"):
    for T, tiles in E08_TILES.items():
        for sd in (0, 1):
            plan.append({**BASE, "id": f"v175-e08-{mk}-{T // 1024}k-s{sd}", "prio": 2, "est_h": 3, "kind": "gpu",
                         "accel": "rtx", "datasets": ["@SHARED"], "pip": [],
                         "cfg": {"model": MODELS[mk], "seed": sd, "seqlen": T, "tiles": tiles, "far_off": 1024,
                                 "n_docs": 8, "n_dict_docs": 4, "bitpairs": [[2, 2], [2, 3]], "device": "cuda",
                                 "time_budget_s": 8 * 3600}})
json.dump(plan, open(os.path.join(HERE, "plan_v175.json"), "w"), indent=1)
print(len(plan), "jobs (with E08)")
# E04-mix (D-175-13, MI-175-4): ckvc_mix (prefix + dictionary + key probe) end-to-end; same seeds -> same docs as E04,
# paired with the E04 ckvc_prefix / rtn runs by doc hash. Llama first (prediction: harm disappears).
for mk in ("l32i", "q4", "q17b"):
    for sd in (0, 1, 2):
        plan.append({**BASE, "id": f"v175-e04m-{mk}-s{sd}", "entry": "research/V17.5_CKVC/code/ckvc/e4.py", "prio": 1,
                     "est_h": 3, "kind": "gpu", "accel": "rtx",
                     "datasets": ["@SHARED"] + (["@EXTRA"] if mk == "l32i" else []), "pip": [],
                     "cfg": {"model": MODELS[mk], "seed": sd, "n_docs": 24, "device": "cuda", "time_budget_s": 8 * 3600,
                             "methods": ["bf16", "rtn", "ckvc_mix"], "bitpairs": [[2, 2], [2, 3], [3, 3]]}})
json.dump(plan, open(os.path.join(HERE, "plan_v175.json"), "w"), indent=1)
print(len(plan), "jobs (with E04-mix)")
# E05 tasks (D-175-17): NIAH passkey 2K/4K, GSM8K 4-shot, wikitext-2 NLL; bf16 / rtn / ckvc_mix (locked), K2V2+K2V3.
for mk in ("l32i", "q4", "q17b"):
    for sd in (0, 1):
        plan.append({**BASE, "id": f"v175-e05-{mk}-s{sd}", "entry": "research/V17.5_CKVC/code/ckvc/e5.py", "prio": 1,
                     "est_h": 2, "kind": "gpu", "accel": "rtx",
                     "datasets": ["@SHARED"] + (["@EXTRA"] if mk == "l32i" else []), "pip": [],
                     "cfg": {"model": MODELS[mk], "seed": sd, "device": "cuda", "time_budget_s": 8 * 3600}})
# E05g-dev (D-175-19): retrieval guard, ONE tuning pass on dev (seed 100: fresh keys/offsets, never the test seeds 0/1).
# K2V2 only (where NIAH regressed), NIAH x6 keys + wiki; tau grid fixed in advance.
for mk in ("q17b", "l32i"):
    plan.append({**BASE, "id": f"v175-e05gdev-{mk}", "entry": "research/V17.5_CKVC/code/ckvc/e5.py", "prio": 0,
                 "est_h": 1.5, "kind": "gpu", "accel": "rtx",
                 "datasets": ["@SHARED"] + (["@EXTRA"] if mk == "l32i" else []), "pip": [],
                 "cfg": {"model": MODELS[mk], "seed": 100, "device": "cuda", "time_budget_s": 8 * 3600,
                         "methods": ["bf16", "rtn", "ckvc_mix"] + [f"ckvc_mixg@{t}" for t in (0.02, 0.05, 0.1, 0.2, 0.4)],
                         "bitpairs": [[2, 2]], "tasks": ["niah", "wiki"], "niah_keys": 6, "wiki_n": 6}})
json.dump(plan, open(os.path.join(HERE, "plan_v175.json"), "w"), indent=1)
print(len(plan), "jobs (with E05)")
