"""Physical job plan for V17.6 wave 1 (CPU Kaggle; see DECISION_LOG D-176-01/02)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"q17b": "Qwen/Qwen3-1.7B-Base", "q4b": "Qwen/Qwen3-4B-Base", "q25": "Qwen/Qwen2.5-3B",
          "l32": "unsloth/Llama-3.2-3B"}
BASE = {"entry": "research/V17.6_CellGuard/code/cellguard/e1.py", "code_dirs": ["research/V17.6_CellGuard/code"],
        "datasets": ["@SHARED"], "results_dir": "research/V17.6_CellGuard/results", "track": "V17.6", "kind": "cpu",
        "pip": ["datasets"]}
T4 = {"q17b"}          # QR-A01/T4 rule: 1.7B fp32 fits one T4 (16 GB); runs on the T4-only account, CUDA
RTX = {"q4", "l32i", "q4b", "q25", "l32"}   # D-176-RTX: offline assets (@SHARED + @EXTRA), no internet, no pip
def lane(mk, job):
    if mk in T4 and job["id"].split("-")[1] != "e00":   # QR-A04: T4 on RTX accounts never starts -> RTX, T4 fallback ok
        job.update(kind="gpu", accel="rtx", t4_ok=True, pip=[], datasets=["@SHARED", "@EXTRA"] if "V17.6" in job["track"] else ["@SHARED"])
        job["cfg"]["device"] = "cuda"
    if job["id"].split("-")[1] != "e00":
        job["deps"] = []          # speed-up (11/12): every w1 job records its own G0 checks in meta.json
    if mk in RTX and job["id"].split("-")[1] != "e00":
        job.update(kind="gpu", accel="rtx", datasets=["@SHARED", "@EXTRA"], pip=[])
        job["cfg"]["device"] = "cuda"
        job["cfg"]["time_budget_s"] = int(9 * 3600)
    elif mk in T4 and job["id"].split("-")[1] == "e00":
        job.update(kind="gpu", accel="t4")
        job["cfg"]["device"] = "cuda"
    return job
plan = []
for mk, mid in MODELS.items():
    plan.append(lane(mk, {**BASE, "id": f"v176-e00-{mk}", "prio": 0, "est_h": 1,
                 "cfg": {"model": mid, "seed": 100, "n_layers": 2, "fit_sizes": [512, 2048], "n_fit_windows": 4,
                         "n_eval_windows": 2, "time_budget_s": 3 * 3600}}))
    for sd in (0, 1, 2):
        plan.append(lane(mk, {**BASE, "id": f"v176-w1-{mk}-s{sd}", "prio": 1, "est_h": 6, "deps": [f"v176-e00-{mk}"],
                     "cfg": {"model": mid, "seed": sd, "time_budget_s": int(10.3 * 3600)}}))
json.dump(plan, open(os.path.join(HERE, "plan_v176.json"), "w"), indent=1)
print(len(plan), "jobs")
