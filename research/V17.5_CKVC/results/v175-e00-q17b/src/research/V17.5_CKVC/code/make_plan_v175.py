"""Physical job plan for V17.5 wave 1 (CPU Kaggle first; see DECISION_LOG D-175-01/02)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"q17b": "Qwen/Qwen3-1.7B-Base", "q4": "Qwen/Qwen3-4B", "l32i": "unsloth/Llama-3.2-3B-Instruct"}
EST_DOC_MIN = {"q17b": 4, "q4": 9, "l32i": 7}      # rough CPU minutes per document, refined after E00
BASE = {"entry": "research/V17.5_CKVC/code/ckvc/e1.py", "code_dirs": ["research/V17.5_CKVC/code"],
        "datasets": ["@SHARED"], "results_dir": "research/V17.5_CKVC/results", "track": "V17.5", "kind": "cpu"}
T4 = {"q17b"}          # QR-A01/T4 rule: 1.7B fp32 fits one T4 (16 GB); runs on the T4-only account, CUDA
def lane(mk, job):
    if mk in T4:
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
