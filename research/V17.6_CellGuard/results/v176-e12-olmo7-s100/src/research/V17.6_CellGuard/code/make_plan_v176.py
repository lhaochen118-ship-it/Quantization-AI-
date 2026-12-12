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
# wave-1 rest (D-176-13, G2 PASS 11/12): E02+E04 layer level (e24) x 3 seeds, E05 down-only full-model pilot x 2 seeds.
# RTX only (no t4_ok: fp32 captures on GPU do not fit a T4, QR-G02); offline assets; prio 2 < pending w1.
E2 = {**BASE, "entry": "research/V17.6_CellGuard/code/cellguard/e2.py", "kind": "gpu", "accel": "rtx", "pip": [],
      "datasets": ["@SHARED", "@EXTRA"], "deps": []}
for mk, mid in MODELS.items():
    for sd in (0, 1, 2):
        plan.append({**E2, "id": f"v176-e24-{mk}-s{sd}", "prio": 2, "est_h": 1.2,
                     "cfg": {"package": "e24", "model": mid, "seed": sd, "device": "cuda", "time_budget_s": 8 * 3600}})
    for sd in (0, 1):
        plan.append({**E2, "id": f"v176-e05-{mk}-s{sd}", "prio": 2, "est_h": 1.5,
                     "cfg": {"package": "e05", "model": mid, "seed": sd, "device": "cuda", "bits": [4],
                             "n_fit_windows": 8, "n_eval_windows": 12, "time_budget_s": 8 * 3600}})
# E06a wave 2 (D-176-24): strong baseline = random orthogonal rotation (QuaRot/SpinQuant-style, no training) and
# rotation + smoothT / + CellGuard; k=1 FP protocol, per-setting FP layer, W6/W8, 4 models x 2 seeds
for mk in MODELS:
    for sd in (0, 1):
        plan.append({**E2, "id": f"v176-e06a-{mk}-s{sd}", "prio": 1, "est_h": 1.5,
                     "cfg": {"package": "e05", "model": MODELS[mk], "seed": sd + 10, "device": "cuda", "bits": [6, 8],
                             "fp_k": 1, "rot": True, "pa": 1.0, "pw": 1.0, "n_fit_windows": 8, "n_eval_windows": 12,
                             "time_budget_s": 8 * 3600}})
# E06b (D-176-25): rotation makes low bits feasible -> W4/W5 where the gauge-after-rotation headroom lives
for mk in MODELS:
    plan.append({**E2, "id": f"v176-e06b-{mk}-s0", "prio": 1, "est_h": 1.5,
                 "cfg": {"package": "e05", "model": MODELS[mk], "seed": 20, "device": "cuda", "bits": [4, 5],
                         "fp_k": 1, "rot": True, "pa": 1.0, "pw": 1.0, "n_fit_windows": 8, "n_eval_windows": 12,
                         "time_budget_s": 8 * 3600}})
# E06c (D-176-27): learned strong baselines on down_proj -- SpinQuant-style learned rotation (lrot), FlatQuant-style
# Kronecker transform + learned clipping (flat), OmniQuant-style LET + LWC (omni); gauge on top (lrot_cg, flat_cg).
# W4/W6 static, k=1 FP protocol, 4 models, seed 30 (fresh calib).
for mk in MODELS:
    plan.append({**E2, "id": f"v176-e06c-{mk}-s0", "prio": 1, "est_h": 2.5,
                 "cfg": {"package": "e05", "model": MODELS[mk], "seed": 30, "device": "cuda", "bits": [4, 6],
                         "modes": ["static"], "fp_k": 1, "rot": True, "strong": {"steps": 150, "block": 256},
                         "pa": 1.0, "pw": 1.0, "n_fit_windows": 8, "n_eval_windows": 12, "time_budget_s": 8 * 3600}})
# E07all (D-176-28): ALL linears quantized (q/k/v, o, gate/up, down), shared transform per shared input.
# a: identity/smoothT/cg/rot/rot_cg at W4/W6/W8; b: + learned baselines (lrot/flat/omni, gauge on top) at W4/W6.
for mk in MODELS:
    base = {"package": "eall", "model": MODELS[mk], "device": "cuda", "fp_k": 1, "n_fit_windows": 8,
            "n_eval_windows": 12, "time_budget_s": 11 * 3600}
    plan.append({**E2, "id": f"v176-e07a-{mk}-s0", "prio": 1, "est_h": 3,
                 "cfg": {**base, "seed": 40, "bits": [4, 6, 8]}})
    plan.append({**E2, "id": f"v176-e07b-{mk}-s0", "prio": 1, "est_h": 5,
                 "cfg": {**base, "seed": 41, "bits": [4, 6], "strong": {"steps": 100, "block": 256}}})
# E10 (D-176-29): behavioural eval of the all-linear W6A6 model: 6 zero-shot tasks (500 items each, fixed subsample)
# + GSM8K 4-shot (100 q), every method on the same items. Prompts locked in e10.py.
for mk in MODELS:
    plan.append({**E2, "id": f"v176-e10-{mk}-w6", "prio": 1, "est_h": 5, "datasets": ["@SHARED", "@EXTRA", "@EVAL"],
                 "cfg": {"package": "e10", "model": MODELS[mk], "device": "cuda", "seed": 50, "item_seed": 0,
                         "bits": [6], "fp_k": 1, "n_fit_windows": 8, "n_eval_windows": 1,
                         "methods": ["fp", "identity", "smoothT", "rot", "rot_cg", "lrot", "lrot_cg", "flat", "flat_cg",
                                     "omni"], "strong": {"steps": 100, "block": 256},
                         "zs_n": 500, "gsm_n": 100, "gsm_new": 256, "time_budget_s": 11 * 3600}})
# E11 (D-176-29): online-transform latency microbench on the RTX job GPU (no model download).
plan.append({**E2, "id": "v176-e11-rtx", "entry": "research/V17.6_CellGuard/code/cellguard/e11.py", "prio": 1,
             "est_h": 0.3, "datasets": [], "cfg": {"tokens": [1, 8, 32, 2048]}})
# E05e (D-176-30): mixed-calibration instability diagnosis. Rerun q4b k1 seed 0 (the bad case) + seeds 2, 3 with
# per-layer scale / pool-absmax dumps; W8 static only (where setting B blew up).
for sd in (0, 2, 3):
    plan.append({**E2, "id": f"v176-e05e-q4b-s{sd}", "prio": 2, "est_h": 0.7,
                 "cfg": {"package": "e05", "model": MODELS["q4b"], "seed": sd, "device": "cuda", "bits": [8],
                         "modes": ["static"], "fp_k": 1, "pa": 1.0, "pw": 1.0, "n_fit_windows": 8,
                         "n_eval_windows": 12, "time_budget_s": 8 * 3600}})
# E05d extension (D-176-21): k1 rescued q17b -> same protocol on q4b / q25, second seed for q17b
for mk, sd in [("q4b", 0), ("q25", 0), ("q17b", 1), ("q4b", 1)]:   # q4b s1: per-setting FP layer (D-176-23)
    plan.append({**E2, "id": f"v176-e05d-{mk}-k1-s{sd}", "prio": 1, "est_h": 1.0,
                 "cfg": {"package": "e05", "model": MODELS[mk], "seed": sd, "device": "cuda", "bits": [6, 8], "fp_k": 1,
                         "pa": 1.0, "pw": 1.0, "n_fit_windows": 8, "n_eval_windows": 12, "time_budget_s": 8 * 3600}})
# E05d PIVOT (D-176-20): keep the fp_k largest-|x| down_proj layers in FP; W6/W8 only (W4 collapses everywhere)
for mk, mid in [("l32", MODELS["l32"]), ("q17b", MODELS["q17b"])]:
    for fk in (1, 2):
        plan.append({**E2, "id": f"v176-e05d-{mk}-k{fk}-s0", "prio": 1, "est_h": 1.0,
                     "cfg": {"package": "e05", "model": mid, "seed": 0, "device": "cuda", "bits": [6, 8], "fp_k": fk,
                             "pa": 1.0, "pw": 1.0, "n_fit_windows": 8, "n_eval_windows": 12,
                             "time_budget_s": 8 * 3600}})
json.dump(plan, open(os.path.join(HERE, "plan_v176.json"), "w"), indent=1)
print(len(plan), "jobs")
# E05b (D-176-14): W4A4 down-only collapses Qwen3-1.7B (+6.8 nats, every method) -> bit sweep W6A6 / W8A8, seed 0.
plan.append({**E2, "id": "v176-e05b-q17b-s0", "prio": 2, "est_h": 1.5,          # done; kept for the record
             "cfg": {"package": "e05", "model": MODELS["q17b"], "seed": 0, "device": "cuda", "bits": [6, 8],
                     "n_fit_windows": 8, "n_eval_windows": 12, "time_budget_s": 8 * 3600}})
# E05c (D-176-15): e05b showed W8A8 dyn identity +0.44 nats -> the percentile-clipped scales (pa .985 / pw .98) are the
# cause, not the bit width. Full-model protocol: absmax scales (pa = pw = 1), W4/W6/W8, seeds 0 and 1.
for mk, mid in MODELS.items():
    for sd in (0, 1):
        plan.append({**E2, "id": f"v176-e05c-{mk}-s{sd}", "prio": 1, "est_h": 1.5,
                     "cfg": {"package": "e05", "model": mid, "seed": sd, "device": "cuda", "bits": [4, 6, 8],
                             "pa": 1.0, "pw": 1.0, "n_fit_windows": 8, "n_eval_windows": 12,
                             "time_budget_s": 8 * 3600}})
# E12 (PREREG_E12.md, frozen; D-176-35): confirmatory run on held-out models, all-linear, seeds 100-102.
HO = {"mis7": ("mistralai/Mistral-7B-v0.3", "@OWN:qr-ho-mistral7b"), "olmo7": ("allenai/OLMo-2-1124-7B", "@OWN:qr-ho-olmo7b")}
for mk, (mid, ds) in [(k, v) for k, v in HO.items() if k != "olmo7" or os.environ.get("E12_OLMO_READY")]:
    for sd in (100, 101, 102):
        plan.append({**E2, "id": f"v176-e12-{mk}-s{sd}", "prio": 0, "est_h": 8, "datasets": ["@SHARED", "@EXTRA", ds],
                     "cfg": {"package": "eall", "model": mid, "device": "cuda", "seed": sd, "fp_k": 1, "bits": [6, 4],
                             "methods": ["rot", "rot_cg", "lrot", "flat"], "strong": {"steps": 100, "block": 256},
                             "n_fit_windows": 8, "n_eval_windows": 12, "time_budget_s": 11 * 3600}})
    plan.append({**E2, "id": f"v176-e12dn-{mk}", "prio": 1, "est_h": 9, "datasets": ["@SHARED", "@EXTRA", ds, "@EVAL"],
                 "cfg": {"package": "e10", "model": mid, "device": "cuda", "seed": 100, "item_seed": 0, "bits": [6],
                         "fp_k": 1, "n_fit_windows": 8, "n_eval_windows": 1,
                         "methods": ["fp", "rot", "rot_cg", "lrot", "flat"], "strong": {"steps": 100, "block": 256},
                         "zs_n": 500, "gsm_n": 100, "gsm_new": 256, "time_budget_s": 11 * 3600}})
json.dump(plan, open(os.path.join(HERE, "plan_v176.json"), "w"), indent=1)
print(len(plan), "jobs (with E05b)")
