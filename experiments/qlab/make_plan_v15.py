# make_plan_v15.py — wave-1 job list of PIPELINE_V15 (Master Plan V10.0, E00/E01/E02/E03/E04/E11/E17/E19/E20a).
# One job = one (model, cell, seed); every allocation variant shares pass 1 + Fisher (QL-B7). Small models: several
# seeds in one session (job_multi). T4 jobs: one child per GPU. Output: plan_v15.json (no credentials).
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
L8, Q25, Q4B = "unsloth/llama-3-8b", "Qwen/Qwen2.5-3B", "Qwen/Qwen3-4B-Base"
L70 = "NousResearch/Meta-Llama-3-70B"
SHORT = {L8: "l8", Q25: "q25", Q4B: "q4b", "HuggingFaceTB/SmolLM2-1.7B": "smol", "Qwen/Qwen3-1.7B": "q17",
         "unsloth/Llama-3.2-3B": "l32", "Qwen/Qwen3-1.7B-Base": "q17b"}
BASE = {"job": "wq", "seqlen": 2048, "nsamples": 128, "fisher_samples": 128, "fisher_det": True}
V_CTL = ["gptq", "gptq_noact", "tier_row_fisher_234", "ctl_random_234", "ctl_shuffled_234", "ctl_module_234",
         "ctl_oracle_234", "tier_layer_fisher_234", "rule_hmse_234", "rule_closedform_234", "rule_salience_234",
         "rule_outlier_234"]
V_W4 = ["gptq", "gptq_noact", "tier_row_fisher_234", "tier_row_fisher_2345", "tier_row_fisher_345", "tier_row_fisher_3456"]
plan = []


def job(id_, cfg, est_h, prio, **kw):
    plan.append({"id": id_, "kind": "gpu", "est_h": est_h, "prio": prio, "cfg": cfg, **kw})


def wq(model, tgt, seed, variants, **extra):
    return dict(BASE, model=model, target=list(tgt), seed=seed, variants=variants, **extra)


def multi(subs):
    return {"job": "multi", "jobs": subs}


# E00 + E01 + E20(a): Llama-3-8B one job per seed (3 x 8B in one session would not fit the Fisher pass, QL-A2)
for tgt in ((3, 128), (2, 64)):
    for s in (0, 1, 2):
        job(f"v15-wq-l8-w{tgt[0]}g{tgt[1]}-s{s}", wq(L8, tgt, s, V_CTL), 4.5, 0 if s == 0 else 1, rtx_only=True,
            no_t4=True, model=L8)
# 3B / 4B: the 3 seeds of a cell in one session
for m in (Q25, Q4B):
    for tgt in ((3, 128), (2, 64)):
        job(f"v15-wq-{SHORT[m]}-w{tgt[0]}g{tgt[1]}", multi({f"s{s}": wq(m, tgt, s, V_CTL) for s in (0, 1, 2)}), 5.0, 1,
            rtx_only=True, no_t4=True, model=m)
        plan[-1]["cfg"]["model"] = m             # asset routing reads cfg.model
# E03: W4g128 with shifted bit sets (curves at 5 and 6 bit)
for s in (0, 1, 2):
    job(f"v15-w4-l8-s{s}", wq(L8, (4, 128), s, V_W4, extra_tiers=[5, 6]), 3.5, 1, rtx_only=True, no_t4=True, model=L8)
job("v15-w4-q4b", multi({f"s{s}": wq(Q4B, (4, 128), s, V_W4, extra_tiers=[5, 6]) for s in (0, 1, 2)}), 4.0, 1,
    rtx_only=True, no_t4=True)
plan[-1]["cfg"]["model"] = Q4B
# E04: Kronecker / sink structure (seq 512 and 2048, two seeds), one session per model, runs sequential in one load
KD_RUNS = [[512, 16, 0], [512, 16, 1], [2048, 8, 0], [2048, 8, 1]]
for m in (L8, Q25, Q4B):
    job(f"v15-kd-{SHORT[m]}", {"job": "kdiag", "model": m, "runs": KD_RUNS, "dtype": None if m == L8 else "fp32"},
        1.5, 1, rtx_only=True, no_t4=True)
# E11: KV quantizer metrics
KVM = ["tok", "chan", "chanclip0.9", "chanclip0.8", "chanqm", "had_tok", "turbo", "sd", "sdc", "vns0.5", "vns1.0"]
for m in (L8, Q25):
    job(f"v15-kv-{SHORT[m]}", {"job": "kvq", "model": m, "seqlen": 2048, "n_eval": 24, "n_cal": 4, "n_stat": 4,
                               "bits": [2, 3], "methods": KVM}, 3.0, 2, rtx_only=True, no_t4=True)
# E17: AWQ / rotation reproducibility with and without the offload engine (Llama-3-8B, W3g128)
for base, seeds in (("rot", (0, 1)), ("awq", (0,))):
    for s in seeds:
        for lay in (False, True):
            extra = {"base": base, "tag_suffix": f"_{base}", "fisher_probe": 16}
            if lay:
                extra.update(layered=True, reserve_gb=30.0, threads=16)
            job(f"v15-aw-l8-{base}-s{s}-{'off' if lay else 'res'}",
                wq(L8, (3, 128), s, ["gptq", "tier_row_fisher_234"], **extra), 3.0, 1, rtx_only=True, no_t4=True,
                model=L8)
# E02: Llama-3-70B W3g128 seeds 1, 2 (V14 configuration; zero-shot as in H-70B-ZS)
for s in (1, 2):
    job(f"v15-l70-s{s}", dict(BASE, model=L70, target=[3, 128], seed=s, layered=True, eval_bs=16, zs_tok_budget=65536,
                              reserve_gb=50.0, threads=16, zeroshot=True, skip_bf16=True,
                              variants=["gptq", "tier_row_fisher_234"]), 9.0, 0, rtx_only=True, no_t4=True, model=L70)
# E19 (T4, internet): tier act vs noact; one child per T4 GPU
for m in ("HuggingFaceTB/SmolLM2-1.7B", "Qwen/Qwen3-1.7B", "unsloth/Llama-3.2-3B"):
    for tgt in ((2, 64), (3, 64)):
        for s in (0, 1, 2):
            a = wq(m, tgt, s, ["gptq", "gptq_noact", "tier_row_fisher_234"], dtype="fp16", tier_group=tgt[1])
            b = wq(m, tgt, s, ["tier_row_fisher_234"], dtype="fp16", tier_group=tgt[1], tier_act_order=False,
                   tag_suffix="_tnoact")
            job(f"v15-ao-{SHORT[m]}-w{tgt[0]}g{tgt[1]}-s{s}", multi({"act": a, "noact": b}), 2.0, 1,
                **({"t4_only": True} if m == "unsloth/Llama-3.2-3B" else {"t4_ok": True}))
            plan[-1]["cfg"]["model"] = m
# E04 + E11 on the small public model (T4)
job("v15-kd-q17b", {"job": "kdiag", "model": "Qwen/Qwen3-1.7B-Base", "runs": KD_RUNS, "dtype": "fp32"}, 2.0, 1,
    t4_ok=True)
job("v15-kv-q17b", multi({"a": {"job": "kvq", "model": "Qwen/Qwen3-1.7B-Base", "seqlen": 2048, "n_eval": 24,
                                "n_cal": 4, "n_stat": 4, "bits": [2, 3], "methods": KVM[:6]},
                          "b": {"job": "kvq", "model": "Qwen/Qwen3-1.7B-Base", "seqlen": 2048, "n_eval": 24,
                                "n_cal": 4, "n_stat": 4, "bits": [2, 3], "methods": KVM[6:]}}), 3.0, 2, t4_ok=True)
plan[-1]["cfg"]["model"] = "Qwen/Qwen3-1.7B-Base"
# E09: cliff law of top-1 flips vs bit width (uniform RTN / GPTQ, fractional b by random rows), 2 seeds
MG = [{"name": f"{q}{b}", "q": q, "bits": b, "group": 128} for q in ("rtn", "gptq") for b in (2, 2.5, 3, 3.5, 4, 5, 6)]
for m, kw in ((L8, {"rtx_only": True, "no_t4": True}), ("Qwen/Qwen3-4B", {"rtx_only": True}),
              ("Qwen/Qwen3-1.7B", {"t4_ok": True})):
    for s in (0, 1):
        job(f"v15-mg-{SHORT.get(m, 'q4')}-s{s}", {"job": "margin", "model": m, "seqlen": 2048, "n_eval": 8, "seed": s,
                                                  "nsamples": 128, "configs": MG,
                                                  **({"dtype": "fp16"} if m == "Qwen/Qwen3-1.7B" else {})},
            3.0 if m == L8 else 2.0, 2, **kw)
# E07 (early slice, PROTOCOL_V15 sec. 9 D1): Qwen3-4B non-thinking, W3g128, GSM8K test 1319 greedy CoT;
# calibration C4 vs in-domain GSM8K train x seeds 0-2; the bf16 GSM8K score is computed once (calib c4 seed 0).
for cal in ("c4", "gsm8k"):
    for s in (0, 1, 2):
        job(f"v15-rs-q4-{cal}-s{s}", wq("Qwen/Qwen3-4B", (3, 128), s, ["gptq", "tier_row_fisher_234"], calib=cal,
                                        gsm_eval=1319, gsm_max_new=2048,
                                        gsm_skip_bf16=not (cal == "c4" and s == 0)), 2.5, 1, rtx_only=True)
for p in plan:
    p.pop("model", None)
json.dump(plan, open(os.path.join(HERE, "plan_v15.json"), "w"), indent=1)
print(len(plan), "jobs;", sum(p["est_h"] for p in plan), "est GPU-h")
