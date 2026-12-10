# make_plan_v16.py — wave 2 (DIRECTIONS_V16.md): V15 jobs (kept, so running/finished jobs stay tracked) + V16 jobs.
# Output: plan_v16.json (no credentials).
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
L8, Q25, Q4B, Q4, Q17B, L32 = ("unsloth/llama-3-8b", "Qwen/Qwen2.5-3B", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B",
                               "Qwen/Qwen3-1.7B-Base", "unsloth/Llama-3.2-3B")
SH = {L8: "l8", Q25: "q25", Q4B: "q4b", Q4: "q4", Q17B: "q17b", L32: "l32"}
BASE = {"job": "wq", "seqlen": 2048, "nsamples": 128, "fisher_samples": 128, "fisher_det": True}
FSRC = ["c4_true", "c4_skip1", "c4_skip4", "wikitext2", "mixwt", "c4_n512", "oracle"]
V_FE = (["gptq", "tier_row_fisher_234"] + [f"tierF__{f}" for f in FSRC] +
        ["tierP__25", "tierP__50", "tierP__75", "tierS__50", "tierC__99", "tierM", "tier_row_kcal_234",
         "tier_refish_234", "tier_refishgm_234"])
plan = json.load(open(os.path.join(HERE, "plan_v15.json")))
plan = plan["jobs"] if isinstance(plan, dict) else plan
for _j in plan:                                 # QL-A53: margin on Qwen3-1.7B (vocab 151k, ctx 2048) OOMs on T4
    if _j["id"].startswith("v15-mg-q17"):
        _j.pop("t4_ok", None); _j["no_t4"] = True; _j["rtx_only"] = True


def job(id_, cfg, est_h, prio, model, **kw):
    cfg["model"] = model if cfg.get("job") == "multi" else cfg["model"]
    plan.append({"id": id_, "kind": "gpu", "est_h": est_h, "prio": prio, "cfg": cfg, "rtx_only": True, "no_t4": True,
                 "model": model, **kw})


def wq(model, tgt, seed, variants, **extra):
    return dict(BASE, model=model, target=list(tgt), seed=seed, variants=variants, **extra)


# D1-D9: Fisher-estimator study (source x estimator x shaping x closed loop), one job per (model, cell, seed)
for m, cells, seeds, h in ((Q4B, ((3, 128), (2, 64)), (0, 1, 2), 2.5), (Q17B, ((3, 128),), (0, 1, 2), 1.8),
                           (Q25, ((3, 128),), (0, 1, 2), 2.2), (L8, ((3, 128),), (0, 1), 4.5), (L32, ((3, 128),), (0,), 2.2)):
    for tgt in cells:
        for s in seeds:
            job(f"v16-fe-{SH[m]}-w{tgt[0]}g{tgt[1]}-s{s}", wq(m, tgt, s, V_FE, fisher_srcs=FSRC), h, 0 if m == Q4B else 1, m)
# D10: instruct model, GSM8K: Fisher from in-domain / mixed / true-Fisher sources, Hessian from C4 (gptq/tier = V15 rs jobs)
for s in (0, 1, 2):
    job(f"v16-gsm-q4-s{s}", wq(Q4, (3, 128), s, ["tierF__mixgsm", "tierF__gsm8k", "tierF__c4_true", "tierF__c4_skip1"],
                               fisher_srcs=["mixgsm", "gsm8k", "c4_true", "c4_skip1"], calib="c4", gsm_eval=1319,
                               gsm_max_new=2048, skip_bf16=True), 3.5, 1, Q4)
# D12: bit sets at W3 (row pruning 0, wide sets 2345/23456/2348) on Qwen3-4B-Base and Llama-3-8B
for m, s, h in ((Q4B, 0, 1.8), (Q4B, 1, 1.8), (L8, 0, 3.5)):
    job(f"v16-bs-{SH[m]}-w3g128-s{s}", wq(m, (3, 128), s, ["tier_row_fisher_234", "tier_row_fisher_0234",
                                                          "tier_row_fisher_2345", "tier_row_fisher_23456",
                                                          "tier_row_fisher_2348"], extra_tiers=[5, 6], skip_bf16=True),
        h, 2, m)
# D13: rate sweep between W2g64 and W3 (tier vs the uniform grid points at the E09 flip cliff)
for m, h in ((Q4B, 3.0), (L8, 5.0)):
    job(f"v16-rate-{SH[m]}", {"job": "multi", "jobs": {
        f"a{int(a * 100)}": wq(m, (2, 64), 0, ["tier_row_fisher_234", "tierF__c4_skip1"], fisher_srcs=["c4_skip1"],
                               budget_add_bpw=a, skip_bf16=True) for a in (0.25, 0.5, 0.75)}}, h, 2, m)
# D14/D15: reparametrised bases on Qwen3 (rotation fixed nothing on Llama? it helped: V15 E17) -- does it fix Qwen3?
for tgt, s in (((3, 128), 0), ((3, 128), 1), ((2, 64), 0)):
    job(f"v16-rot-q4b-w{tgt[0]}g{tgt[1]}-s{s}", wq(Q4B, tgt, s, ["gptq", "tier_row_fisher_234", "tierF__c4_skip1",
                                                                "tierP__50"], base="rot", fisher_srcs=["c4_skip1"],
                                                 skip_bf16=True), 2.0, 2, Q4B)
job("v16-awq-q4b-w3g128-s0", wq(Q4B, (3, 128), 0, ["awq_rtn", "gptq", "tier_row_fisher_234", "tier_row_fisher_234_rtnq"],
                                base="awq", skip_bf16=True), 2.0, 2, Q4B)
# D11: downstream zero-shot for the remedies on Qwen3-4B-Base W3g128
job("v16-zs-q4b-w3g128-s0", wq(Q4B, (3, 128), 0, ["gptq", "tier_row_fisher_234", "tierF__c4_skip1", "tierF__mixwt",
                                                  "tierP__50", "tier_row_kcal_234"], fisher_srcs=["c4_skip1", "mixwt"],
                               zeroshot=True), 3.5, 2, Q4B)
# D21: SliM-LLM baseline on Qwen3 (is the anomaly allocation-generic?)
job("v16-slim-q4b-w3g128-s0", wq(Q4B, (3, 128), 0, ["slim", "tier_row_fisher_234"], skip_bf16=True), 3.0, 3, Q4B)

ids = [j["id"] for j in plan]
assert len(ids) == len(set(ids))
json.dump(plan, open(os.path.join(HERE, "plan_v16.json"), "w"), indent=1)
v16 = [j for j in plan if j["id"].startswith("v16-")]
print(len(plan), "jobs;", len(v16), "V16 jobs,", round(sum(j["est_h"] for j in v16), 1), "est GPU-h")
