# make_plan_v17.py — V17 wave 1 (plan "Beyond Robust Fisher", PROTOCOL_V17_W1.md): E01 parity + E02 sequence telemetry
# + E03 beta family, merged into one job per (model, cell, seed) because they share every expensive step.
#   T-jobs (W3g128, one per model x seed): fisher agg="multi" (beta 0/.25/.5/.75/1 + MoM8 + telemetry) on the C4
#     calibration set (fit), an independent C4 set (held-out fit domain), and for Q4B/L8 also n=512 nested, WikiText-2
#     train and the C4-val selection split A (diagnostic only); u_s dumps (bf16) for the CPU analyses; plans + actual NLL
#     for gptq, tier (= V16 parity, E01), beta .25/.5/.75/1, MoM8.
#   W2-jobs (W2g64): same estimators (no dump: Fisher/E do not depend on the bit cell), plans + NLL.
# Output: plan_v17.json (no credentials). Seeds are calibration replicates (PDF §14 common contract).
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
L8, Q25, Q4B, Q17B, L32 = ("unsloth/llama-3-8b", "Qwen/Qwen2.5-3B", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-1.7B-Base",
                           "unsloth/Llama-3.2-3B")
SH = {L8: "l8", Q25: "q25", Q4B: "q4b", Q17B: "q17b", L32: "l32"}
BASE = {"job": "wq", "seqlen": 2048, "nsamples": 128, "fisher_samples": 128, "fisher_det": True, "skip_bf16": True}
EST = ["b25", "b50", "b75", "b100", "mom8"]          # b0 == main pooled Fisher (proved bit-exact in test_v17)
plan = []


def job(id_, cfg, est_h, prio, model, **kw):
    plan.append({"id": id_, "kind": "gpu", "est_h": est_h, "prio": prio, "cfg": cfg, "rtx_only": True, "no_t4": True,
                 "model": model, **kw})


def wq(model, tgt, seed, variants, **extra):
    return dict(BASE, model=model, target=list(tgt), seed=seed, variants=variants, **extra)


V = ["gptq", "tier_row_fisher_234"] + [f"tierF__c4_multi__{e}" for e in EST]
# T-jobs (E01 + E02 + E03-W3)
for m, seeds, h, rich in ((Q4B, (0, 1, 2), 1.8, True), (L8, (0, 1, 2), 3.5, True), (Q25, (0, 1, 2), 1.5, False),
                          (Q17B, (0, 1, 2), 1.2, False), (L32, (0, 1, 2), 5.0, False)):
    for s in seeds:
        src = ["c4_multi", f"c4_multi_s{1000 + s}"] + (["c4_multi_n512", "wikitext2_multi", "c4A_multi"] if rich else [])
        job(f"v17-t-{SH[m]}-w3g128-s{s}", wq(m, (3, 128), s, V, fisher_srcs=src, fisher_dump=True),
            h, 0 if m in (Q4B, L8) else 1, m)
# W2-jobs (E03-W2)
for m, seeds, h in ((Q4B, (0, 1, 2), 1.5), (L8, (0, 1, 2), 3.0), (Q25, (0, 1, 2), 1.2)):
    for s in seeds:
        job(f"v17-w2-{SH[m]}-w2g64-s{s}", wq(m, (2, 64), s, V, fisher_srcs=["c4_multi"]), h, 0, m)

# E06 (I11/I12) estimator semantics — CPU Kaggle sessions (free; owner rule: everything CPU-able goes to Kaggle CPU)
for m, sh, seeds, h in (("Qwen/Qwen3-0.6B-Base", "q06b", (0, 1, 2), 1.5), (Q17B, "q17b", (0,), 4.0),
                        ("unsloth/Llama-3.2-1B", "l1b", (0,), 3.0)):
    for s in seeds:
        plan.append({"id": f"v17-e06-{sh}-s{s}", "kind": "cpu", "est_h": h, "prio": 0, "model": m,
                     "cfg": {"job": "estsem", "model": m, "seed": s, "seqlen": 128, "n_fit": 64, "n_eval": 64}})

# ================================ W2 (PROTOCOL_V17_W2.md) ================================
# All estimators are computed inside the job from the per-sequence Fisher of the same backward pass (fisher_extra),
# so no plan files have to be staged; E is fixed per job (same E for every candidate).
XE = ["trimT90", "clipT4med", "coordmed", "trimmean10", "dirmed", "drop1", "drop4", "dup1", "droprand4"]
# E10 / I07 / I08 / E04 candidates = DARQ candidate pool (selection rule and UCB regret computed on CPU afterwards)
for m, h3, h2 in ((Q4B, 1.4, 1.3), (L8, 2.8, 2.6), (Q25, 1.3, 1.2)):
    for tgt, h in (((3, 128), h3), ((2, 64), h2)):
        for s in (0, 1, 2):
            job(f"v17-c-{SH[m]}-w{tgt[0]}g{tgt[1]}-s{s}",
                wq(m, tgt, s, ["tier_row_fisher_234"] + [f"tierF__c4_multi__{e}" for e in XE],
                   fisher_srcs=["c4_multi"], fisher_extra=True), h, 0, m)
# E11 (I21) finite perturbation scale: W(a) = W_fp + a (W_q - W_fp), a in {.125,.25,.5,.75,1}, tier vs seqnorm plans
for m, tgts, seeds, h in ((Q4B, ((3, 128), (2, 64)), (0, 1), 1.6), (L8, ((3, 128), (2, 64)), (0,), 3.0)):
    for tgt in tgts:
        for s in seeds:
            V11 = ["tier_row_fisher_234", "tierF__c4_multi__b100"]
            job(f"v17-e11-{SH[m]}-w{tgt[0]}g{tgt[1]}-s{s}",
                wq(m, tgt, s, V11, fisher_srcs=["c4_multi"], alpha_variants=V11), h, 0, m)
# E09 (I17/I18) decision margins along the rate path: budget offsets around the W3g128 / W2g64 cells, seed 0
for m, h in ((Q4B, 1.2), (L8, 2.4)):
    for tgt, adds in (((3, 128), (-0.35, 0.25, 0.5, 1.0)), ((2, 64), (0.15, 0.4))):
        for a in adds:
            tag = f"{'m' if a < 0 else 'p'}{int(round(abs(a) * 100)):03d}"
            job(f"v17-e09-{SH[m]}-w{tgt[0]}g{tgt[1]}-{tag}-s0",
                wq(m, tgt, 0, ["tier_row_fisher_234"] + [f"tierF__c4_multi__{e}" for e in ("b25", "b100", "mom8")],
                   fisher_srcs=["c4_multi"], budget_add_bpw=a), h, 1, m)
# E08 (I15/I16) Hessian x Fisher factorial: GPTQ calibration {C4, WikiText-2 train} x Fisher {C4, WikiText-2} x
# {pooled, seqnorm}; W3g128, seeds 0-2. calib=c4 half: the C4-Fisher cells are the W1 T-jobs (same seed => same plan).
for m, h in ((Q4B, 1.2), (L8, 2.4), (Q25, 1.1)):
    for s in (0, 1, 2):
        job(f"v17-e08-{SH[m]}-hc4-s{s}", wq(m, (3, 128), s, ["tier_row_fisher_234"] +
            [f"tierF__wikitext2_multi__{e}" for e in ("b0", "b100")], fisher_srcs=["wikitext2_multi"]), h, 1, m)
        job(f"v17-e08-{SH[m]}-hwt-s{s}", wq(m, (3, 128), s, ["tier_row_fisher_234"] +
            [f"tierF__c4_multi__{e}" for e in ("b0", "b100")] + ["tierF__wikitext2_multi__b100"],
            calib="wikitext2", fisher_srcs=["c4_multi", "wikitext2_multi"]), h, 1, m)
# E05 (I04) nested sample scaling n = 32/128/512/2048 (calib_c4 draws are nested for a fixed seed), 5 seeds, W3g128
for m, h in ((Q4B, 2.2), (L8, 5.0)):
    for s in range(5):
        specs = [f"c4_multi_n{n}_s{1000 + s}" for n in (32, 128, 512, 2048)]
        job(f"v17-e05-{SH[m]}-s{s}", wq(m, (3, 128), s, ["tier_row_fisher_234"] +
            [f"tierF__{sp}__{e}" for sp in specs for e in ("b0", "b100")], fisher_srcs=specs), h, 0 if m == L8 else 1, m)

# W2-CPU (T9: idle Kaggle CPU sessions): E06 replicates + two more families (Qwen2.5 0.5B / 1.5B) to resolve the
# Qwen3-0.6B vs Llama-3.2-1B sign conflict (V17-A1 counter-example)
for m, sh, seeds, h in (("Qwen/Qwen3-0.6B-Base", "q06b", (3, 4), 1.5), (Q17B, "q17b", (1, 2), 4.0),
                        ("unsloth/Llama-3.2-1B", "l1b", (1, 2), 3.0), ("Qwen/Qwen2.5-0.5B", "q05b", (0, 1, 2), 1.5),
                        ("Qwen/Qwen2.5-1.5B", "q15b", (0, 1), 4.0), ("HuggingFaceTB/SmolLM2-360M", "s360", (0, 1, 2), 1.0)):
    for s in seeds:
        plan.append({"id": f"v17-e06-{sh}-s{s}", "kind": "cpu", "est_h": h, "prio": 1, "model": m,
                     "cfg": {"job": "estsem", "model": m, "seed": s, "seqlen": 128, "n_fit": 64, "n_eval": 64}})
# T4 (T9): E09 Q4B is a within-job comparison (every plan vs the tier anchor of the same job), so T4 x2 fp16 is valid
for _j in plan:
    if _j["id"].startswith(("v17-e09-q4b-", "v17-e11-q4b-", "v17-e05-q4b-")):   # within-job contrasts only
        _j.pop("no_t4", None); _j.pop("rtx_only", None); _j["t4_ok"] = True

# Longest-first (LPT) among W2 GPU jobs, so the long L8 jobs do not finish last (owner: shortest wall-clock, T8)
for _j in plan:
    if _j["kind"] == "gpu" and _j["id"].startswith(("v17-c-", "v17-e05-", "v17-e08-", "v17-e09-", "v17-e11-")):
        _j["prio"] = -3 if _j["id"].startswith("v17-e05-l8") else -2 if "-l8-" in _j["id"] and \
            _j["id"].startswith(("v17-e11-", "v17-c-")) else -1 if "-l8-" in _j["id"] or "e05" in _j["id"] else 0

for _j in plan:                                 # Llama-3.2-3B is not staged offline (RTX = no internet): T4 x2 only
    if "-l32-" in _j["id"]:
        _j.pop("no_t4", None); _j.pop("rtx_only", None); _j["t4_only"] = True

# ================================ W3 (PROTOCOL_V17_W3.md, owner approval 11/12/2026) ================================
# E12 / M3 FAR (finite-bit anchor repair) at W2: anchor = tier, 64 fit-set queries per procedure, vs two direct-swap
# hill-climbs with the same query budget; beta candidates kept so the A-selector (V17-A2) is the in-job comparator.
VW3 = ["tier_row_fisher_234"] + [f"tierF__c4_multi__{e}" for e in EST]
for m, h in ((L8, 2.4), (Q4B, 1.5)):
    for s in (0, 1, 2):
        job(f"v17-far-{SH[m]}-w2g64-s{s}", wq(m, (2, 64), s, VW3, fisher_srcs=["c4_multi"],
                                              far={"queries": 64, "pool": 64, "n_rand": 64, "verify": 8, "n_fit": 32,
                                                   "block_frac": 1e-4}), h, -3 if m == L8 else -2, m)
# E18 new-family holdout: estimator family and selection rule FROZEN (A-selector over the W1 candidates, DARQ-K2 dump at
# W3); no tuning on these models. Mistral-7B-v0.3, Qwen2.5-7B, Llama-3.1-8B; W3g128 and W2g64; seeds 0-2.
M7, Q7, L31 = "unsloth/mistral-7b-v0.3", "Qwen/Qwen2.5-7B", "unsloth/Meta-Llama-3.1-8B"
SH.update({M7: "m7", Q7: "q7", L31: "l31"})
for m in (M7, Q7, L31):
    for s in (0, 1, 2):
        job(f"v17-h-{SH[m]}-w3g128-s{s}", wq(m, (3, 128), s, V, fisher_srcs=["c4_multi", f"c4_multi_s{1000 + s}"],
                                             fisher_dump=True), 1.6, -1, m)
        job(f"v17-h-{SH[m]}-w2g64-s{s}", wq(m, (2, 64), s, V, fisher_srcs=["c4_multi"]), 1.4, -1, m)
ids = [j["id"] for j in plan]
assert len(ids) == len(set(ids))
json.dump(plan, open(os.path.join(HERE, "plan_v17.json"), "w"), indent=1)
print(len(plan), "jobs,", round(sum(j["est_h"] for j in plan), 1), "est GPU-h")
