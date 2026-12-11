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

for _j in plan:                                 # Llama-3.2-3B is not staged offline (RTX = no internet): T4 x2 only
    if "-l32-" in _j["id"]:
        _j.pop("no_t4", None); _j.pop("rtx_only", None); _j["t4_only"] = True
ids = [j["id"] for j in plan]
assert len(ids) == len(set(ids))
json.dump(plan, open(os.path.join(HERE, "plan_v17.json"), "w"), indent=1)
print(len(plan), "jobs,", round(sum(j["est_h"] for j in plan), 1), "est GPU-h")
