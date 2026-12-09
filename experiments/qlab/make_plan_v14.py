# make_plan_v14.py — the V14 result jobs of PROTOCOL_V14.md, one entry per Kaggle GPU session -> plan_v14.json.
# Account assignment is done at launch time (not stored here: the repository is public).
import json, os
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
L70 = "NousResearch/Meta-Llama-3-70B"
Q3, L8 = "Qwen/Qwen2.5-3B", "unsloth/llama-3-8b"
CELLS = [[2, 64], [3, 128]]
COMMON = {"job": "wq", "seqlen": 2048, "nsamples": 128, "fisher_samples": 128, "fisher_det": True}
TS = {"tier_slim_groups": [64, 128], "tier_slim_tol_bpw": 0.0005}


def ref_alloc(tag):
    """V13 SliM patterns of the same cell and seed (S3/W5), inline {"li|name": [bits]}."""
    a = torch.load(os.path.join(RES, tag, "alloc_slim.pt"))
    return {k: [int(x) for x in v.tolist()] for k, v in a.items()}


def plan():
    S = []
    z = {"zeroshot": True}
    l70 = dict(COMMON, model=L70, target=[3, 128], seed=0, layered=True, eval_bs=16, zs_tok_budget=262144,
               reserve_gb=50.0, threads=16)
    S.append({"id": "v14-l70-b", "kind": "gpu", "model": L70, "zs": True, "est_h": 1.1,
              "cfg": dict(l70, variants=[], **z)})
    S.append({"id": "v14-l70-g", "kind": "gpu", "model": L70, "zs": True, "est_h": 4.0,
              "cfg": dict(l70, variants=["gptq", "tier_row_fisher_234"], skip_bf16=True, **z)})
    S.append({"id": "v14-l70-a", "kind": "gpu", "model": L70, "zs": False, "est_h": 4.0,
              "cfg": dict(l70, base="awq", tag_suffix="_awq", skip_bf16=True,
                          variants=["awq_rtn", "tier_row_fisher_234_rtnq", "gptq", "tier_row_fisher_234"])})
    S.append({"id": "v14-l70-r", "kind": "gpu", "model": L70, "zs": False, "est_h": 2.3,
              "cfg": dict(l70, base="rot", tag_suffix="_rot", skip_bf16=True, variants=["gptq", "tier_row_fisher_234"])})
    # 2-D block: reuse jobs (V13 slim/gptq/tier exist) and full jobs (Llama-3-8B seeds 1, 2)
    def cell_cfg(model, b, g, seed, full):
        c = dict(COMMON, model=model, target=[b, g], seed=seed, skip_bf16=True, **TS)
        if full:
            c["variants"] = ["slim", "gptq", "tier_row_fisher_234", "tier_slim"]
        else:
            short = "q25" if model == Q3 else "l3b8"
            c["variants"] = ["gptq", "tier_slim"]
            c["slim_ref_alloc"] = ref_alloc(f"v13-{short}-w{b}g{g}-slim-s{seed}")
        return c
    for seed in (0, 1, 2):          # Qwen2.5-3B reuse: both cells of one seed share a session (S11)
        S.append({"id": f"v14-q25-2d-s{seed}", "kind": "gpu", "model": Q3, "zs": False, "est_h": 1.5,
                  "cfg": {"job": "multi", "jobs": {f"w{b}g{g}": cell_cfg(Q3, b, g, seed, False) for b, g in CELLS}}})
    for seed in (0, 1, 2):          # Llama-3-8B: one cell per session (two 8B jobs do not fit in 96 GB)
        for b, g in CELLS:
            c = cell_cfg(L8, b, g, seed, seed > 0)
            if seed == 1 and [b, g] == [3, 128]:
                c["t1_check"] = True                     # PLAN T1 / S6
            S.append({"id": f"v14-l3b8-2d-w{b}g{g}-s{seed}", "kind": "gpu", "model": L8, "zs": False,
                      "est_h": 3.0 if seed > 0 else 2.2, "cfg": c})
    return S


if __name__ == "__main__":
    P = plan()
    json.dump(P, open(os.path.join(HERE, "plan_v14.json"), "w"), indent=1)
    print(len(P), "sessions, est", round(sum(p["est_h"] for p in P), 1), "GPU h")
    for p in P:
        print(f"  {p['id']:28s} {p['est_h']:4.1f} h  {p['cfg'].get('variants', list(p['cfg'].get('jobs', {})))}")
