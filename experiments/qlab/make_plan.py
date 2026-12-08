# make_plan.py — the full Step-5 pilot plan (V10) as a job list for orchestrate.py.
import json, os, random, itertools

TIER_VARIANTS = ["rtn", "gptq", "tier_row_fisher", "tier_row_mse", "tier_layer_fisher", "tier_row_fisher_234", "tier_row_kcal", "tier_layer_kcal"]
TARGETS = [[2, 128], [2, 64], [2, 32], [3, 128], [3, 64], [3, 32], [4, 128]]
KV_CONFIGS = lambda b: ([["tok", "fp", b], ["chan", "fp", b], ["sd", "fp", b], ["dct", "fp", b], ["topk", "fp", b],
                         ["fp", "tok", b], ["fp", "sd", b], ["fp", "dct", b], ["fp", "topk", b],
                         ["tok", "tok", b], ["chan", "tok", b], ["chan", "sd", b], ["chan", "dct", b],
                         ["chan", "topk", b], ["sd", "sd", b], ["dct", "dct", b]])
CTX_CONFIGS = [["tok", "tok", 2], ["tok", "tok", 3], ["tok", "tok", 4], ["chan", "tok", 2], ["chan", "tok", 3],
               ["chan", "sd", 2], ["fp", "sd", 2], ["fp", "tok", 2], ["fp", "dct", 2], ["chan", "dct", 2]]


def plan():
    jobs = []
    # ---- FORQ / SEA-lite / X-B (reasoning) ----
    runs = lambda b: [[b, c] for c in ["c4", "onpolicy", "forq_fisher", "random_perm", "margin_c08"]]
    for b in [3, 4]:
        jobs.append({"id": f"forq-q17-w{b}", "kind": "gpu", "est_h": 3.0, "prio": 0,
                     "cfg": {"job": "forq", "model": "Qwen/Qwen3-1.7B", "runs": runs(b), "max_new": 1024,
                             "n_traces": 1200, "nsamples": 128}})
    jobs.append({"id": "forq-q4-w3", "kind": "gpu", "est_h": 5.0, "prio": 3,
                 "cfg": {"job": "forq", "model": "Qwen/Qwen3-4B", "runs": runs(3), "max_new": 1024,
                         "n_traces": 1200, "nsamples": 128}})
    # ---- WQ: tiered waterfilling x PGRE x baselines ----
    for mname, short, est, pr in [("Qwen/Qwen3-1.7B-Base", "q17b", 1.2, 1), ("HuggingFaceTB/SmolLM2-1.7B", "smol17", 1.2, 2),
                                  ("Qwen/Qwen3-4B-Base", "q4b", 2.5, 3)]:
        for b, g in TARGETS:
            jobs.append({"id": f"wq-{short}-w{b}g{g}", "kind": "gpu", "est_h": est, "prio": pr,
                         "cfg": {"job": "wq", "model": mname, "target": [b, g], "variants": TIER_VARIANTS,
                                 "seqlen": 2048, "nsamples": 128}})
    # ---- supplements: wq jobs that started before the robust kappa (kcal) existed run only the kcal variants ----
    sup = os.environ.get("QLAB_KCAL_SUPPLEMENT")
    if sup and os.path.exists(sup):
        base = {x["id"]: x for x in jobs}
        for jid in json.load(open(sup)):
            if jid in base:
                c = dict(base[jid]["cfg"]); c["variants"] = ["tier_row_kcal", "tier_layer_kcal"]
                jobs.append({"id": jid + "-kcal", "kind": "gpu", "est_h": base[jid]["est_h"] * 0.6, "prio": 4, "cfg": c})
    # ---- q4b re-run on RTX PRO 6000 (A20): the T4 q4b jobs spend 4.8 h on kappa per worker and were SIGKILLed after 7 h.
    # Main contenders only (kcal never beat GPTQ in the 14 q17b/smol17 cells; row_mse collapses everywhere); fp16 forced
    # so every q4b number (incl. the T4 noact baselines) shares one dtype. Merged into the cell by analyze.py ("-rtx").
    for b, g in TARGETS:
        jobs.append({"id": f"wq-q4b-w{b}g{g}-rtx", "kind": "gpu", "est_h": 2.0, "prio": 0,
                     "cfg": {"job": "wq", "model": "Qwen/Qwen3-4B-Base", "target": [b, g], "dtype": "fp16",
                             "variants": ["rtn", "gptq", "tier_row_fisher", "tier_layer_fisher", "tier_row_fisher_234"],
                             "seqlen": 2048, "nsamples": 128}})
    # ---- KV: sigma-delta / causal block-DCT / KIVI-style / topk control ----
    for mname, short, bits_list in [("Qwen/Qwen3-1.7B-Base", "q17b", [2, 3, 4]), ("HuggingFaceTB/SmolLM2-1.7B", "smol17", [2, 3])]:
        for b in bits_list:
            jobs.append({"id": f"kv-{short}-b{b}", "kind": "gpu", "est_h": 1.0, "prio": 1 if short == "q17b" else 2,
                         "cfg": {"job": "kv", "model": mname, "configs": KV_CONFIGS(b), "seqlen": 2048, "B": 128, "k_hi": 8}})
    # ---- KV follow-up: clipped sigma-delta (sdc) tests the mechanism found in kv-q17b-b2 (sink-token error
    #      propagation makes plain sd explode on K). Same protocol as the main KV jobs.
    for mname, short, bits_list in [("Qwen/Qwen3-1.7B-Base", "q17b", [2, 3, 4]), ("HuggingFaceTB/SmolLM2-1.7B", "smol17", [2, 3])]:
        confs = [c for b in bits_list for c in (["sdc", "fp", b], ["fp", "sdc", b], ["chan", "sdc", b])]
        jobs.append({"id": f"kv-{short}-sdc", "kind": "gpu", "est_h": 1.5, "prio": 1,
                     "cfg": {"job": "kv", "model": mname, "configs": confs, "seqlen": 2048, "B": 128, "k_hi": 8}})
    jobs.append({"id": "kv-q17b-ctx8k", "kind": "gpu", "est_h": 1.5, "prio": 1,
                 "cfg": {"job": "kv", "model": "Qwen/Qwen3-1.7B-Base", "configs": CTX_CONFIGS, "seqlen": 8192,
                         "B": 128, "k_hi": 8}})
    # ---- GPTQ-baseline diagnostics: on SmolLM2-1.7B W3g128 (T4, fp16) GPTQ came out worse than RTN
    #      (wt2 22.67 vs 18.67). Isolate numerics (fp32) vs. act_order vs. damping before trusting the baseline.
    for suf, extra in [("fp32", {"dtype": "fp32"}), ("noact", {"act_order": False}), ("damp10", {"percdamp": 0.1})]:
        jobs.append({"id": f"diag-gptq-smol17-w3g128-{suf}", "kind": "gpu", "est_h": 0.6, "prio": 0,
                     "cfg": {"job": "wq", "model": "HuggingFaceTB/SmolLM2-1.7B", "target": [3, 128],
                             "variants": ["rtn", "gptq"], "seqlen": 2048, "nsamples": 128, "tag_suffix": "_" + suf,
                             **extra}})
    # ---- GPTQ without act_order as a second baseline for every WQ cell (diag showed act_order hurts SmolLM2 W3g128:
    #      22.67 -> 12.07); tier methods are then compared against the stronger of the two GPTQ settings.
    for mname, short, est in [("Qwen/Qwen3-1.7B-Base", "q17b", 0.4), ("HuggingFaceTB/SmolLM2-1.7B", "smol17", 0.4),
                              ("Qwen/Qwen3-4B-Base", "q4b", 0.8)]:
        for b, g in TARGETS:
            jobs.append({"id": f"wq-{short}-w{b}g{g}-gptqnoact", "kind": "gpu", "est_h": est, "prio": 3,
                         "cfg": {"job": "wq", "model": mname, "target": [b, g], "variants": ["gptq"], "act_order": False,
                                 "tag_suffix": "_noact", "seqlen": 2048, "nsamples": 128}})
    # ---- CNRG on CPU: singles, all pairs, random subsets (sizes 4, 8) ----
    L = 28
    items = [[]] + [[i] for i in range(L)] + [list(p) for p in itertools.combinations(range(L), 2)]
    rng = random.Random(0)
    for k in (4, 8):
        for _ in range(20):
            items.append(sorted(rng.sample(range(L), k)))
    n_shards = 30
    for s in range(n_shards):
        jobs.append({"id": f"cnrg-q06b-s{s:02d}", "kind": "cpu", "est_h": 0.7, "prio": 0,
                     "cfg": {"job": "cnrg", "model": "Qwen/Qwen3-0.6B-Base", "bits": 3, "seqlen": 512,
                             "n_windows": 16, "items": items[s::n_shards]}})
    return jobs


if __name__ == "__main__":
    j = plan()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json")
    json.dump(j, open(out, "w"), indent=1)
    g = [x for x in j if x["kind"] == "gpu"]; c = [x for x in j if x["kind"] == "cpu"]
    print(f"{len(g)} GPU jobs (est {sum(x['est_h'] for x in g):.1f} GPU-h), {len(c)} CPU jobs (est {sum(x['est_h'] for x in c):.1f} CPU-h)")
