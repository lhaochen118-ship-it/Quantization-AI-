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
    # ==== V11 (PROTOCOL_V11.md, locked before running) ====
    V11 = ["rtn", "gptq", "gptq_noact", "tier_row_fisher", "tier_row_fisher_234"]
    MAIN = [[2, 32], [2, 64], [3, 128], [3, 64]]
    # (1) calibration seeds 1, 2 on the main cells of the V10 models, same accelerator + dtype as their seed 0
    for mname, short, extra in [("Qwen/Qwen3-1.7B-Base", "q17b", {"t4_only": True}),
                                ("HuggingFaceTB/SmolLM2-1.7B", "smol17", {"t4_only": True}),
                                ("Qwen/Qwen3-4B-Base", "q4b", {"no_t4": True})]:
        for seed in (1, 2):
            for b, g in MAIN:
                cfg = {"job": "wq", "model": mname, "target": [b, g], "variants": V11, "seed": seed,
                       "seqlen": 2048, "nsamples": 128}
                if short == "q4b":
                    cfg["dtype"] = "fp16"
                jobs.append({"id": f"wq-{short}-w{b}g{g}-s{seed}", "kind": "gpu", "est_h": 1.5 if short != "q4b" else 1.0,
                             "prio": 1, "cfg": cfg, **extra})
    # (2) confirmation on unseen models (bf16, RTX/L4 only, offline from private model kernels), seeds 0-2
    CONF = [[2, 32], [2, 64], [3, 128], [3, 64], [3, 32], [4, 128]]
    NEW = [("unsloth/Llama-3.2-3B", "l32"), ("Qwen/Qwen2.5-3B", "q25"), ("microsoft/Phi-3.5-mini-instruct", "phi35")]
    for mname, short in NEW:
        for seed in (0, 1, 2):
            for b, g in CONF:
                jobs.append({"id": f"wq-{short}-w{b}g{g}-s{seed}", "kind": "gpu", "est_h": 1.2, "prio": 0 if seed == 0 else 1,
                             "no_t4": True, "cfg": {"job": "wq", "model": mname, "target": [b, g], "variants": V11,
                                                    "seed": seed, "dtype": "bf16", "seqlen": 2048, "nsamples": 128}})
    # (3) secondary arm: tier variants at the target group size (tier_group = g), seed 0, fine-group cells
    for mname, short in NEW:
        for b, g in [[2, 32], [2, 64], [3, 64], [3, 32]]:
            jobs.append({"id": f"wq-{short}-w{b}g{g}-tg{g}", "kind": "gpu", "est_h": 0.8, "prio": 2, "no_t4": True,
                         "cfg": {"job": "wq", "model": mname, "target": [b, g], "seed": 0, "tier_group": g,
                                 "variants": ["tier_row_fisher", "tier_row_fisher_234"], "tag_suffix": f"_tg{g}",
                                 "dtype": "bf16", "seqlen": 2048, "nsamples": 128}})
    # (4) exploratory (PROTOCOL_V11 deviation 1, SMOL_DIAGNOSIS.md): tier {2,3,4} with GPTQ act_order OFF inside the
    #     tier path, seed 0 - tests whether SmolLM2 loses because tier is locked to act_order while the baseline is not
    for mname, short, cells, extra in [("HuggingFaceTB/SmolLM2-1.7B", "smol17", TARGETS, {"t4_only": True}),
                                       *[(m, s_, CONF, {"no_t4": True}) for m, s_ in NEW]]:
        for b, g in cells:
            cfg = {"job": "wq", "model": mname, "target": [b, g], "seed": 0, "tier_act_order": False,
                   "variants": ["tier_row_fisher_234"], "tag_suffix": "_tnoact", "seqlen": 2048, "nsamples": 128}
            if short != "smol17":
                cfg["dtype"] = "bf16"
            jobs.append({"id": f"wq-{short}-w{b}g{g}-tnoact", "kind": "gpu", "est_h": 0.8, "prio": 2, "cfg": cfg, **extra})
    # ==== V12 (PROTOCOL_V12.md, locked before running): Llama-3-8B + downstream zero-shot, seed 0 ====
    V12 = ["gptq", "gptq_noact", "tier_row_fisher_234"]
    for mname, short in NEW:                          # zero-shot on the 3B models (PPL of seed 0 re-measured)
        for b, g in [[2, 64], [3, 128]]:
            jobs.append({"id": f"wq-{short}-w{b}g{g}-zs", "kind": "gpu", "est_h": 1.0, "prio": 0, "no_t4": True,
                         "cfg": {"job": "wq", "model": mname, "target": [b, g], "variants": V12, "seed": 0,
                                 "dtype": "bf16", "seqlen": 2048, "nsamples": 128, "zeroshot": True}})
    for b, g in [[2, 64], [2, 128], [3, 128], [4, 128]]:   # scale-up: Llama-3-8B (RTX PRO 6000 only)
        jobs.append({"id": f"wq-l3b8-w{b}g{g}", "kind": "gpu", "est_h": 3.0 if [b, g] in ([2, 64], [3, 128]) else 2.0,
                     "prio": 0, "no_t4": True, "rtx_only": True,
                     "cfg": {"job": "wq", "model": "unsloth/llama-3-8b", "target": [b, g], "variants": V12, "seed": 0,
                             "dtype": "bf16", "seqlen": 2048, "nsamples": 128,
                             "zeroshot": [b, g] in ([2, 64], [3, 128])}})
    # V12 deviation 1 (after results; PROTOCOL_V12.md): W2g128 is infeasible for tier {2,3,4} -> V11 fallback set
    #   (tier_row_fisher, with the 0-bit tier) on Llama-3-8B; reference = GPTQ rows of wq-l3b8-w2g128 (same seed)
    jobs.append({"id": "wq-l3b8-w2g128-fb", "kind": "gpu", "est_h": 1.5, "prio": 0, "no_t4": True, "rtx_only": True,
                 "cfg": {"job": "wq", "model": "unsloth/llama-3-8b", "target": [2, 128], "variants": ["tier_row_fisher"],
                         "seed": 0, "dtype": "bf16", "seqlen": 2048, "nsamples": 128}})
    # ==== V13 (PROTOCOL_V13.md, locked before running). All on RTX PRO 6000 (one hardware type: needed for H-DET), ====
    # deterministic Fisher everywhere, PPL only (no zero-shot), C4 calibration unless stated.
    C13 = {"job": "wq", "dtype": "bf16", "seqlen": 2048, "nsamples": 128, "fisher_det": True, "fisher_probe": 16}
    M13 = [("Qwen/Qwen2.5-3B", "q25", [0, 1, 2], 1.0), ("unsloth/llama-3-8b", "l3b8", [0], 2.5)]
    for mname, short, seeds, h in M13:
        for b, g in [[2, 64], [3, 128]]:
            for sd in seeds:
                # H-ORTH (AWQ): AWQ-RTN vs tier with AWQ's RTN quantizer; AWQ+GPTQ vs tier(GPTQ) on AWQ weights
                jobs.append({"id": f"v13-{short}-w{b}g{g}-awq-s{sd}", "kind": "gpu", "est_h": h, "prio": 0,
                             "no_t4": True, "rtx_only": True,
                             "cfg": {**C13, "model": mname, "target": [b, g], "seed": sd, "base": "awq", "tag_suffix": "_awq",
                                     "variants": ["awq_rtn", "tier_row_fisher_234_rtnq", "gptq", "tier_row_fisher_234"]}})
                # H-ORTH (rotation): QuIP-style incoherence + GPTQ vs tier(GPTQ) on rotated weights
                jobs.append({"id": f"v13-{short}-w{b}g{g}-rot-s{sd}", "kind": "gpu", "est_h": h, "prio": 0,
                             "no_t4": True, "rtx_only": True,
                             "cfg": {**C13, "model": mname, "target": [b, g], "seed": sd, "base": "rot", "tag_suffix": "_rot",
                                     "variants": ["gptq", "tier_row_fisher_234"]}})
                # H-SLIM: SliM-LLM vs tier vs GPTQ, same calibration/eval/job (also H-DET re-run of plain tier)
                jobs.append({"id": f"v13-{short}-w{b}g{g}-slim-s{sd}", "kind": "gpu", "est_h": h * 1.5, "prio": 0,
                             "no_t4": True, "rtx_only": True,
                             "cfg": {**C13, "model": mname, "target": [b, g], "seed": sd,
                                     "variants": ["gptq", "tier_row_fisher_234", "slim"]}})
    # V-SLIM / V-AWQ validation against published Llama-3-8B numbers (WikiText2 calibration, as in those papers)
    for b, g in [[2, 128], [3, 128]]:
        jobs.append({"id": f"v13-l3b8-w{b}g{g}-val-wt2", "kind": "gpu", "est_h": 2.5, "prio": 0, "no_t4": True, "rtx_only": True,
                     "cfg": {**C13, "model": "unsloth/llama-3-8b", "target": [b, g], "seed": 0, "calib": "wikitext2",
                             "tag_suffix": "_wt2", "variants": ["gptq", "slim"]}})
    jobs.append({"id": "v13-l3b8-w3g128-val-awq-wt2", "kind": "gpu", "est_h": 1.5, "prio": 0, "no_t4": True, "rtx_only": True,
                 "cfg": {**C13, "model": "unsloth/llama-3-8b", "target": [3, 128], "seed": 0, "calib": "wikitext2",
                         "base": "awq", "tag_suffix": "_awq_wt2", "variants": ["awq_rtn"]}})
    # H-13B: Llama-2-13B, seed 0
    L13 = "unsloth/llama-2-13b"
    for b, g in [[2, 64], [3, 128]]:
        jobs.append({"id": f"v13-l2b13-w{b}g{g}-slim", "kind": "gpu", "est_h": 4.0, "prio": 0, "no_t4": True, "rtx_only": True,
                     "cfg": {**C13, "model": L13, "target": [b, g], "seed": 0,
                             "variants": ["gptq", "gptq_noact", "tier_row_fisher_234", "slim"]}})
    for b, g in [[3, 128], [4, 128]]:
        jobs.append({"id": f"v13-l2b13-w{b}g{g}-awq", "kind": "gpu", "est_h": 3.0, "prio": 0, "no_t4": True, "rtx_only": True,
                     "cfg": {**C13, "model": L13, "target": [b, g], "seed": 0, "base": "awq", "tag_suffix": "_awq",
                             "variants": ["awq_rtn", "tier_row_fisher_234_rtnq", "gptq", "tier_row_fisher_234"]}})
    jobs.append({"id": "v13-l2b13-w3g128-rot", "kind": "gpu", "est_h": 3.0, "prio": 0, "no_t4": True, "rtx_only": True,
                 "cfg": {**C13, "model": L13, "target": [3, 128], "seed": 0, "base": "rot", "tag_suffix": "_rot",
                         "variants": ["gptq", "tier_row_fisher_234"]}})
    # H-DET: two identical deterministic runs of the V12 Llama-3.2-3B W2g64 cell (tier must be bit-identical)
    for r in ("a", "b"):
        jobs.append({"id": f"v13-l32-w2g64-det-{r}", "kind": "gpu", "est_h": 0.5, "prio": 0, "no_t4": True, "rtx_only": True,
                     "cfg": {**C13, "model": "unsloth/Llama-3.2-3B", "target": [2, 64], "seed": 0,
                             "variants": ["tier_row_fisher_234"]}})
    # SPEED: Triton mixed-bit GEMV, Llama-3-8B shapes, on both GPU types
    jobs.append({"id": "v13-speed-rtx", "kind": "gpu", "est_h": 0.5, "prio": 0, "no_t4": True, "rtx_only": True,
                 "cfg": {"job": "speed", "M": [1, 8, 32], "iters": 200}})
    jobs.append({"id": "v13-speed-l4", "kind": "gpu", "est_h": 0.5, "prio": 0, "no_t4": True, "l4_only": True,
                 "cfg": {"job": "speed", "M": [1, 8, 32], "iters": 200}})
    # V13 deviation 1 (exploratory, after H-SLIM results; PROTOCOL_V13.md): tier at SliM's MEASURED bytes, W2g64,
    #   tier_group 64 (same groups as SliM) and 128 (bytes-only control); compared with the slim rows of the V13 jobs
    SLIM_BPW = {("q25", 0): 2.321735027425684, ("q25", 1): 2.3225100770288583, ("q25", 2): 2.3198956686352927,
                ("l3b8", 0): 2.338627888606145}
    MN = {"q25": ("Qwen/Qwen2.5-3B", 1.0), "l3b8": ("unsloth/llama-3-8b", 2.0)}
    for (short, sd), bb in SLIM_BPW.items():
        for tg in (64, 128):
            jobs.append({"id": f"v13d1-{short}-w2g64-tg{tg}-bs-s{sd}", "kind": "gpu", "est_h": MN[short][1], "prio": 0,
                         "no_t4": True, "rtx_only": True,
                         "cfg": {**C13, "model": MN[short][0], "target": [2, 64], "seed": sd, "tier_group": tg,
                                 "budget_bpw": bb, "tag_suffix": f"_tg{tg}_bs", "variants": ["tier_row_fisher_234"]}})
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
