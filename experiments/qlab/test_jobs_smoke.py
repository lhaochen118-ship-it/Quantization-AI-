# test_jobs_smoke.py — end-to-end CPU smoke of job_wq on tiny random models of every supported architecture
# (qwen3, llama, qwen2, phi3 with fused qkv/gate_up). Exercises: arch configuration, calibration seed, in-job
# gptq_noact, tier_group != 128, byte-budget feasibility (tier bpw <= uniform budget), result/summary files.
# Data loaders are replaced by random token windows (no network). Run: python3 test_jobs_smoke.py
import os, sys, json, tempfile, runpy
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def build_ns(out_dir):
    os.environ["QLAB_OUT"] = out_dir
    ns = runpy.run_path(os.path.join(HERE, "qlab.py"), run_name="qlab_smoke")
    src = open(os.path.join(HERE, "jobs.py")).read()
    exec(compile(src, "jobs.py", "exec"), ns)
    return ns


def tiny(arch):
    import transformers as T
    common = dict(vocab_size=300, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    if arch == "qwen3":
        m = T.Qwen3ForCausalLM(T.Qwen3Config(head_dim=32, **common))
    elif arch == "llama":
        m = T.LlamaForCausalLM(T.LlamaConfig(**common))
    elif arch == "qwen2":
        m = T.Qwen2ForCausalLM(T.Qwen2Config(**common))
    elif arch == "phi3":
        m = T.Phi3ForCausalLM(T.Phi3Config(pad_token_id=0, **common))
    else:
        raise ValueError(arch)
    m.eval(); m.config.use_cache = False
    return m


class ByteTok:                     # stand-in tokenizer for the zero-shot path (ids = bytes mod vocab)
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        class R:
            pass
        r = R(); r.input_ids = [b % 300 for b in text.encode()]
        return r


def run(arch, cfg, zs_docs=None, offload=None):
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        ns = build_ns(d)
        model = tiny(arch)

        def fake_load(name, dtype=None, device=None, attn="sdpa"):
            ns["configure_arch"](model)
            ns["PROV"]["model"] = {"name": name, "revision": "tiny", "dtype": str(next(model.parameters()).dtype)}
            return model, (ByteTok() if zs_docs else None)
        g = torch.Generator().manual_seed(123)
        if zs_docs:
            ns["zs_docs"] = zs_docs
        ns["load_model"] = fake_load

        def fake_layered(name, dev, **k):        # V14: the same tiny model behind the offload engine
            m, t = fake_load(name)
            ns["offload_model"](m, dev, offload)
            return m, t
        ns["load_model_layered"] = fake_layered
        ns["eval_windows_wikitext"] = lambda tok, L: [torch.randint(0, 300, (L,), generator=g) for _ in range(3)]
        ns["eval_windows_c4"] = lambda tok, L, nsamples=256: [torch.randint(0, 300, (L,), generator=g) for _ in range(3)]
        seen = {}

        def fake_calib(tok, n, L, seed=0):
            seen["seed"] = seed
            gg = torch.Generator().manual_seed(1000 + seed)
            return [torch.randint(0, 300, (L,), generator=gg) for _ in range(n)]
        ns["calib_c4"] = fake_calib
        ns["calib_wikitext2"] = lambda tok, n, L, seed=0: (seen.__setitem__("wt2", True), fake_calib(tok, n, L, seed))[1]
        ns["job_wq"](cfg)
        rows = [json.loads(l) for l in open(os.path.join(d, "results.jsonl"))]
        summ = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
        prov = dict(ns["PROV"])
        return rows, summ, prov, seen


def main():
    base = {"job": "wq", "target": [3, 64], "seqlen": 64, "nsamples": 4, "fisher_samples": 2,
            "variants": ["rtn", "gptq", "gptq_noact", "tier_row_fisher", "tier_row_fisher_234"]}
    for arch in ("qwen3", "llama", "qwen2", "phi3"):
        for extra in ({"seed": 2}, {"seed": 1, "tier_group": 64}):
            cfg = dict(base, model=f"tiny-{arch}", **extra)
            rows, summ, prov, seen = run(arch, cfg)
            tags = {r["tag"]: r for r in rows}
            assert seen["seed"] == extra["seed"] and prov["calib_seed"] == extra["seed"], (seen, prov.get("calib_seed"))
            assert prov["tier_group"] == extra.get("tier_group", 128)
            assert prov["arch"]["model_type"] == arch, prov["arch"]
            for t in ("bf16", "rtn_w3g64", "gptq_w3g64", "gptq_w3g64_noact",
                      "tier_row_fisher_at_w3g64", "tier_row_fisher_234_at_w3g64"):
                assert t in tags, (arch, extra, t, sorted(tags))
                assert torch.isfinite(torch.tensor(tags[t]["ppl_wikitext2"])), (t, tags[t])
            assert tags["gptq_w3g64"]["act_order"] is True and tags["gptq_w3g64_noact"]["act_order"] is False
            budget = tags["gptq_w3g64"]["bpw"]
            for t in ("tier_row_fisher_at_w3g64", "tier_row_fisher_234_at_w3g64"):
                assert tags[t]["bpw"] <= budget + 1e-9, (arch, extra, t, tags[t]["bpw"], budget)
            print(f"ok {arch:5s} {extra}: " + " ".join(f"{t.split('_at_')[0]}={tags[t]['ppl_wikitext2']:.1f}"
                                                         for t in tags))
    # V11 secondary arm: tier variants only (no GPTQ refs in the job), tier_group = target g, suffixed tags
    for arch in ("llama", "phi3"):
        cfg = dict(base, model=f"tiny-{arch}", seed=0, tier_group=64, tag_suffix="_tg64",
                   variants=["tier_row_fisher", "tier_row_fisher_234"])
        rows, summ, prov, seen = run(arch, cfg)
        tags = {r["tag"]: r for r in rows}
        for t in ("tier_row_fisher_at_w3g64_tg64", "tier_row_fisher_234_at_w3g64_tg64"):
            assert t in tags and torch.isfinite(torch.tensor(tags[t]["ppl_wikitext2"])), (arch, t, sorted(tags))
        assert not any(t.startswith("gptq") for t in tags), sorted(tags)
        print(f"ok {arch:5s} tier-only tg64: {sorted(tags)}")
    # exploratory arm: tier path with GPTQ act_order off (SMOL_DIAGNOSIS): runs and is recorded
    cfg = dict(base, model="tiny-llama", seed=0, tier_act_order=False, tag_suffix="_tnoact", variants=["tier_row_fisher_234"])
    rows, summ, prov, seen = run("llama", cfg)
    tags = {r["tag"]: r for r in rows}
    assert prov["tier_act_order"] is False and "tier_row_fisher_234_at_w3g64_tnoact" in tags, (prov.get("tier_act_order"), sorted(tags))
    print("ok llama tier_act_order=False:", tags["tier_row_fisher_234_at_w3g64_tnoact"]["ppl_wikitext2"])
    # V12: zero-shot path inside job_wq (scorer itself is checked against lm-eval in ZS_CHECK.md)
    fake = {"arc_easy": [([("Question: a?\nAnswer:", " yes"), ("Question: a?\nAnswer:", " no")], 1, ["yes", "no"])] * 3,
            "winogrande": [([("Tom put _", " here."), ("Ann put _", " here.")], 0, ["Tom put", "Ann put"])] * 2,
            "lambada_openai": [([("the cat sat on the", " mat")], 0, ["mat"])] * 2}
    cfg = dict(base, model="tiny-llama", seed=0, variants=["gptq", "tier_row_fisher_234"], zeroshot=True,
               zeroshot_tasks=list(fake))
    rows, summ, prov, seen = run("llama", cfg, zs_docs=lambda t: fake[t])
    for r in rows:
        assert set(r["zeroshot"]) == set(fake), r.get("zeroshot")
        assert r["zeroshot"]["arc_easy"]["n"] == 3 and "acc_norm" in r["zeroshot"]["arc_easy"]
        assert "acc_norm" not in r["zeroshot"]["winogrande"] and "ppl" in r["zeroshot"]["lambada_openai"]
    print("ok llama zeroshot:", {r["tag"]: r["zeroshot"]["arc_easy"]["acc"] for r in rows})
    # V13: AWQ base (official RTN quantizer + tier with the AWQ RTN quantizer + GPTQ/tier on AWQ weights),
    # deterministic Fisher + reproducibility probe, WikiText2 calibration
    for arch in ("llama", "qwen2"):
        cfg = dict(base, model=f"tiny-{arch}", seed=0, base="awq", fisher_det=True, fisher_probe=2, calib="wikitext2",
                   tag_suffix="_awq", variants=["awq_rtn", "gptq", "tier_row_fisher_234", "tier_row_fisher_234_rtnq"])
        rows, summ, prov, seen = run(arch, cfg)
        tags = {r["tag"]: r for r in rows}
        assert seen.get("wt2") and prov["calib_source"] == "wikitext2" and prov["base"] == "awq", prov
        assert prov["fisher_det"] is True and prov["fisher_probe"]["identical"] is True, prov["fisher_probe"]
        assert len(prov["awq_ratios"]) == 2, prov.get("awq_ratios")
        for t in ("awq_rtn_w3g64_awq", "gptq_w3g64_awq", "tier_row_fisher_234_at_w3g64_awq", "tier_row_fisher_234_rtnq_at_w3g64_awq"):
            assert t in tags and torch.isfinite(torch.tensor(tags[t]["ppl_wikitext2"])), (arch, t, sorted(tags))
        bud = tags["awq_rtn_w3g64_awq"]["bpw"]
        assert bud < tags["gptq_w3g64_awq"]["bpw"], (bud, tags["gptq_w3g64_awq"]["bpw"])   # no act-order index charged
        assert tags["tier_row_fisher_234_rtnq_at_w3g64_awq"]["bpw"] <= bud + 1e-9, (tags["tier_row_fisher_234_rtnq_at_w3g64_awq"]["bpw"], bud)
        print(f"ok {arch} awq base: " + " ".join(f"{t}={tags[t]['ppl_wikitext2']:.1f}" for t in tags))
    # V13: rotation base (QuIP-style incoherence around GPTQ) for both GPTQ and tier
    cfg = dict(base, model="tiny-qwen2", seed=1, base="rot", tag_suffix="_rot", variants=["gptq", "tier_row_fisher_234"])
    rows, summ, prov, seen = run("qwen2", cfg)
    tags = {r["tag"]: r for r in rows}
    assert prov["base"] == "rot" and {"gptq_w3g64_rot", "tier_row_fisher_234_at_w3g64_rot"} <= set(tags), sorted(tags)
    print("ok qwen2 rot base:", {t: round(tags[t]["ppl_wikitext2"], 1) for t in tags})
    # V13: SliM-LLM reproduction (W2, g32 so that the activation-aware group search has candidates)
    cfg = dict(base, model="tiny-llama", seed=0, target=[2, 32], variants=["gptq", "slim"])
    rows, summ, prov, seen = run("llama", cfg)
    tags = {r["tag"]: r for r in rows}
    assert "slim_w2g32" in tags and torch.isfinite(torch.tensor(tags["slim_w2g32"]["ppl_wikitext2"])), sorted(tags)
    assert abs(tags["slim_w2g32"]["bpw"] - tags["gptq_w2g32"]["bpw"]) < 0.2, (tags["slim_w2g32"]["bpw"], tags["gptq_w2g32"]["bpw"])
    print("ok llama slim:", {t: (round(tags[t]["ppl_wikitext2"], 1), round(tags[t]["bpw"], 3)) for t in tags})
    # V13 deviation 1: explicit byte budget override (tier g64 at SliM's measured bytes)
    cfg = dict(base, model="tiny-llama", seed=0, target=[2, 32], tier_group=32, budget_bpw=3.0, tag_suffix="_bs",
               variants=["tier_row_fisher_234"])
    rows, summ, prov, seen = run("llama", cfg)
    tags = {r["tag"]: r for r in rows}
    t = "tier_row_fisher_234_at_w2g32_bs"
    assert prov["budget_bpw_override"] == 3.0 and t in tags and 2.79 < tags[t]["bpw"] <= 3.0 + 1e-9, (prov.get("budget_bpw_override"), tags.get(t))
    print("ok budget override:", tags[t]["bpw"])
    # V14 WP2: the 70B job configs (L70-B/G/A/R shapes) through job_wq with the offload engine must give exactly the
    # same results as the resident model (per-row results incl. zero-shot; timings excluded)
    fake = {"arc_easy": [([("Question: a?\nAnswer:", " yes"), ("Question: a?\nAnswer:", " no")], 1, ["yes", "no"])] * 3}
    v14 = {"B": dict(variants=[]),
           "G": dict(variants=["gptq", "tier_row_fisher_234"], skip_bf16=True),
           "A": dict(variants=["awq_rtn", "tier_row_fisher_234_rtnq", "gptq", "tier_row_fisher_234"], base="awq",
                     skip_bf16=True, tag_suffix="_awq", zeroshot=False),
           "R": dict(variants=["gptq", "tier_row_fisher_234"], base="rot", skip_bf16=True, tag_suffix="_rot", zeroshot=False)}
    drop = {"eval_s", "quant_s", "zeroshot_s", "peak_mem_gb", "alloc_s", "s"}
    for name, extra in v14.items():
        cfg = dict(dict(base, model="tiny-llama", seed=0, fisher_det=True, eval_bs=2, zs_tok_budget=64, zeroshot=True,
                        zeroshot_tasks=["arc_easy"]), **extra)
        res = []
        for off in (None, 1):
            c = dict(cfg, layered=off is not None)
            rows, summ, prov, seen = run("llama", c, zs_docs=lambda t: fake[t], offload=off)
            res.append([{k: v for k, v in r.items() if k not in drop} for r in rows])
            if off is not None:
                assert prov["offload"]["n_resident"] == 1, prov.get("offload")
        assert res[0] == res[1] and len(res[0]) == len(extra["variants"]) + (0 if extra.get("skip_bf16") else 1), (name, res)
        print(f"ok V14 70B-shape job {name} offload == resident: {[r['tag'] for r in res[0]]}")
    # V14 T1 check (S6): runs inside job_wq, one matrix at a time, restores weights exactly (later results unchanged)
    cfg = dict(base, model="tiny-llama", seed=0, fisher_det=True, variants=["gptq", "tier_row_fisher_234"])
    r0 = run("llama", cfg)[0]
    rows, summ, prov, seen = run("llama", dict(cfg, t1_check=True, t1_windows=2))
    t1 = prov["t1_check"]
    assert set(t1) >= {"spearman_rho", "cross_row_share_median", "pass_rho"} and -1 <= t1["spearman_rho"] <= 1, t1
    assert [r["ppl_wikitext2"] for r in rows] == [r["ppl_wikitext2"] for r in r0], "T1 check changed later results"
    print("ok V14 T1 check:", {k: t1[k] for k in ("spearman_rho", "cross_row_share_median")})
    print("JOBS SMOKE OK")


if __name__ == "__main__":
    main()
