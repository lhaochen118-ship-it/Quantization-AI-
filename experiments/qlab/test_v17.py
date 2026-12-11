# test_v17.py — CPU tests of the V17 additions (plan "Beyond Robust Fisher"): one-pass multi-estimator Fisher
# (agg="multi": beta family + MoM + telemetry + u_s dump), parity with the V16 seqnorm/mom/mean paths, analytic identities
# of the plan (Prop. 1 covariance identity, two-row counterexample, scale invariance, exact equal-cost top-k), and the
# tierPlan__ loader of externally computed allocations. Run: python3 test_v17.py
import os, sys, json, glob, tempfile, itertools
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis", "v17"))


def run_all(arch, job, cfg):
    """test_v15.run, but returns every output file (binary for .pt) -- the V17 dumps are torch files."""
    import test_v15
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        ns = test_v15.build_ns(d)
        model = test_v15.tiny(arch)

        def fake_load(name, dtype=None, device=None, attn="sdpa"):
            ns["configure_arch"](model)
            ns["PROV"]["model"] = {"name": name, "revision": "tiny", "dtype": str(next(model.parameters()).dtype)}
            return model, None
        g = torch.Generator().manual_seed(123)
        ns["load_model"] = fake_load
        ns["eval_windows_wikitext"] = lambda tok, L: [torch.randint(0, 300, (L,), generator=g) for _ in range(3)]
        ns["eval_windows_c4"] = lambda tok, L, nsamples=256: [torch.randint(0, 300, (L,), generator=g) for _ in range(3)]
        ns["calib_c4"] = lambda tok, n, L, seed=0: [torch.randint(0, 300, (L,), generator=torch.Generator().manual_seed(1000 + seed + i))
                                                    for i in range(n)]
        ns[job](cfg)
        files = {f: open(os.path.join(d, f), "rb" if f.endswith(".pt") else "r").read() for f in os.listdir(d)
                 if f.endswith((".json", ".jsonl", ".pt"))}
        return files, ns


def analytic():
    rng = np.random.default_rng(0)
    # Prop. 1: f0 - f1 = Cov(T, u) / E[T] with f0 = E[T u]/E[T] (pooled, normalised), f1 = E[u]
    S, d = 500, 12
    Z = rng.lognormal(size=(S, d)) * rng.pareto(1.5, size=(S, 1))
    T = Z.sum(1); U = Z / T[:, None]
    f0 = Z.sum(0) / T.sum(); f1 = U.mean(0)
    cov = ((T - T.mean())[:, None] * (U - U.mean(0))).mean(0)
    assert np.allclose(f0 - f1, cov / T.mean()), "Prop. 1 identity"
    # scale invariance: multiplying every z_s by c leaves the normalised beta-estimators' allocation unchanged
    from v17lib import beta_estimator, alloc_lagrange, topk_exact
    for b in (0, 0.25, 0.5, 1):
        a = beta_estimator(Z, T, b); c = beta_estimator(Z * 7.0, T * 7.0, b)
        assert np.allclose(a / a.sum(), c / c.sum())
    # zero-energy sequence: contributes nothing and never divides by zero
    Z2 = np.vstack([Z, np.zeros((1, d))]); T2 = Z2.sum(1)
    assert np.all(np.isfinite(beta_estimator(Z2, T2, 1.0)))
    # two-row counterexample (plan p.5): any calibration-only rule picks the same action for two targets -> one regrets
    gA, gB = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    for act in (0, 1):
        assert max(gA.max() - gA[act], gB.max() - gB[act]) >= 1.0
    # exact equal-cost top-k == Lagrangian allocation on additive gains (Prop. 3 setting)
    g = rng.random(30)
    D = np.stack([g, np.zeros(30)], 1)            # option 0: low bit (distortion g), option 1: upgrade (0)
    C = np.stack([np.zeros(30), np.ones(30)], 1)
    ch = alloc_lagrange(D, C, 7)
    assert set(np.where(ch == 1)[0]) == set(topk_exact(g, 7))
    print("ok analytic")


def multi_parity():
    import test_v15
    V = ["gptq", "tier_row_fisher_234", "tierF__c4_seqnorm", "tierF__c4_mom", "tierF__c4_multi__b0",
         "tierF__c4_multi__b50", "tierF__c4_multi__b100", "tierF__c4_multi__mom8"]
    for arch in ("llama", "qwen3"):
        cfg = {"job": "wq", "model": f"tiny-{arch}", "target": [3, 64], "seqlen": 64, "nsamples": 8, "fisher_samples": 8,
               "seed": 1, "tier_group": 64, "variants": V, "skip_bf16": True, "fisher_dump": True,
               "fisher_srcs": ["c4_seqnorm", "c4_mom", "c4_multi", "c4_multi_s1001"]}
        files, ns = run_all(arch, "job_wq", cfg)
        rows = {json.loads(l)["tag"].split("_at_")[0]: json.loads(l) for l in files["results.jsonl"].splitlines()}
        assert set(V) - {"gptq"} <= set(rows), sorted(rows)
        sd = json.loads(files["fisher_sequence_diag.json"])
        assert set(sd) == {"c4_multi", "c4_multi_s1001"}
        q = sd["c4_multi"]
        assert q["summary"]["S"] == 8 and len(q["sequences"]) == 8 and 1 <= q["summary"]["ESS"] <= 8
        for t in q["sequences"]:
            pe = t["pos_energy"]; tot = sum(pe.values())
            assert abs(tot - t["T"]) / t["T"] < 1e-6, (tot, t["T"])          # position bins partition T exactly
            assert abs(sum(t["T_by_module"].values()) - t["T"]) / t["T"] < 1e-9
        # parity: beta=1 == V16 seqnorm, mom8 == V16 mom, beta=0 == main pooled Fisher (same samples): same plans
        for a, b in (("tierF__c4_multi__b100", "tierF__c4_seqnorm"), ("tierF__c4_multi__mom8", "tierF__c4_mom"),
                     ("tierF__c4_multi__b0", "tier_row_fisher_234")):
            assert abs(rows[a]["ppl_wikitext2"] - rows[b]["ppl_wikitext2"]) < 1e-6, (a, b, rows[a]["ppl_wikitext2"], rows[b]["ppl_wikitext2"])
        diag = json.loads(files["fisher_diag.json"])
        assert diag["c4_multi__b100"]["spearman_rows"] < 1 + 1e-12
        z = sorted(k for k in files if k.startswith("fisher_seqZ__"))
        assert z == ["fisher_seqZ__c4_multi.pt", "fisher_seqZ__c4_multi_s1001.pt"], z
        import io
        dz = torch.load(io.BytesIO(files[z[0]]))
        assert dz["U"].shape == (8, sum(dz["rows"])) and dz["U"].dtype == torch.bfloat16
        assert torch.allclose(dz["U"].float().sum(1), torch.ones(8), atol=2e-2)     # u_s sums to 1 (bf16 rounding)
        assert ns["FISHER_OPTS"]["agg"] == "mean" and not ns["FISHER_TEL"]["on"] and ns["FISHER_MULTI"]["dump"] is None
        print(f"ok v17 multi {arch}:", {k: round(r["ppl_wikitext2"], 2) for k, r in rows.items()})
    return files


def plan_loader():
    import test_v15
    with tempfile.TemporaryDirectory() as td:
        cfg = {"job": "wq", "model": "tiny-llama", "target": [3, 64], "seqlen": 64, "nsamples": 4, "fisher_samples": 4,
               "seed": 0, "tier_group": 64, "variants": ["tier_row_fisher_234"], "skip_bf16": True}
        files, _ = run_all("llama", "job_wq", cfg)
        open(os.path.join(td, "plan_same.pt"), "wb").write(files["alloc_tier_row_fisher_234.pt"])
        cfg2 = dict(cfg, variants=["tier_row_fisher_234", "tierPlan__same"], plan_dir=td)
        files2, _ = run_all("llama", "job_wq", cfg2)
        rows = {json.loads(l)["tag"].split("_at_")[0]: json.loads(l) for l in files2["results.jsonl"].splitlines()}
        assert rows["tierPlan__same"]["ppl_wikitext2"] == rows["tier_row_fisher_234"]["ppl_wikitext2"], rows
        assert "plan_files" in json.loads(files2["provenance.json"])
    print("ok v17 plan loader")


def estsem():
    import test_v15
    with tempfile.TemporaryDirectory() as d:
        ns = test_v15.build_ns(d)
        model = test_v15.tiny("qwen3")

        def fake_load(name, dtype=None, device=None, attn="sdpa"):
            ns["configure_arch"](model); ns["PROV"]["model"] = {"name": name}
            return model.float(), None
        g = torch.Generator().manual_seed(1)
        ns["load_model"] = fake_load
        ns["eval_windows_c4"] = lambda tok, L, nsamples=256: [torch.randint(0, 300, (L,), generator=g) for _ in range(nsamples)]
        ns["calib_c4"] = lambda tok, n, L, seed=0: [torch.randint(0, 300, (L,), generator=g) for _ in range(n)]
        runs = []
        for cache in (True, False):                  # QL-A65: recomputed deltas must equal the cached ones
            g.manual_seed(1)
            ns["job_estsem"]({"job": "estsem", "model": "tiny", "seqlen": 32, "n_fit": 4, "n_eval": 4, "group": 32,
                              "cache_del": cache})
            runs.append(json.load(open(os.path.join(d, "estsem.json"))))
        r = runs[0]
        assert json.dumps(runs[0]["plans"], sort_keys=True) == json.dumps(runs[1]["plans"], sort_keys=True), "cache_del parity"
        assert runs[0]["agree_spearman_gain23"] == runs[1]["agree_spearman_gain23"], "cache_del parity (agree)"
        assert set(r["plans"]) == {"proxy", "tokdiag", "seqcoh", "seqcoh_true", "uniform3"}, r["plans"].keys()
        assert all(np.isfinite(v["nll"]) for v in r["plans"].values()) and len(r["agree_spearman_gain23"]) == 6
    print("ok v17 estsem")


def w2_extra():
    """V17 W2: robust / E04 estimators match their definitions; in-job variants run; alpha sweep end points."""
    import test_v15
    with tempfile.TemporaryDirectory() as d:
        ns = test_v15.build_ns(d)
        fx = ns["fisher_extra_estimators"]
    g = torch.Generator().manual_seed(5)
    Z = torch.rand(12, 40, generator=g) ** 3; Z[3] *= 50.0                  # one dominant sequence
    T = Z.double().sum(1).numpy()
    o = fx(Z, T)
    tot = Z.double().sum(0)
    assert torch.allclose(o["drop1"].double(), tot - Z[3].double(), rtol=1e-5)
    assert torch.allclose(o["dup1"].double(), tot + Z[3].double(), rtol=1e-5)
    U = Z.double() / torch.tensor(T)[:, None]
    assert torch.allclose(o["coordmed"].double(), U.median(0).values, rtol=1e-5)
    gm = o["dirmed"].double()                                                # Weiszfeld optimality: sum of unit vectors ~ 0
    r = U - gm; assert float((r / r.norm(dim=1, keepdim=True)).sum(0).norm()) < 1e-3
    q = float(np.quantile(T, 0.9)); w = np.minimum(T, q)
    assert torch.allclose(o["trimT90"].double(), (U * torch.tensor(w)[:, None]).sum(0), rtol=1e-5)
    assert set(o) == {"trimT90", "clipT4med", "coordmed", "trimmean10", "dirmed", "drop1", "drop4", "dup1", "droprand4"}
    EX = ["trimT90", "coordmed", "dirmed", "drop1", "dup1", "droprand4"]
    V = ["tier_row_fisher_234", "tierF__c4_multi__b100"] + [f"tierF__c4_multi__{e}" for e in EX]
    cfg = {"job": "wq", "model": "tiny-llama", "target": [3, 64], "seqlen": 64, "nsamples": 8, "fisher_samples": 8,
           "seed": 0, "tier_group": 64, "variants": V, "skip_bf16": True, "fisher_extra": True,
           "fisher_srcs": ["c4_multi"], "alpha_variants": ["tier_row_fisher_234"], "alpha_sweep": [0.0, 0.5]}
    files, ns = run_all("llama", "job_wq", cfg)
    rows = {json.loads(l)["tag"].split("_at_")[0]: json.loads(l) for l in files["results.jsonl"].splitlines()}
    assert set(V) <= set(rows), sorted(rows)
    a0, a1, ah = rows["tier_row_fisher_234__a0000"], rows["tier_row_fisher_234"], rows["tier_row_fisher_234__a0500"]
    fp = [json.loads(l) for l in files["results.jsonl"].splitlines() if json.loads(l)["tag"].startswith(("fp", "bf16", "fp16"))]
    if fp:
        assert abs(a0["ppl_wikitext2"] - fp[0]["ppl_wikitext2"]) < 1e-4 * fp[0]["ppl_wikitext2"], (a0, fp[0])
    assert a0["ppl_wikitext2"] != a1["ppl_wikitext2"] and ah["alpha"] == 0.5
    assert not ns["FISHER_MULTI"]["extra"]
    print("ok v17 w2 extra:", {k: round(v["ppl_wikitext2"], 3) for k, v in rows.items()})


def w3_far():
    """V17 W3 E12: GPTQ rows are independent given H (the premise of in-place FAR queries); FAR job end to end."""
    import test_v15
    with tempfile.TemporaryDirectory() as d:
        ns = test_v15.build_ns(d)
        gq = ns["gptq_quantize"]
    g = torch.Generator().manual_seed(3)
    W = torch.randn(48, 128, generator=g); X = torch.randn(512, 128, generator=g); H = X.t() @ X
    b = torch.tensor([2, 3, 4] * 16)
    q1 = gq(W, H, b, group=32); q2 = gq(W, H, (b + 1).clamp(max=4), group=32)
    same = b == (b + 1).clamp(max=4)
    assert torch.equal(q1[same], q2[same]) and not torch.equal(q1[~same], q2[~same])
    V = ["tier_row_fisher_234", "tierF__c4_multi__b100"]
    cfg = {"job": "wq", "model": "tiny-llama", "target": [3, 64], "seqlen": 64, "nsamples": 8, "fisher_samples": 8,
           "seed": 0, "tier_group": 64, "variants": V, "skip_bf16": True, "fisher_srcs": ["c4_multi"],
           "far": {"block_frac": 0.004, "pool": 8, "n_rand": 8, "queries": 12, "verify": 2, "n_fit": 4}}
    files, ns = run_all("llama", "job_wq", cfg)
    rows = {json.loads(l)["tag"].split("_at_")[0]: json.loads(l) for l in files["results.jsonl"].splitlines()}
    assert {"far", "dswap_prox", "dswap_rand"} <= set(rows), sorted(rows)
    fr = json.loads(files["far.json"])
    for k in ("far", "dswap_prox", "dswap_rand"):
        assert fr[k]["queries"] <= 12 and fr[k]["fit_gain"] <= 1e-12, (k, fr[k])
        assert rows[k]["bpw"] <= rows[k]["budget_bpw"] + 1e-9
    print("ok v17 w3 far:", {k: (fr[k]["queries"], fr[k]["accepted_pairs"], round(fr[k]["fit_gain"], 5)) for k in
                             ("far", "dswap_prox", "dswap_rand")}, {k: round(v["ppl_wikitext2"], 3) for k, v in rows.items()})


if __name__ == "__main__":
    estsem()
    analytic()
    multi_parity()
    plan_loader()
    w2_extra()
    w3_far()
    print("V17 SMOKE OK")
