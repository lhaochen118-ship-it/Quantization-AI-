# test_v16.py — CPU smoke of the V16 additions (alternative Fisher estimators, tempered/shrunk/clipped Fisher,
# closed-loop re-Fisher, pooled-kappa 2/3/4, generic bit sets) on tiny random models (no network).
# Run: python3 test_v16.py
import os, sys, json
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_v15 import run  # noqa: E402


def main():
    V = ["gptq", "tier_row_fisher_234", "tierF__c4", "tierF__c4_true", "tierF__c4_skip1", "tierF__c4_n6_s3",
         "tierF__oracle", "tierF__wikitext2", "tierF__c4_seqnorm", "tierF__c4_mom", "tierP__50", "tierS__50", "tierC__99", "tierM", "tier_row_kcal_234",
         "tier_refish_234", "tier_refishgm_234", "tier_row_fisher_2345"]
    for arch in ("llama", "qwen3"):
        cfg = {"job": "wq", "model": f"tiny-{arch}", "target": [3, 64], "seqlen": 64, "nsamples": 4, "fisher_samples": 2,
               "seed": 1, "tier_group": 64, "extra_tiers": [5], "variants": V, "nsamples": 8, "kappa_samples": 2,
               "fisher_srcs": ["c4", "c4_true", "c4_skip1", "c4_n6_s3", "oracle", "wikitext2", "c4_seqnorm", "c4_mom"]}
        import test_v15
        orig = test_v15.build_ns

        def build_ns(d):
            ns = orig(d)
            g = torch.Generator().manual_seed(77)
            ns["calib_wikitext2"] = lambda tok, n, L, seed=0: [torch.randint(0, 300, (L,), generator=g) for _ in range(n)]
            return ns
        test_v15.build_ns = build_ns
        try:
            files, ns = run(arch, "job_wq", cfg)
        finally:
            test_v15.build_ns = orig
        rows = {json.loads(l)["tag"]: json.loads(l) for l in files["results.jsonl"].splitlines()}
        summ = json.loads(files["summary.json"])
        diag = json.loads(files["fisher_diag.json"])
        got = {t.split("_at_")[0] for t in rows if "_at_" in t}
        skipped = {k for k, v in summ["variants"].items() if "skipped" in v}
        assert got == set(V) - {"gptq"}, (sorted(set(V) - got), skipped, summ["variants"])
        b = rows["gptq_w3g64"]["bpw"]
        for t, r in rows.items():
            if "_at_" in t:
                assert r["bpw"] <= b + 1e-9 and torch.isfinite(torch.tensor(r["ppl_wikitext2"])), (t, r)
        # spec "c4" == main Fisher (same samples, same estimator): identical allocation and diag rank corr 1
        assert abs(diag["c4"]["spearman_rows"] - 1) < 1e-9 and abs(diag["c4"]["total_ratio"] - 1) < 1e-6, diag["c4"]
        assert rows["tierF__c4_at_w3g64"]["ppl_wikitext2"] == rows["tier_row_fisher_234_at_w3g64"]["ppl_wikitext2"]
        assert diag["c4_true"]["spearman_rows"] < 1 and diag["c4_skip1"]["total_ratio"] != 1
        prov = json.loads(files["provenance.json"])
        assert any(o["true"] for o in prov["fisher_opts_log"]) and any(o["skip_first"] == 1 for o in prov["fisher_opts_log"])
        assert ns["FISHER_OPTS"] == {"skip_first": 0, "true": False, "seed": 0, "agg": "mean"}
        print(f"ok v16 {arch}:", {t.split('_at_')[0]: round(r['ppl_wikitext2'], 1) for t, r in rows.items()})
    # unknown variant names fail fast
    cfg = {"job": "wq", "model": "tiny-llama", "target": [3, 64], "seqlen": 64, "nsamples": 4, "fisher_samples": 2,
           "seed": 0, "tier_group": 64, "variants": ["gptq", "tier_row_fisher_234", "tierX__1"]}
    try:
        run("llama", "job_wq", cfg)
        raise SystemExit("unknown variant accepted")
    except AssertionError as e:
        assert "unknown variants" in str(e), e




def extra():
    import test_v15
    cfg = {"job": "wq", "model": "tiny-llama", "target": [2, 64], "seqlen": 64, "nsamples": 4, "fisher_samples": 2,
           "seed": 0, "tier_group": 64, "extra_tiers": [5, 6], "budget_add_bpw": 0.5, "skip_bf16": True,
           "variants": ["tier_row_fisher_234", "tier_row_fisher_0234", "tier_row_fisher_23456", "tier_row_fisher_2348"]}
    files, ns = test_v15.run("llama", "job_wq", cfg)
    rows = {json.loads(l)["tag"]: json.loads(l) for l in files["results.jsonl"].splitlines()}
    assert len(rows) == 4, rows.keys()
    for r in rows.values():
        assert abs(r["budget_bpw"] - r["bpw"]) < 0.6 and r["bpw"] > 2.3, r
    print("ok v16 bitsets + rate:", {t: round(r["bpw"], 3) for t, r in rows.items()})
    print("V16 EXTRA OK")
    print("V16 SMOKE OK")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "extra":
    extra()


if __name__ == "__main__" and len(sys.argv) == 1:
    main()
    extra()
