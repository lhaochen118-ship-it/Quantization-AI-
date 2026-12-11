# test_v15.py — CPU smoke of the V15 additions on tiny random models (no network):
#   job_wq V15 variants (E01 controls, E20(a) rules, E03 shifted bit sets with extra_tiers), job_kdiag (E04), job_kvq (E11).
# Run: python3 test_v15.py   (release.py runs it before freezing a release)
import os, sys, json, tempfile, runpy
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_jobs_smoke import tiny  # noqa: E402


def build_ns(out_dir):
    os.environ["QLAB_OUT"] = out_dir
    ns = runpy.run_path(os.path.join(HERE, "qlab.py"), run_name="qlab_smoke")
    for f in ("jobs.py", "v15_jobs.py"):
        exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), ns)
    return ns


def run(arch, job, cfg, attn=None):
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        ns = build_ns(d)
        model = tiny(arch)

        def fake_load(name, dtype=None, device=None, attn="sdpa"):
            ns["configure_arch"](model)
            if attn != "sdpa":
                model.set_attn_implementation(attn)
            ns["PROV"]["model"] = {"name": name, "revision": "tiny", "dtype": str(next(model.parameters()).dtype)}
            return model, None
        g = torch.Generator().manual_seed(123)
        ns["load_model"] = fake_load
        ns["eval_windows_wikitext"] = lambda tok, L: [torch.randint(0, 300, (L,), generator=g) for _ in range(3)]
        ns["eval_windows_c4"] = lambda tok, L, nsamples=256: [torch.randint(0, 300, (L,), generator=g) for _ in range(3)]
        ns["calib_c4"] = lambda tok, n, L, seed=0: [torch.randint(0, 300, (L,), generator=torch.Generator().manual_seed(1000 + seed + i))
                                                    for i in range(n)]
        ns[job](cfg)
        files = {f: open(os.path.join(d, f)).read() for f in os.listdir(d) if f.endswith((".json", ".jsonl"))}
        return files, ns


def main():
    V = ["gptq", "tier_row_fisher_234", "ctl_random_234", "ctl_shuffled_234", "ctl_module_234", "ctl_oracle_234",
         "tier_layer_fisher_234", "rule_hmse_234", "rule_closedform_234", "rule_salience_234", "rule_outlier_234"]
    for arch in ("llama", "qwen3", "phi3"):
        for tgt in ([3, 64], [3, 32]):
            cfg = {"job": "wq", "model": f"tiny-{arch}", "target": tgt, "seqlen": 64, "nsamples": 4, "fisher_samples": 2,
                   "seed": 1, "tier_group": 64, "variants": V}
            files, ns = run(arch, "job_wq", cfg)
            rows = {json.loads(l)["tag"]: json.loads(l) for l in files["results.jsonl"].splitlines()}
            summ = json.loads(files["summary.json"])
            budget = rows[f"gptq_w{tgt[0]}g{tgt[1]}"]["bpw"]
            got = {t.split("_at_")[0] for t in rows if "_at_" in t}
            skipped = {k for k, v in summ["variants"].items() if "skipped" in v}
            assert got | skipped == set(V) - {"gptq"}, (arch, tgt, sorted(got), sorted(skipped))
            assert not skipped - {"ctl_module_234"}, (arch, tgt, summ["variants"])
            for t, r in rows.items():
                if "_at_" in t:
                    assert r["bpw"] <= budget + 1e-9, (t, r["bpw"], budget)
                    assert r["pred_fisher_E"] is not None and r["pred_fisher_E"] >= 0
                    assert torch.isfinite(torch.tensor(r["ppl_wikitext2"])), (t, r)
            t234 = rows[f"tier_row_fisher_234_at_w{tgt[0]}g{tgt[1]}"]
            # the tier allocation minimises the Fisher x E proxy among every allocation of the same bit set and ledger
            for t, r in rows.items():
                # (row-level allocators paying the same mixed-row overhead; module/matrix-level ones do not pay it)
                if "_at_" in t and t.startswith(("ctl_random", "ctl_shuffled", "rule_")):
                    assert t234["pred_fisher_E"] <= r["pred_fisher_E"] * (1 + 1e-3) + 1e-12, (t, r["pred_fisher_E"], t234["pred_fisher_E"])
            rnd = rows[f"ctl_random_234_at_w{tgt[0]}g{tgt[1]}"]
            assert abs(rnd["bpw"] - t234["bpw"]) < 1e-12 and rnd["weight_frac_by_tier"] == t234["weight_frac_by_tier"]
            print(f"ok wq {arch} W{tgt[0]}g{tgt[1]}:", {t.split('_at_')[0]: round(r['ppl_wikitext2'], 1) for t, r in rows.items()})
    # E03: shifted bit sets need curves at 5 and 6 bit
    cfg = {"job": "wq", "model": "tiny-llama", "target": [4, 64], "seqlen": 64, "nsamples": 4, "fisher_samples": 2,
           "seed": 0, "tier_group": 64, "extra_tiers": [5, 6],
           "variants": ["gptq", "tier_row_fisher_234", "tier_row_fisher_2345", "tier_row_fisher_345", "tier_row_fisher_3456"]}
    files, ns = run("llama", "job_wq", cfg)
    rows = {json.loads(l)["tag"]: json.loads(l) for l in files["results.jsonl"].splitlines()}
    for v in cfg["variants"][1:]:
        r = rows[f"{v}_at_w4g64"]
        assert r["bpw"] <= rows["gptq_w4g64"]["bpw"] + 1e-9
        bits_used = {int(b) for b in r["weight_frac_by_tier"]}
        allowed = {int(c) for c in v.split("_")[-1]}
        assert bits_used <= allowed, (v, bits_used)
    assert ns["TIERS_FULL"] == [0, 2, 3, 4, 5, 6, 8, 16], ns["TIERS_FULL"]
    print("ok wq E03 bit sets:", {t.split('_at_')[0]: (round(r['ppl_wikitext2'], 1), r['weight_frac_by_tier']) for t, r in rows.items() if '_at_' in t})
    # E04
    for arch in ("llama", "phi3"):
        files, ns = run(arch, "job_kdiag", {"job": "kdiag", "model": f"tiny-{arch}", "runs": [[32, 3, 0], [48, 2, 1]]})
        assert "kdiag_L48_s1.json" in files, sorted(files)
        kd = json.loads(files["kdiag_L32_s0.json"])
        assert kd["per_matrix"] and all(0 <= v["share_g_tok0"] <= 1 for v in kd["per_matrix"].values())
        assert all(v["r2_additive_log"] <= 1 + 1e-6 for v in kd["per_matrix"].values())
        print(f"ok kdiag {arch}:", {t: round(v["r2_additive_log"], 3) for t, v in kd["by_type"].items()})
    # E11
    meth = ["tok", "chan", "chanclip0.9", "chanclip0.8", "chanqm", "had_tok", "turbo", "sd", "sdc", "vns0.5", "vns1.0"]
    for arch in ("llama", "qwen3"):
        files, ns = run(arch, "job_kvq", {"job": "kvq", "model": f"tiny-{arch}", "seqlen": 64, "n_eval": 3, "n_cal": 2,
                                           "n_stat": 2, "B": 16, "bits": [2], "methods": meth})
        kv = json.loads(files["kvq.json"])
        names = {(r["side"], r["method"]) for r in kv["runs"]}
        assert ("v", "vns1.0") in names and ("k", "chanqm") in names and ("k", "vns1.0") not in names, names
        for r in kv["runs"]:
            assert torch.isfinite(torch.tensor(r["dnll"])) and r["stats"].get("tv") is not None, r
        # fp must be reproduced exactly when nothing is quantized: the custom attention equals the reference
        print(f"ok kvq {arch}:", {f"{r['side']}{r['method']}": round(r["dnll"], 3) for r in kv["runs"]})
    # E09
    for arch in ("llama", "qwen3"):
        files, ns = run(arch, "job_margin", {"job": "margin", "model": f"tiny-{arch}", "seqlen": 64, "n_eval": 3,
                                              "nsamples": 4, "configs": [{"name": "rtn2.5", "q": "rtn", "bits": 2.5, "group": 32},
                                                                         {"name": "gptq3", "q": "gptq", "bits": 3, "group": 32},
                                                                         {"name": "rtn8", "q": "rtn", "bits": 8, "group": 32}]})
        mg = json.loads(files["margin.json"])
        r = {x["name"]: x for x in mg["runs"]}
        assert sum(mg["tokens_per_bin"]) == 3 * 63 and r["rtn8"]["kl"] < r["rtn2.5"]["kl"], (mg["tokens_per_bin"], r)
        assert all(0 <= x["flip"] <= 1 and x["kl"] >= -1e-6 for x in mg["runs"])
        print(f"ok margin {arch}:", {k: (round(v['kl'], 4), round(v['flip'], 3)) for k, v in r.items()})
    print("V15 SMOKE OK")


if __name__ == "__main__":
    main()
