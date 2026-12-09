# test_speed.py — CPU test of speed.py (job "speed"): bit-plane pack/unpack round trip, exact byte accounting,
# Triton kernel vs fp32 reference for uniform and tier (all 4 tier variants, both unpack variants, split-K / atomic
# path, M=1 GEMV path and M>1 tl.dot path), and an end-to-end tiny job_speed run (Triton and torch-fallback backends).
# Run: TRITON_INTERPRET=1 python3 test_speed.py   (Triton interpreter on CPU; needs `pip install triton`).
# Without triton only the torch parts run (QLAB_REQUIRE_TRITON=1 turns that into a failure).
import os, sys, json, tempfile, runpy

os.environ.setdefault("TRITON_INTERPRET", "1")
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def build_ns(out_dir):
    # same order as build_jobs.py: qlab.py, speed.py, jobs.py concatenated into one namespace
    os.environ["QLAB_OUT"] = out_dir
    ns = runpy.run_path(os.path.join(HERE, "qlab.py"), run_name="qlab_speed_test")
    for f in ("speed.py", "jobs.py"):
        p = os.path.join(HERE, f)
        exec(compile(open(p).read(), p, "exec"), ns)
    return ns


def have_triton():
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


def test_pack(ns):
    g0 = torch.Generator().manual_seed(0)
    for b in (2, 3, 4):
        for g in (64, 128):
            for (N, K) in ((48, 256), (80, 384), (16, 1024)):
                if K % g:
                    continue
                G = K // g
                q = torch.randint(0, 2 ** b, (N, K), generator=g0).to(torch.uint8)
                z = torch.randint(0, 2 ** b, (N, G), generator=g0).to(torch.uint8)
                s = (torch.rand(N, G, generator=g0) * 0.01 + 1e-3).half()
                P = ns["sp_pack"](q, z, s, torch.full((N,), b), g)
                q2, z2 = ns["sp_unpack"](P)
                assert torch.equal(q2, q.int()) and torch.equal(z2, z.int()), (b, g, N, K)
                # bytes: codes exactly b bits/weight; zeros b bits per (row, group) padded to whole 32-bit words
                assert P["bytes_codes"] * 8 == b * N * K, (b, P["bytes_codes"], N * K)
                zw = {2: 16, 3: None, 4: 16}
                if b == 3:
                    zb = N * 4 * (-(-G // 16) + -(-G // 32))
                else:
                    zb = N * 4 * (-(-G // zw[b])) * (1 if b == 2 else 2)
                assert P["bytes_zeros"] == zb, (b, g, P["bytes_zeros"], zb)
                assert P["bytes_scales"] == N * G * 2
                if G % 32 == 0:      # then it equals the paper's accounting qlab.row_bits_cost exactly
                    assert P["bytes"] * 8 == N * ns["row_bits_cost"](b, K, g), (b, g, N, K)
                Wd = ns["sp_dequant"](P)
                ref = (q.float() - z.float().repeat_interleave(g, 1)) * s.float().repeat_interleave(g, 1)
                assert torch.equal(Wd, ref)
    # mixed rows (tier) + exact paper bytes, and the quantizer convention matches qlab.rtn_quantize_weight
    N, K, g = 96, 512, 128
    W = torch.randn(N, K, generator=g0) * 0.02
    bits = ns["sp_tier_bits"](N, {2: 0.3, 3: 0.5, 4: 0.2}, 0)
    assert [int((bits == b).sum()) for b in (2, 3, 4)] == [29, 48, 19], bits.bincount()
    P = ns["sp_build"](W.half(), bits, g)
    q, z = ns["sp_unpack"](P)
    perm = P["perm"].long()
    assert torch.equal(torch.sort(bits)[0], bits[perm]) and P["n2"] == 29 and P["n3"] == 48 and P["n4"] == 19
    Wd = torch.empty(N, K)
    Wd[perm] = ns["sp_dequant"](P)
    Wr = ns["rtn_quantize_weight"](W.half().float(), bits, g)
    assert (Wd - Wr).abs().max() < 1e-6, (Wd - Wr).abs().max()
    exp_bits = sum(ns["row_bits_cost"](int(b), K, g) for b in bits)          # G = 4 -> zeros padded to a word
    G = K // g
    p2, p1 = (32 - 2 * G % 32) % 32, (32 - G % 32) % 32      # padding bits of one 2-bit / 1-bit zero plane row
    pad = sum({2: p2, 3: p2 + p1, 4: 2 * p2}[b] for b in bits.tolist())
    assert P["bytes"] * 8 == exp_bits + pad, (P["bytes"] * 8, exp_bits, pad)
    print("ok pack/unpack round trip b in {2,3,4}, g in {64,128}; bytes == b bits/weight; quantizer == qlab RTN")


def test_kernel(ns):
    g0 = torch.Generator().manual_seed(1)
    runner, ref_fn, relerr = ns["sp_runner"], ns["sp_ref"], ns["sp_relerr"]
    cases = [(64, 256, 64, "u"), (96, 256, 128, "u"), (200, 512, 128, "t"), (136, 256, 64, "t")]
    n = 0
    for (N, K, g, kind) in cases:
        W = (torch.randn(N, K, generator=g0) * 0.02).half()
        if kind == "u":
            Ps = [ns["sp_build"](W, torch.full((N,), b), g) for b in (2, 3, 4)]
        else:
            Ps = [ns["sp_build"](W, ns["sp_tier_bits"](N, {2: 0.4, 3: 0.35, 4: 0.25}, 3), g),
                  ns["sp_build"](W, ns["sp_tier_bits"](N, {2: 0.0, 3: 0.1, 4: 0.9}, 4), g)]
        for P in Ps:
            for M in (1, 3):
                x = torch.randn(M, K, generator=g0).half()
                ref = ref_fn(P, x)
                modes = ["fused"] if P["perm"] is None else ns["SP_TIER_MODES"]
                for mode in modes:
                    for (kc, sk, u) in (((32, 64), 1, 1), ((64, 128), 2, 0), ((32, 128), 3, 1), ((64, 64), None, 0)):
                        fn, info = runner(P, x, mode, kc, unpack=u, split_k=sk)
                        y1 = fn().clone()
                        y2 = fn()                      # second call: split-K workspace must have been re-zeroed
                        e = max(relerr(y1, ref, P, info["out_order"]), relerr(y2, ref, P, info["out_order"]))
                        assert e < 2e-3, (N, K, g, kind, M, mode, kc, sk, u, e, info)
                        exp_order = "sorted" if (P["perm"] is not None and mode in ("fused", "seg")) else "orig"
                        assert info["out_order"] == exp_order
                        if P["perm"] is None or mode.startswith("fused"):
                            assert info["launches"] == 1 + int(max(info["config"]["split"]) > 1), info
                        n += 1
                # torch fallback path gives the same answer
                for mode in (["fused"] if P["perm"] is None else ["fused_perm", "seg"]):
                    fn, info = runner(P, x, mode, backend="torch")
                    assert relerr(fn(), ref, P, info["out_order"]) < 2e-3
    print(f"ok triton kernel vs fp32 reference: {n} cases (uniform b=2/3/4, tier x 4 variants, M=1/3, split-K, unpack 0/1)")


def test_job(ns_builder, backend):
    with tempfile.TemporaryDirectory() as d:
        ns = ns_builder(d)
        cfg = {"job": "speed", "M": [1, 3], "iters": 2, "warmup": 1, "tune_iters": 1,
               "shapes": {"q": (64, 256), "k": (32, 256), "down": (64, 512)},
               "configs": [(32, 128), (64, 64)], "backend": backend,
               "tier_fracs": {"w3g128": {"q": {2: 0.5, 3: 0.25, 4: 0.25}, "k": {2: 0.1, 3: 0.5, 4: 0.4},
                                         "down": {2: 0.0, 3: 0.9, 4: 0.1}},
                              "w2g64": {"q": {2: 0.9, 3: 0.1, 4: 0.0}, "k": {2: 0.6, 3: 0.3, 4: 0.1},
                                        "down": {2: 0.8, 3: 0.15, 4: 0.05}}}}
        summ = ns["job_speed"](cfg)
        rows = [json.loads(l) for l in open(os.path.join(d, "results.jsonl"))]
        prov = json.load(open(os.path.join(d, "provenance.json")))
        lin = [r for r in rows if r["bench"] == "linear"]
        lay = [r for r in rows if r["bench"] == "layer"]
        meths = {r["method"] for r in lin}
        assert len(meths) == 12 and "fp16" in meths, meths
        assert len(lin) == 12 * 3 * 2 and len(lay) == 12 * 2, (len(lin), len(lay))
        for r in lin:
            for k in ("module", "shape", "M", "method", "ms", "bytes", "gbps", "launches", "backend"):
                assert k in r, (k, r)
            if r["method"] != "fp16":
                assert r["backend"] == backend and r["rel_err"] < 1e-2
            if r["method"].startswith("uniform"):
                b, g = int(r["method"][9]), int(r["method"][11:])
                N, K = r["shape"]
                assert r["bytes"] * 8 == N * (b * K + (K // g) * 16) + N * 4 * 8 * (
                    -(-(K // g) // 16) * (1 if b == 2 else 2) if b != 3 else -(-(K // g) // 16) + -(-(K // g) // 32))
        assert prov["backend"] == backend and prov["gpu"] == "cpu" and "max_rel_err" in prov
        assert max(prov["max_rel_err"].values()) < 1e-2
        assert set(summ["per_M"]) == {"1", "3"} and "tier_w3g128_fused/uniform_w3g128" in summ["per_M"]["1"]["ratios"]
        assert os.path.exists(os.path.join(d, "summary.json"))
        print(f"ok job_speed backend={backend}: {len(lin)} linear rows, {len(lay)} layer rows, "
              f"max rel err {max(prov['max_rel_err'].values()):.2e}")


def main():
    with tempfile.TemporaryDirectory() as d:
        ns = build_ns(d)
        assert "job_speed" in ns and "main" in ns and "job_wq" in ns
        test_pack(ns)
        if have_triton():
            test_kernel(ns)
        elif os.environ.get("QLAB_REQUIRE_TRITON") == "1":
            raise SystemExit("triton not installed (QLAB_REQUIRE_TRITON=1)")
        else:
            print("WARNING: triton not installed -> Triton kernel tests SKIPPED (torch parts only)")
    if have_triton():
        test_job(build_ns, "triton")
    test_job(build_ns, "torch")
    print("SPEED TESTS OK")


if __name__ == "__main__":
    main()
