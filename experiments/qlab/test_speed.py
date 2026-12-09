# test_speed.py — CPU test of speed.py (job "speed"): bit-plane pack/unpack round trip, exact byte accounting,
# Triton kernel vs fp32 reference for uniform and tier (all 4 tier variants, both unpack variants, split-K / atomic
# path, M=1 GEMV path and M>1 tl.dot path), and an end-to-end tiny job_speed run (Triton and torch-fallback backends).
# V14: tier_dispatch (qgemm_tier) bit-exact vs the fp32 reference (split boundary tiles, all-one-tier, empty tier,
# perm scatter), block table, tier storage, equal-bytes counts, tile_align (exact vs brute force), a tiny bench_v14 run,
# and a PTX compile of qgemm_tier for sm_89/sm_120 (no GPU needed).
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


# ------------------------------------------------------------------------------------------------ V14: tier_dispatch
def test_block_table(ns):
    bt, cdiv = ns["sp_block_table"], lambda a, b: -(-a // b)
    cases = [((45, 100, 55), 32), ((0, 96, 0), 32), ((70, 0, 58), 64), ((64, 32, 32), 32), ((0, 0, 7), 16),
             ((1, 1, 1), 128), ((300, 5, 211), 64), ((128, 0, 0), 128), ((13, 77, 0), 32)]
    for counts, BN in cases:
        N = sum(counts)
        t = bt(counts, BN)
        assert t.dtype == torch.int32 and t.shape[1] == 4
        starts = [0, counts[0], counts[0] + counts[1]]
        covered = torch.zeros(N, dtype=torch.int64)
        for bits, ti, nr, r0 in t.tolist():
            bi = bits - 2
            assert bits in (2, 3, 4) and 1 <= nr <= BN, (counts, BN, bits, nr)
            # tile = sub-matrix columns [ti*BN, ti*BN+nr) of tier `bits` = global sorted rows [r0, r0+nr): uniform bits
            assert r0 == starts[bi] + ti * BN and ti * BN + nr <= counts[bi], (counts, BN, bits, ti, nr, r0)
            covered[r0:r0 + nr] += 1
        assert bool((covered == 1).all()), (counts, BN)          # every sorted row exactly once
        assert t.shape[0] == sum(cdiv(n, BN) for n in counts)
        assert t.shape[0] <= cdiv(N, BN) + 2, (counts, BN)       # <= 2 extra programs vs the uniform grid
        assert int((t[:, 2] < BN).sum()) <= 3                     # <= 3 partial tiles (2 boundaries + tail)
        if all(n % BN == 0 for n in counts):
            assert t.shape[0] == N // BN and int((t[:, 2] < BN).sum()) == 0
    # tier storage: padded sub-matrices hold exactly the planes of P; bytes == P's ledger bytes
    g0 = torch.Generator().manual_seed(5)
    P = ns["_v14_exact_packed"]((20, 33, 11), 256, 64, g0, torch.device("cpu"))
    T = ns["sp_build_tiers"](P)
    assert T["bytes"] == P["bytes"] and T["bytes_alloc"] >= P["bytes"]
    for b, (s, e, pl) in {2: (0, 20, None), 3: (20, 53, "B"), 4: (53, 64, "C")}.items():
        d = T["tier"][b]
        assert d["ld"] % 16 == 0 and d["n"] == e - s
        assert torch.equal(d["A"][:, :d["n"]], P["A"][:, s:e]) and torch.equal(d["S"][:, :d["n"]], P["S"][:, s:e])
        assert int(d["A"][:, d["n"]:].abs().sum()) == 0
        if pl:
            assert torch.equal(d["P2"][:, :d["n"]], P[pl]) and torch.equal(d["Z2"][:, :d["n"]], P["Z" + pl])
    print(f"ok block table: {len(cases)} cases (cover once, uniform bits, <= 2 extra programs); tier storage == P planes")


def test_tier_dispatch_exact(ns):
    """qgemm_tier (interpreter) BIT-EXACT vs the fp32 reference dequant matmul: data with exact arithmetic (small
    integer x, codes, power-of-two scales) so every summation order gives the same fp32 value -> same fp16 bits."""
    g0 = torch.Generator().manual_seed(3)
    cpu = torch.device("cpu")
    mkP, build, runner, ref_fn = ns["_v14_exact_packed"], ns["sp_build_tiers"], ns["sp_tier_runner"], ns["sp_ref"]
    #  counts           K    g    BN  BK   M  split unpack perm   note
    cases = [((45, 100, 55), 256, 64, 32, 64, 1, 1, 2, True),    # 2 boundary tiles split, tail partial
             ((45, 100, 55), 256, 64, 32, 64, 3, 2, 1, True),    # tl.dot path + split-K atomics
             ((45, 100, 55), 256, 64, 64, 64, 1, None, 0, True),  # auto split, gather unpack
             ((0, 96, 0), 256, 128, 32, 128, 1, 2, 2, True),     # all one tier (3-bit), random perm
             ((0, 96, 0), 256, 128, 32, 128, 3, 1, 1, False),    # all one tier, identity (no perm)
             ((0, 0, 64), 256, 64, 32, 64, 2, 1, 2, False),      # all 4-bit
             ((70, 0, 58), 256, 64, 32, 64, 1, 2, 2, True),      # empty 3-bit tier
             ((70, 0, 58), 256, 64, 64, 64, 3, 1, 2, True),
             ((0, 40, 24), 512, 128, 32, 128, 1, 3, 2, True),    # empty 2-bit tier, K split in 3
             ((64, 32, 32), 256, 64, 32, 64, 3, 2, 2, True),     # tile-aligned tiers: no partial tile
             ((10, 20, 34), 256, 128, 32, 64, 1, 1, 1, True),    # BK < g
             ((10, 20, 34), 256, 128, 64, 128, 2, None, 2, True),
             ((45, 100, 55), 256, 64, 32, 64, 1, 2, 3, True),    # unpack 3: split-loop 3/4-bit body
             ((10, 20, 34), 256, 128, 64, 64, 1, 1, 3, False),   # unpack 3, BK < g
             ((45, 100, 55), 256, 64, 32, 64, 3, 1, 3, True),    # unpack 3 on the dot path
             ((45, 100, 55), 256, 64, 32, 64, 1, 2, 4, True),    # unpack 4: split kernel, unaligned tier starts
             ((45, 100, 55), 256, 64, 64, 64, 3, 1, 4, True),    # unpack 4, dot path
             ((0, 96, 0), 256, 128, 32, 128, 1, 1, 4, False),    # unpack 4, all 3-bit, no perm
             ((70, 0, 58), 256, 64, 32, 64, 1, None, 4, True),   # unpack 4, empty 3-bit tier
             ((96, 0, 0), 256, 64, 32, 64, 2, 2, 4, False),      # unpack 4, all 2-bit (no high pass)
             ((10, 20, 34), 256, 128, 64, 64, 1, 1, 4, True),    # unpack 4, BK < g
             ((45, 100, 55), 512, 64, 32, 64, 1, 2, 24, True),   # unpack 4, balanced hi chunks
             ((45, 100, 55), 512, 64, 32, 64, 1, 1, 12, True),   # unpack 2 + balanced K-chunks (no split-K)
             ((45, 100, 55), 512, 64, 32, 64, 3, 2, 12, True),   # balanced, split-K, dot path
             ((0, 40, 24), 512, 128, 32, 64, 1, 3, 13, True)]    # unpack 3 + balanced
    n = 0
    for (counts, K, g, BN, BK, M, sk, u, perm) in cases:
        P = mkP(counts, K, g, g0, cpu, perm=perm)
        T = build(P)
        x = torch.randint(-2, 3, (M, K), generator=g0).half()
        ref = ref_fn(P, x)                                   # fp32, original row order
        assert torch.equal(ref * 64, (ref * 64).round()) and ref.abs().max() < 2 ** 14     # exact: multiples of 2^-6
        for ps in ((True, False) if perm else (True,)):
            for pm in (("cast", "atomic") if (ps and perm and u in (2, 12)) else ("atomic",)):
                fn, info = runner(T, x, (BN, BK), unpack=u, split_k=sk, perm_store=ps, perm_mode=pm)
                y1 = fn().clone()
                y2 = fn()                                        # split-K workspace re-zeroed by the cast kernel
                exp = ref.half() if info["out_order"] == "orig" else ref[:, P["perm"].long()].half()
                assert torch.equal(y1, exp) and torch.equal(y2, exp), (counts, K, g, BN, BK, M, sk, u, ps, pm, info,
                                                                      (y1.float() - exp.float()).abs().max())
                assert info["out_order"] == ("orig" if (ps or not perm or u % 10 == 4) else "sorted")
                assert info["launches"] == 1 + int(info["config"]["items"] > info["config"]["tiles"] or u % 10 == 4)
                nt = sum(-(-c // BN) for c in counts) if u % 10 != 4 else -(-sum(counts) // BN)
                assert info["config"]["tiles"] == nt and nt <= -(-sum(counts) // BN) + 2
                n += 1
        # same bits as the V13 one-launch scatter kernel (fused_perm) on the same packed matrix
        if perm and M == 1:
            f13, i13 = ns["sp_runner"](P, x, "fused_perm", (BN, BK), unpack=1, split_k=1)
            assert torch.equal(f13(), ref.half())
    print(f"ok tier_dispatch bit-exact vs fp32 reference: {n} runs (split boundary tiles, all-one-tier, empty tier, "
          f"perm scatter / sorted, M=1 GEMV / M>1 dot, split-K, unpack 0/1/2/3/4)")


def test_tier_dispatch_random(ns):
    """Realistic RTN-quantized random weights (sp_build): tier_dispatch vs fp32 reference within fp16 rounding."""
    g0 = torch.Generator().manual_seed(9)
    for (N, K, fr, BN) in ((200, 512, {2: 0.4, 3: 0.35, 4: 0.25}, 32), (136, 256, {2: 0.0, 3: 0.1, 4: 0.9}, 64)):
        W = (torch.randn(N, K, generator=g0) * 0.02).half()
        P = ns["sp_build"](W, ns["sp_tier_bits"](N, fr, 1), 128)
        T = ns["sp_build_tiers"](P)
        for M in (1, 4):
            x = torch.randn(M, K, generator=g0).half()
            fn, info = ns["sp_tier_runner"](T, x, (BN, 128), split_k=2)
            e = ns["sp_relerr"](fn(), ns["sp_ref"](P, x), P, info["out_order"])
            assert e < 2e-3, (N, K, M, e)
    print("ok tier_dispatch on RTN-quantized random weights (rel err < 2e-3)")


def test_equal_bytes_and_align(ns):
    for model, shapes in ns["SP_MODELS"].items():
        for cell, (ub, ug) in ns["SP_CELLS"].items():
            fr = ns["SP_TIER_FRACS"][cell]
            c, T, U = ns["sp_equal_bytes_counts"](shapes, fr, ub, ug, 128)
            assert U <= T <= U * 1.0005, (model, cell, T / U)        # never favours tier, within 0.05 %
            assert all(sum(c[m]) == shapes[m][0] for m in shapes)
            assert T == sum(ns["sp_matrix_bytes"](c[m], shapes[m][1], 128) for m in shapes)
            ca, Ta, Ua = ns["sp_equal_bytes_counts"](shapes, fr, ub, ug, 128, quantum=128, align=128)
            assert Ua <= Ta <= Ua * 1.003 and all(v % 128 == 0 for m in shapes for v in ca[m]), (model, cell, Ta / Ua)
    # packed-bytes formula == real packing
    g0 = torch.Generator().manual_seed(2)
    for (counts, K, g) in (((5, 7, 4), 256, 64), ((0, 9, 3), 384, 128), ((8, 0, 0), 14336 // 4, 128)):
        P = ns["_v14_exact_packed"](counts, K, g, g0, torch.device("cpu"))
        assert P["bytes"] == ns["sp_matrix_bytes"](counts, K, g), (counts, K, g)
    print("ok equal-bytes tier counts (U <= T <= U(1+5e-4); aligned to 128 within 0.3 %); bytes formula == packing")


def test_tile_align(ns):
    import itertools
    import numpy as np
    rng = np.random.default_rng(0)
    # exact-count re-assignment == brute force when starting at the per-row optimum
    for _ in range(150):
        n = int(rng.integers(3, 8))
        cost = rng.random((n, 3)) * 3
        cur = cost.argmin(1)
        tgt = np.bincount(rng.integers(0, 3, n), minlength=3)
        new, dc, _ = ns["sp_exact_counts"](cost, cur, tgt)
        assert (np.bincount(new, minlength=3) == tgt).all()
        best = min(sum(cost[i, a[i]] for i in range(n)) for a in itertools.product(range(3), repeat=n)
                   if (np.bincount(a, minlength=3) == tgt).all())
        assert abs(cost[np.arange(n), new].sum() - best) < 1e-9 and abs(dc - (best - cost[np.arange(n), cur].sum())) < 1e-9
    # model-level: synthetic D-R curves, Lagrangian allocation, then tile_align
    tiers = [0, 2, 3, 4, 8, 16]
    E, Fi, cols, alloc = {}, {}, {}, {}
    for li in range(2):
        for name, (r, c) in {"self_attn.q_proj": (96, 128), "self_attn.o_proj": (128, 96), "mlp.up_proj": (200, 128),
                             "mlp.down_proj": (128, 200)}.items():
            k = f"{li}|{name}"
            cst = rng.lognormal(0, 1.0, r)
            E[k] = np.stack([cst * 4.0 ** -b for b in tiers], 1) * rng.lognormal(0, 0.1, (r, len(tiers)))
            Fi[k] = rng.lognormal(0, 1.5, r)
            cols[k] = c
    keys = sorted(E)
    D = np.concatenate([E[k][:, 1:4] * Fi[k][:, None] for k in keys])
    C = np.concatenate([np.tile([ns["sp_row_bits_cost"](b, cols[k], 64) for b in (2, 3, 4)], (len(Fi[k]), 1))
                        for k in keys])
    B = float(C[:, 1].sum())                        # = uniform 3-bit bytes
    lam = ns["sp_lagrange_lambda"](D, C, B)
    ch = (D + lam * C).argmin(1)
    off = 0
    for k in keys:
        alloc[k] = torch.as_tensor(ch[off:off + len(Fi[k])] + 2)
        off += len(Fi[k])
    for BN in (16, 32):
        new, rep = ns["sp_tile_align"](alloc, E, Fi, cols, 64, BN, tiers=tiers, budget_bits=B)
        assert rep["all_aligned"] and rep["bits_after"] <= B + 1e-6 and rep["proxy_after"] >= rep["proxy_before"] - 1e-9
        for k in keys:
            cnt = torch.bincount(new[k] - 2, minlength=3).tolist()
            assert cnt[0] % BN == 0 and (cnt[0] + cnt[1]) % BN == 0 and sum(cnt) == len(Fi[k]), (k, cnt)
        assert rep["proxy_rel_increase"] < 0.05, rep
    print(f"ok tile_align: exact-count re-assignment == brute force (150 cases); synthetic model aligned to BN, "
          f"within budget, proxy +{rep['proxy_rel_increase'] * 100:.3f}% at BN=32")


def test_bench_v14(ns_builder):
    """Tiny bench_v14 run on CPU (interpreter): every phase, JSON and the H-SPEED verdict structure."""
    with tempfile.TemporaryDirectory() as d:
        ns = ns_builder(d)
        shapes = {"q": (128, 128), "k": (64, 128), "down": (128, 256)}
        cfg = {"models": {"tiny": shapes}, "primary_model": "tiny", "Ms": [1, 2], "iters": 1, "warmup": 1,
               "tune_iters": 1, "configs": [(32, 128)], "align": 32, "reserve_scale": 0, "v2_unpacks": [2, 4],
               "layer_topk": 2,
               "task_list": [("core", "tiny", ["fp16", "uniform", "tier_dispatch"]), ("e2e", "tiny", None),
                             ("extra", "tiny", ["uniform_dispatch", "tier_aligned", "v13_fused"])],
               "e2e_dims": {"hidden": 128, "inter": 256, "heads": 4, "kv_heads": 2, "head_dim": 32, "layers": 1,
                            "vocab": 256, "ctx": 8, "model": "tiny"}, "e2e_Ms": [1], "e2e_iters": 1}
        R = ns["bench_v14"](cfg)
        J = json.load(open(os.path.join(d, "bench_v14.json")))
        assert not J["errors"] and not J["skipped"], (J["errors"], J["skipped"])
        assert all(v["status"] == "done" for v in J["phases"].values()) and len(J["phases"]) == 3
        meths = {(r["method"], r["cell"]) for r in J["linear"]}
        assert len(J["linear"]) == 3 * 2 * (1 + 2 * 5), len(J["linear"])            # modules x M x methods
        assert len(J["layer"]) == 2 * (1 + 2 * 5) and len(J["e2e"]) == 5, (len(J["layer"]), len(J["e2e"]))
        assert ("tier_dispatch", "w2g64") in meths and ("v13_fused", "w3g128") in meths
        for r in J["linear"]:
            if r["method"] != "fp16":
                assert r["rel_err"] < 1e-2 and r["config"]["BN"] == 32
        for r in J["layer"]:            # layer-level config choice ran for every quantized method
            if r["method"] != "fp16":
                lt = r["layer_tune"]
                assert lt and len(lt["configs"]) == 3 and lt["t_best"] <= lt["t_start"] and lt["topk"] == 2, r
        h = J["hspeed"]
        assert set(h["primary"]) == {"w3g128", "w2g64"} and "primary_pass" in h
        for e in h["primary"].values():
            assert e["uniform_best_ms"] == min(e["uniform_ms"], e["uniform_dispatch_ms"])
            assert e["ratio"] == e["tier_ms"] / e["uniform_best_ms"] and e["pass"] == (e["ratio"] <= 1.05)
            assert "tier_aligned_ratio" in e and "v13_fused_ratio" in e
        assert set(h["e2e"]) == {"w3g128", "w2g64"} and "1" in h["e2e"]["w2g64"]
        for k, v in J["equal_bytes"].items():
            assert 1.0 <= v["ratio"] < (1.05 if k.endswith("|ta") else 1.01), (k, v)    # tiny: 32-row granularity
        print(f"ok bench_v14 tiny CPU run: {len(J['linear'])} linear, {len(J['layer'])} layer, {len(J['e2e'])} e2e "
              f"rows, verdict keys {sorted(h['primary'])}")


def test_v14_kernel_compiles():
    """Compiled (non-interpreter) path: qgemm_tier lowers to PTX for sm_89 (L4) and sm_120 (RTX PRO 6000) when the
    installed Triton has the NVIDIA backend (no GPU needed). Skipped otherwise."""
    import subprocess
    code = r"""
import os, sys
os.environ.pop("TRITON_INTERPRET", None)
os.environ["QLAB_OUT"] = sys.argv[2]
ns = {"__name__": "x"}
exec(compile(open(sys.argv[1]).read(), "speed.py", "exec"), ns)
km = ns["sp_kernels"]()
import triton
from triton.backends.compiler import GPUTarget
P = lambda t: "*" + t
sig = {"X": P("fp16"), "Y": P("fp16"), "WS": P("fp32"), "PERM": P("i32"), "A2": P("i32"),
       "ZA2": P("i32"), "S2": P("fp16"), "A3": P("i32"), "B3": P("i32"), "ZA3": P("i32"), "ZB3": P("i32"),
       "S3": P("fp16"), "A4": P("i32"), "C4": P("i32"), "ZA4": P("i32"), "ZC4": P("i32"), "S4": P("fp16"),
       "M": "i32", "K": "i32", "stride_xm": "i32", "stride_ym": "i32", "ld2": "i32", "ld3": "i32", "ld4": "i32",
       "TPS": "i32", "n2": "i32", "n3": "i32", "n4": "i32", "ch2": "i32", "ch3": "i32", "ch4": "i32"}
div = [k for k in sig if sig[k][0] == "*"] + ["K", "stride_xm", "stride_ym", "ld2", "ld3", "ld4"]
n = 0
for arch in (89, 120):
    for dot, at, u in ((False, True, 2), (True, False, 2), (False, False, 1), (False, True, 3)):
        cons = dict(G=128, PERM_STORE=True, ATOMIC=at, USE_DOT=dot, BLOCK_M=16 if dot else 1, BLOCK_N=64,
                    BLOCK_K=128, UNPACK=u, PERM_ATOMIC=False)
        names = list(sig) + list(cons)
        src = triton.compiler.ASTSource(fn=km.qgemm_tier, signature=dict(sig, **{k: "constexpr" for k in cons}),
                                        constexprs=cons, attrs={(names.index(k),): [["tt.divisibility", 16]] for k in div})
        c = triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_warps": 4})
        ptx = c.asm["ptx"]
        assert ("cp.async" in ptx) if dot else ("ld.global.v4.b32" in ptx), "no 128-bit / async loads"
        n += 1
print("COMPILED", n)
"""
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, "-c", code, os.path.join(HERE, "speed.py"), d], capture_output=True,
                           text=True, env={k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"})
    if "COMPILED" in r.stdout:
        print("ok qgemm_tier compiles to PTX for sm_89 and sm_120 (GEMV/dot, atomic/store, unpack 1/2/3; 128-bit / cp.async loads)")
    elif "nvidia" in (r.stderr or "").lower() and "backend" in (r.stderr or "").lower():
        print("WARNING: no Triton NVIDIA backend -> compile check SKIPPED")
    else:
        raise AssertionError("qgemm_tier PTX compile failed:\n" + r.stderr[-3000:])


def main():
    with tempfile.TemporaryDirectory() as d:
        ns = build_ns(d)
        assert "job_speed" in ns and "main" in ns and "job_wq" in ns
        test_pack(ns)
        test_block_table(ns)
        test_equal_bytes_and_align(ns)
        test_tile_align(ns)
        if have_triton():
            test_kernel(ns)
            test_tier_dispatch_exact(ns)
            test_tier_dispatch_random(ns)
        elif os.environ.get("QLAB_REQUIRE_TRITON") == "1":
            raise SystemExit("triton not installed (QLAB_REQUIRE_TRITON=1)")
        else:
            print("WARNING: triton not installed -> Triton kernel tests SKIPPED (torch parts only)")
    if have_triton():
        test_job(build_ns, "triton")
        test_bench_v14(build_ns)
        test_v14_kernel_compiles()
    test_job(build_ns, "torch")
    print("SPEED TESTS OK")


if __name__ == "__main__":
    main()
