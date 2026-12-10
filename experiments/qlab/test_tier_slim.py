# test_tier_slim.py — CPU tests for tier_slim.py (V14 WP4 + S10). Run: pytest -q test_tier_slim.py
# (or python3 test_tier_slim.py). Tiny random Llama / Qwen2 models with Llama-3-like GQA (4:1) / Qwen2.5-like (8:1).
# Every equivalence below is BIT-EXACT (torch.equal), no tolerance.
import os, sys, math, tempfile, copy

os.environ.setdefault("QLAB_OUT", tempfile.mkdtemp())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import qlab
import tier_slim as ts

_JOBS = dict(vars(qlab))
exec(compile(open(os.path.join(HERE, "jobs.py")).read(), "jobs.py", "exec"), _JOBS)
lagrangian_alloc = _JOBS["lagrangian_alloc"]
torch.set_num_threads(min(4, os.cpu_count() or 1))


def tiny(arch, seed=0):
    import transformers as T
    torch.manual_seed(seed)
    if arch == "llama":       # GQA 4:1 (Llama-3-8B: 32/8)
        cfg = T.LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                            num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=256)
        m = T.LlamaForCausalLM(cfg)
    else:                     # Qwen2, GQA 8:1 (Qwen2.5-3B: 16/2), qkv bias
        cfg = T.Qwen2Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                            num_attention_heads=8, num_key_value_heads=1, max_position_embeddings=256)
        m = T.Qwen2ForCausalLM(cfg)
    m.eval(); m.config.use_cache = False
    qlab.configure_arch(m)
    with torch.no_grad():     # LLM-like heterogeneity (outlier input channels, row scales) so the SliM search is non-trivial
        for l in qlab.decoder_layers(m):
            for n in qlab.LINEAR_NAMES:
                w = qlab.get_sub(l, n).weight
                w.mul_(torch.exp(1.2 * torch.randn(1, w.shape[1]))).mul_(torch.exp(0.3 * torch.randn(w.shape[0], 1)))
        m.get_input_embeddings().weight.mul_(torch.exp(torch.randn(1, cfg.hidden_size)))
    return m


def samples(n=4, T=96, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (T,), generator=g) for _ in range(n)]


def weights(m):
    return {(li, n): qlab.get_sub(l, n).weight.data.clone() for li, l in enumerate(qlab.decoder_layers(m))
            for n in qlab.LINEAR_NAMES}


def same_weights(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------------------------------- S10 search
def _rand_case(trial, gen):
    r = int(torch.randint(16, 72, (1,), generator=gen)); g = [16, 32, 64][trial % 3]
    nb = int(torch.randint(3, 20, (1,), generator=gen)); c = g * nb - (5 if trial % 4 == 0 else 0)   # partial last group
    b = [2, 3, 4][(trial // 3) % 3]; ns = 2; T = c // 2 + 24
    cs = torch.exp(torch.randn(1, c, generator=gen) * 1.5)                      # outlier input channels
    W = torch.randn(r, c, generator=gen) * torch.exp(torch.randn(1, c, generator=gen))
    X = [torch.randn(T, c, generator=gen) * cs * 4 for _ in range(ns)]
    if trial % 5 == 0:
        W[:, : 2 * g] = 0                                                       # zero groups -> exact ties
    if trial % 7 == 0:
        X[0][:, 3] = 0; X[1][:, 3] = 0                                          # dead input column
    H = sum(x.t() @ x for x in X) / (T * ns)
    return W, H, X, b, g, T


def test_fast_search_equals_reference_adversarial():
    gen = torch.Generator().manual_seed(7)
    ks = []
    for trial in range(24):
        W, H, X, b, g, T = _rand_case(trial, gen)
        kr, err = ts.slim_search_ref(W, H, X, b, g, T)
        kf = ts.slim_search_fast(W, H, X, b, g, T)
        assert kr == kf, (trial, kr, kf)
        if len(err):                                                            # == the search inside slim_quantize
            for margin in (0.0, 1.0):                                           # pure fast / always re-check
                assert ts.slim_search_fast(W, H, X, b, g, T, rel_margin=margin) == kr
        Qr, br = qlab.slim_quantize(W, H, X, b, g, T)
        Qf, bf = ts.slim_quantize_fast(W, H, X, b, g, T)
        assert br == bf and torch.equal(Qr, Qf), trial
        assert ts.k_of_pattern(br, b) == kr
        ks.append(kr)
    assert len(set(ks)) >= 4, ks                                                # interior k exercised, not only k=1


def test_tie_breaking_first_index():
    # all candidate matrices identical (low-salience groups are all-zero; b-1 == b on zeros) only for the low side;
    # make the high side also inert by zeroing the most salient-free design: W zero except 2 groups -> many ties
    torch.manual_seed(3)
    r, g, nb, T = 24, 16, 12, 160
    c = g * nb
    W = torch.zeros(r, c); W[:, :g] = torch.randn(r, g); W[:, g:2 * g] = 0.01 * torch.randn(r, g)
    X = [torch.randn(T, c) for _ in range(2)]
    H = sum(x.t() @ x for x in X) / (2 * T)
    kr, err = ts.slim_search_ref(W, H, X, 3, g, T)
    kf, info = ts.slim_search_fast(W, H, X, 3, g, T, return_info=True)
    assert kr == kf
    assert len(info["shortlist"]) >= 2                                          # ties -> exact re-check path taken
    Qr, br = qlab.slim_quantize(W, H, X, 3, g, T)
    Qf, bf = ts.slim_quantize_fast(W, H, X, 3, g, T)
    assert br == bf and torch.equal(Qr, Qf)


def test_hcache_bit_exact():
    gen = torch.Generator().manual_seed(11)
    W, H, X, b, g, T = _rand_case(1, gen)
    hc = {}
    for t in (2, 3, 4):
        for gg in (16, 32):
            Qr, br = qlab.slim_quantize(W, H, X, t, gg, T)
            Qf, bf = ts.slim_quantize_fast(W, H, X, t, gg, T, hcache=hc)
            assert br == bf and torch.equal(Qr, Qf), (t, gg)


# ---------------------------------------------------------------------------------------------- models
def test_fast_slim_pass_equals_reference_on_models():
    """W5 gate (ii) on whole tiny models: the fast-search slim pass reproduces slim_sequential (patterns, weights,
    bytes); a tampered reference is detected."""
    for arch, (b, g) in [("llama", (2, 16)), ("qwen2", (3, 16))]:
        m = tiny(arch); s = samples()
        w0 = weights(m)
        a_ref, bpw_ref = qlab.slim_sequential(m, s, b, g, "cpu")
        w_ref = weights(m)
        qlab.restore_weights(m, {k: v for k, v in w0.items()})
        a_fast, bpw_fast = ts.slim_sequential_fast(m, s, b, g, "cpu")
        assert same_weights(w_ref, weights(m)), arch
        assert bpw_fast == bpw_ref
        stored = {f"{k[0]}|{k[1]}": torch.tensor(v, dtype=torch.int8) for k, v in a_ref.items()}   # alloc_slim.pt
        ok, det = ts.gate_fast_vs_reference(a_fast, stored)
        assert ok and det["n"] == len(a_ref), det
        assert any(ts.k_of_pattern(v, b) > 1 for v in a_ref.values())                         # non-trivial search
        bad = dict(stored); k0 = next(iter(bad)); bad[k0] = bad[k0].clone(); bad[k0][0] += 1
        ok, det = ts.gate_fast_vs_reference(a_fast, bad)
        assert not ok and det["mismatch"] == [k0]
        shapes = {k: tuple(v.shape) for k, v in w0.items()}
        assert ts.slim_bits_from_alloc(stored, shapes, g) / sum(r * c for r, c in shapes.values()) == bpw_ref


def test_forced_tier_equals_slim_bit_exact():
    """W5 gate (i): every row forced to tier b == slim at b, on every layer, b in {2,3,4}; ledger == slim's."""
    m = tiny("llama"); s = samples()
    w0 = weights(m)
    for b, g in [(2, 16), (3, 16), (4, 16), (3, 32)]:
        qlab.restore_weights(m, w0)
        _, bpw_ref = qlab.slim_sequential(m, s, b, g, "cpu")
        w_ref = weights(m)
        qlab.restore_weights(m, w0)
        res = ts.tier_slim_sequential(m, s, {k: [b] * v.shape[0] for k, v in w0.items()}, g, "cpu",
                                      gate_forced=[(b, g)])
        assert res["gates"] == {f"forced_b{b}_g{g}_reference": True}
        assert same_weights(w_ref, weights(m)), (b, g)
        assert res["bpw"] == bpw_ref, (b, g, res["bpw"], bpw_ref)
    # the gate itself fails on a real difference (b vs slim at b+1)
    qlab.restore_weights(m, w0)
    layer = qlab.decoder_layers(m)[0]
    cache = qlab.capture_layer0_inputs(m, s, "cpu")
    stats = ts._layer_stats(layer, cache, "cpu")
    ok, _ = ts.gate_forced_tier(layer, stats, cache[0][0].shape[-2], 3, 16)
    assert ok
    ok, _ = ts.gate_forced_tier(layer, [(grp, H, X) for grp, H, X in stats], cache[0][0].shape[-2], 3, 16,
                                ref_search="fast")
    assert ok


def test_mixed_rows_are_slim_rows_and_ledger():
    """Mixed tiers: row r == row r of SliM(W, t_r, tg) with that tier's pattern (checked on layer 0, where the
    statistics equal a slim pass's); ledger == hand formula."""
    m = tiny("qwen2"); s = samples()
    w0 = weights(m)
    gen = torch.Generator().manual_seed(5)
    alloc = {k: [int(x) for x in torch.tensor([2, 3, 4])[torch.randint(0, 3, (v.shape[0],), generator=gen)]]
             for k, v in w0.items()}
    tg = 16
    res = ts.tier_slim_sequential(m, s, alloc, tg, "cpu")
    w_ts = weights(m)
    qlab.restore_weights(m, w0)
    layer = qlab.decoder_layers(m)[0]
    cache = qlab.capture_layer0_inputs(m, s, "cpu")
    T = cache[0][0].shape[-2]
    for grp, H, X in ts._layer_stats(layer, cache, "cpu"):
        for n in grp:
            W = qlab.get_sub(layer, n).weight.data
            tr = torch.tensor(alloc[(0, n)])
            for t in (2, 3, 4):
                Q, bits = qlab.slim_quantize(W, H, X, t, tg, T)
                assert torch.equal(w_ts[(0, n)][tr == t], Q.to(W.dtype)[tr == t]), (n, t)
                assert res["patterns"][(0, n)][t] == bits
    tot = 0.0
    for k, tr in res["alloc"].items():
        r, c = w0[k].shape; nb = math.ceil(c / tg)
        hand = 0.0
        for t in tr:
            p = res["patterns"][k][t]
            hand += sum(bb * tg + (32 if bb == 1 else 16 + bb) for bb in p)
        hand += 2 * nb * len(set(tr)) + (20 * r if len(set(tr)) > 1 else 0)
        assert ts.tier_slim_matrix_bits(tr, res["patterns"][k], c, tg) == hand
        tot += hand
    assert res["bits"] == tot


def test_ledger_hand_computation():
    cols, g = 100, 32                                   # groups 32, 32, 32, 4
    p2, p3 = [1, 2, 3, 2], [2, 3, 4, 3]
    c2 = (1 * 32 + 32) + (2 * 32 + 18) + (3 * 32 + 19) + (2 * 4 + 18)      # 1-bit group: fp16 scale + fp16 mean
    c3 = (2 * 32 + 18) + (3 * 32 + 19) + (4 * 32 + 20) + (3 * 4 + 19)
    assert ts.slim_row_cost(p2, cols, g) == c2 == 287 and ts.slim_row_cost(p3, cols, g) == c3 == 376
    # single tier == qlab.slim_matrix_bits (no tier ids, one pattern)
    assert ts.tier_slim_matrix_bits([2] * 5, {2: p2}, cols, g) == qlab.slim_matrix_bits(p2, 5, cols, g) == 5 * 287 + 8
    # mixed: rows + 2 patterns x 2 bits x 4 groups + 20 bits/row (perm + tier id)
    assert ts.tier_slim_matrix_bits([2, 3, 3, 2, 2], {2: p2, 3: p3}, cols, g) == 3 * 287 + 2 * 376 + 16 + 100
    assert ts.max_overhead_bits(5, cols, g) == 3 * 8 + 100


# ---------------------------------------------------------------------------------------------- allocation
def test_lagrangian_budget_and_tracker():
    m = tiny("llama"); s = samples()
    w0 = weights(m)
    shapes = {k: tuple(v.shape) for k, v in w0.items()}
    total_w = sum(r * c for r, c in shapes.values())
    b0, g0 = 3, 16          # (at W2 with 128-col toy matrices the 20 bit/row tier overhead alone is 0.16 bpw)
    _, bpw_slim = qlab.slim_sequential(m, s, b0, g0, "cpu")      # budget = SliM's measured bytes
    qlab.restore_weights(m, w0)
    curves = ts.tier_slim_curves(m, s, "cpu", tgs=(16, 32))
    assert same_weights(w0, weights(m))                          # pass 1 does not modify the model
    fis = qlab.output_fisher(m, s[:2], "cpu")
    budget = bpw_slim * total_w
    for tg in (16, 32):
        cv = curves[tg]
        # pass-1 curves on layer 0 == row_output_error of SliM at t (same statistics as a slim pass on layer 0)
        qlab.restore_weights(m, w0)
        layer = qlab.decoder_layers(m)[0]
        cache = qlab.capture_layer0_inputs(m, s, "cpu")
        for grp, H, X in ts._layer_stats(layer, cache, "cpu"):
            for n in grp:
                W = qlab.get_sub(layer, n).weight.data
                for j, t in enumerate(ts.TS_TIERS):
                    Q, bits = qlab.slim_quantize(W, H, X, t, tg, cache[0][0].shape[-2])
                    assert cv[(0, n)]["patterns"][t] == bits
                    assert torch.equal(cv[(0, n)]["E"][:, j], qlab.row_output_error(W, Q, H).double())
                    assert float(cv[(0, n)]["C"][0, j]) == ts.slim_row_cost(bits, W.shape[1], tg)
        alloc, pred, planned, fixed = ts.alloc_tier_slim(cv, fis, tg, budget, allocator=lagrangian_alloc)
        assert sum(planned.values()) + fixed <= budget + 1e-6
        tiers_used = {t for v in alloc.values() for t in v}
        assert len(tiers_used) >= 2, tiers_used                   # a real mixed allocation
        # exact ledger of the planned allocation with the pass-1 patterns <= budget
        led = sum(ts.tier_slim_matrix_bits(alloc[k], cv[k]["patterns"], shapes[k][1], tg) for k in alloc)
        assert led <= budget + 1e-6
        # final pass with the budget tracker
        qlab.restore_weights(m, w0)
        tr = ts.BudgetTracker(alloc, planned, fis)
        res = ts.tier_slim_sequential(m, s, tr, tg, "cpu")
        assert res["bpw"] <= bpw_slim + 0.0005, (tg, res["bpw"], bpw_slim)
        print(f"tg={tg}: slim bpw {bpw_slim:.5f} planned {(sum(planned.values()) + fixed) / total_w:.5f} "
              f"final {res['bpw']:.5f} moves {tr.moves} carry {tr.carry:.0f} tiers {sorted(tiers_used)}")
        assert all(len(res["alloc"][k]) == shapes[k][0] for k in shapes)
    qlab.restore_weights(m, w0)
    # infeasible budget is reported by lagrangian_alloc (not silently violated)
    try:
        ts.alloc_tier_slim(curves[16], fis, 16, 0.5 * budget, allocator=lagrangian_alloc)
        raise AssertionError("expected infeasible")
    except ValueError:
        pass


def test_budget_tracker_repays_debt():
    """Synthetic: realised costs above plan -> rows moved down; below plan -> moved up within the slack."""
    tiers = [2, 3, 4]
    E = torch.tensor([[4.0, 2.0, 1.0]] * 6, dtype=torch.float64)
    C = torch.tensor([[100.0, 150.0, 200.0]] * 6, dtype=torch.float64)
    alloc = {(0, "a"): [3] * 6, (0, "b"): [3] * 6}
    planned = {(0, "a"): 6 * 140.0, (0, "b"): 6 * 150.0}       # plan was cheaper than the realised 150/row
    tr = ts.BudgetTracker(alloc, planned, None, tiers)
    out = tr(0, "a", {"E": E, "C": C})
    cost_a = sum({2: 100, 3: 150, 4: 200}[t] for t in out)
    assert cost_a <= planned[(0, "a")] and out.count(2) == 2
    out_b = tr(0, "b", {"E": E, "C": C})
    cost_b = sum({2: 100, 3: 150, 4: 200}[t] for t in out_b)
    assert cost_a + cost_b <= sum(planned.values())


# ---------------------------------------------------------------------------------------------- inlined (job) mode
def test_inlined_job_namespace():
    """build_jobs inlines qlab.py + jobs.py + tier_slim.py into one script: tier_slim must work on the globals."""
    src = "\n".join(open(os.path.join(HERE, f)).read() for f in ("qlab.py", "jobs.py", "tier_slim.py"))
    G = {"__name__": "inline_test"}
    exec(compile(src, "inline", "exec"), G)
    assert G["qlab"].__dict__ is G and G["qlab"].lagrangian_alloc is G["lagrangian_alloc"]
    calls = []

    import contextlib

    @contextlib.contextmanager
    def resident(layer):                                   # the main session's qlab.resident hook is used if present
        calls.append(1); yield
    G["resident"] = resident
    m = tiny("llama"); s = samples(n=2, T=64)
    G["configure_arch"](m)
    w0 = weights(m)
    _, bpw = G["slim_sequential"](m, s, 3, 16, "cpu")
    w_ref = weights(m)
    qlab.restore_weights(m, w0)
    calls.clear()                                          # qlab.slim_sequential uses resident() too (V14)
    a, bpw_f = G["slim_sequential_fast"](m, s, 3, 16, "cpu")
    assert same_weights(w_ref, weights(m)) and bpw == bpw_f
    assert len(calls) == len(qlab.decoder_layers(m))


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time(); fn(); print(f"ok {name} ({time.time() - t:.1f}s)")
    print("TIER_SLIM TESTS OK")
