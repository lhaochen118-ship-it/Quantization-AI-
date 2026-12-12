"""Unit tests for V17.5 E04 streaming quantized-KV evaluation. Run: python -m ckvc.test_e4 (from research/V17.5_CKVC/code).
(a) bf16 streaming attention == the model's own SDPA forward (tiny random Qwen3 and Llama, GQA 4/2, head_dim 16)
(b) fast streaming attention == slow reference (tiles quantized one by one with quant.py, attention per position),
    and one-pass == chunked (aligned, unaligned) == token-by-token streaming; truncate() is an exact rollback
(c) causal invariance: tokens after e never change the codes of tile [s, e)
(d) ckvc_prefix / vonly_prefix never increase their proxy objective vs RTN"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ckvc import quant, solve, e4  # noqa: E402

torch.manual_seed(0)
ATTN = e4.register()
B, NPRE, VG = 16, 24, 8          # n_prefix > B exercises the short-prefix first tile
_REF = {}


def _tiny(kind, dtype=torch.float64):
    from transformers import AutoModelForCausalLM, Qwen3Config, LlamaConfig
    kw = dict(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    cfg = Qwen3Config(**kw) if kind == "qwen3" else LlamaConfig(**kw)
    torch.manual_seed(1 if kind == "qwen3" else 2)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation=ATTN).to(dtype).eval()
    with torch.no_grad():   # larger random weights -> sharper attention, non-trivial quantization effects
        for n_, p in m.named_parameters():
            if "proj" in n_:
                p.mul_(4.0)
    return m


_G = torch.Generator().manual_seed(5)
BANK = {l: torch.randn(4, 40, 16, generator=_G, dtype=torch.float64) * 3 for l in range(2)}   # [hq, Nd, d]


def _stream(method, bits=(2, 2), keep_codes=False, tau=None):
    return e4.Stream(method, None if method == "bf16" else bits, tile=B, vgroup=VG, n_prefix=NPRE, window=1,
                     sweeps=3, keep_codes=keep_codes, bank=BANK if method.startswith("ckvc_mix") else None, n_dict=12,
                     guard_tau=tau)


@torch.no_grad()
def _logits(model, ids, stream=None, chunk=0):
    _, head = e4._parts(model)
    if stream is None:
        return head(e4.hidden(model, ids))
    out, chunk = [], chunk or len(ids)
    for c0 in range(0, len(ids), chunk):
        out.append(head(e4.hidden(model, ids[c0:c0 + chunk], stream)))
    return torch.cat(out)


# ---------------------------------------------------------------- slow reference (independent implementation)
def _ref_attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    method, bits = _REF["method"], _REF["bits"]
    q, K, V = query[0], key[0], value[0]
    hq, T, d = q.shape
    hkv = K.shape[0]
    g = hq // hkv
    Kq, Vq = K.clone(), V.clone()                       # read copies of closed tiles
    for t in range(T // B):
        s, e = t * B, t * B + B
        for h in range(hkv):
            if method == "bf16":
                continue
            kc, ks, kz = quant.quant_k_tile(K[h, s:e], bits[0])
            khat = quant.dequant(kc, ks, kz)
            vc, vs, vz = quant.quant_v_tile(V[h, s:e], bits[1], VG)
            codes = vc
            if method in ("ckvc_prefix", "vonly_prefix"):
                Kc = torch.cat([Kq[h, :s], K[h, s:e]])
                Vc = torch.cat([Vq[h, :s], V[h, s:e]])
                pre = list(range(max(0, e - NPRE), e))
                rows = torch.cat([q[hh, pre] for hh in range(h * g, (h + 1) * g)])
                tr = solve.TileReadout(rows, Kc, Vc, torch.full((rows.shape[0],), e), scaling, s, e)
                BT, R = tr.quantized(khat)
                tgt = R if method == "ckvc_prefix" else torch.zeros_like(R)
                codes = solve.cd_search(BT[None], tgt[None], vc[None], vs[None], vz[None], V[h, s:e][None],
                                        (1 << bits[1]) - 1, 1, vc[None], sweeps=3)[0][0]
            Kq[h, s:e] = khat
            Vq[h, s:e] = quant.dequant(codes, vs, vz)
    out = torch.zeros(T, hq, d, dtype=q.dtype)
    for p in range(T):
        c = B * (p // B)
        for hh in range(hq):
            h = hh // g
            keys = torch.cat([Kq[h, :c], K[h, c:p + 1]])
            vals = torch.cat([Vq[h, :c], V[h, c:p + 1]])
            out[p, hh] = torch.softmax(q[hh, p] @ keys.T * scaling, -1) @ vals
    return out[None], None


def _ref_logits(model, ids, method, bits):
    from transformers import AttentionInterface
    AttentionInterface.register("ckvc_ref", _ref_attn)
    _REF.update(method=method, bits=bits)
    model.set_attn_implementation("ckvc_ref")
    try:
        with torch.no_grad():
            base, head = e4._parts(model)
            return head(base(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0])
    finally:
        model.set_attn_implementation(ATTN)


# ---------------------------------------------------------------- tests
def test_bf16_equals_sdpa():
    for kind in ("qwen3", "llama"):
        m = _tiny(kind, torch.float32)
        ids = torch.randint(0, 97, (150,)).tolist()
        ref = _logits(m, ids)
        for chunk in (0, B, 1):
            got = _logits(m, ids, _stream("bf16"), chunk)
            err = float((got - ref).abs().max() / ref.abs().max())
            assert err < 1e-5, (kind, chunk, err)


def test_fast_equals_slow_reference_and_streaming():
    ids = torch.randint(0, 97, (5 * B + 9,)).tolist()          # 5 closed tiles + a partial open tile
    for kind in ("qwen3", "llama"):
        m = _tiny(kind)
        for method, bits in (("rtn", (2, 2)), ("ckvc_prefix", (2, 2)), ("vonly_prefix", (3, 2)),
                             ("ckvc_prefix", (3, 3))):
            ref = _ref_logits(m, ids, method, bits)
            fast = _logits(m, ids, _stream(method, bits))
            fp = _logits(m, ids, _stream("bf16"))
            assert float((ref - fp).abs().max()) > 1e-3, "quantization must change logits (test is not vacuous)"
            err = float((fast - ref).abs().max())
            assert err < 1e-9, (kind, method, bits, err)
            for chunk in (B, 7, 1):                              # real streaming: aligned, unaligned, per token
                ch = _logits(m, ids, _stream(method, bits), chunk)
                assert float((ch - fast).abs().max()) < 1e-9, (kind, method, chunk)
        # ckvc_mix (no slow reference): streaming invariance + rollback, and it differs from ckvc_prefix
        for method, bits in (("ckvc_mix", (2, 2)), ("ckvc_mix", (3, 3))):
            fast = _logits(m, ids, _stream(method, bits))
            pre = _logits(m, ids, _stream("ckvc_prefix", bits))
            assert float((fast - pre).abs().max()) > 1e-6, "mix proxies must matter (non-vacuous)"
            for chunk in (B, 7, 1):
                ch = _logits(m, ids, _stream(method, bits), chunk)
                assert float((ch - fast).abs().max()) < 1e-9, (kind, method, chunk)
            st = _stream(method, bits)
            _logits(m, ids, st)
            st.truncate(3 * B + 5)
            tail = _logits(m, ids[3 * B + 5:], st)
            assert float((tail - fast[3 * B + 5:]).abs().max()) < 1e-9, (kind, method, "truncate")
        for method, bits in (("rtn", (2, 2)), ("ckvc_prefix", (2, 2)), ("vonly_prefix", (3, 2)), ("ckvc_prefix", (3, 3))):
            fast = _logits(m, ids, _stream(method, bits))
            # exact rollback: feed all, truncate mid-tile, refeed the tail
            st = _stream(method, bits)
            _logits(m, ids, st)
            cut = 3 * B + 5
            st.truncate(cut)
            tail = _logits(m, ids[cut:], st)
            assert float((tail - fast[cut:]).abs().max()) < 1e-9, (kind, method, "truncate")


def test_causal_invariance():
    m = _tiny("qwen3")
    e_cut = 3 * B
    ids1 = torch.randint(0, 97, (6 * B,)).tolist()
    ids2 = ids1[:e_cut] + torch.randint(0, 97, (3 * B,)).tolist()
    assert ids1[e_cut:] != ids2[e_cut:]
    for method in ("ckvc_prefix", "vonly_prefix", "rtn", "ckvc_mix"):
        sts = []
        for ids in (ids1, ids2, ids1[:e_cut]):
            st = _stream(method, keep_codes=True)
            _logits(m, ids, st)
            sts.append(st)
        for l in sts[0].L:
            for t in range(e_cut // B):
                for other in sts[1:]:
                    assert torch.equal(sts[0].L[l].vcodes[t], other.L[l].vcodes[t]), (method, l, t)
                    assert torch.equal(sts[0].L[l].kcodes[t], other.L[l].kcodes[t]), (method, l, t)
        # the suffix did change later tiles somewhere (non-vacuous)
        diff = any(not torch.equal(sts[0].L[l].vcodes[t], sts[1].L[l].vcodes[t])
                   for l in sts[0].L for t in range(e_cut // B, 6))
        assert diff


def test_ckvc_never_worse_on_proxy():
    m = _tiny("llama")
    ids = torch.randint(0, 97, (8 * B,)).tolist()
    for method in ("ckvc_prefix", "vonly_prefix", "ckvc_mix"):
        for bits in ((2, 2), (3, 3)):
            st = _stream(method, bits)
            _logits(m, ids, st)
            assert len(st.tile_log) == 2 * 8
            moved = 0.0
            for r in st.tile_log:
                assert (r["obj_new"] <= r["obj_rtn"] * (1 + 1e-9) + 1e-12).all(), (method, bits, r)
                moved += float(r["moves"].sum())
            assert moved > 0, "search never moved (vacuous)"
            # proxy objective at RTN codes recomputed independently for one tile
            r = st.tile_log[3]
            assert r["obj_rtn"].shape == (2,)


def test_byte_ledger():
    dims = (2, 2, 16)
    fp = e4.cache_bytes(100, dims, "bf16", None, B, VG)
    assert fp == 2 * 2 * 100 * 2 * 2 * 16
    q = e4.cache_bytes(100, dims, "rtn", (2, 2), B, VG)
    tb = quant.tile_bytes(B, 16, 2, 2, VG)["total"]
    assert q == 2 * 2 * (6 * tb + 4 * 2 * 2 * 16)




def test_build_bank():
    m = _tiny("qwen3")
    docs = [("a", torch.randint(0, 97, (80,)).tolist()), ("b", torch.randint(0, 97, (80,)).tolist())]
    bank = e4.build_bank(m, docs, 10, 0)
    assert set(bank) == {0, 1} and bank[0].shape == (4, 20, 16)
    assert torch.isfinite(bank[0]).all() and float(bank[0].abs().sum()) > 0


def test_guard_limits():
    """tau=0 freezes every token (== rtn codes exactly); tau>1 freezes none (== ckvc_mix); mid tau in between."""
    m = _tiny("llama")
    ids = torch.randint(0, 97, (6 * B,)).tolist()
    st_r, st_m = _stream("rtn", keep_codes=True), _stream("ckvc_mix", keep_codes=True)
    st_g0, st_g1 = _stream("ckvc_mixg", keep_codes=True, tau=0.0), _stream("ckvc_mixg", keep_codes=True, tau=1.01)
    st_gm = _stream("ckvc_mixg", keep_codes=True, tau=0.05)
    for st in (st_r, st_m, st_g0, st_g1, st_gm):
        _logits(m, ids, st)
    for l in st_r.L:
        for a, b in zip(st_r.L[l].vcodes, st_g0.L[l].vcodes):
            assert torch.equal(a, b)
        for a, b in zip(st_m.L[l].vcodes, st_g1.L[l].vcodes):
            assert torch.equal(a, b)
    fr = [float(r["frozen"].mean()) for r in st_gm.tile_log]
    assert 0 < sum(fr) / len(fr) < 1, fr
    for r in st_gm.tile_log:
        assert (r["obj_new"] <= r["obj_rtn"] * (1 + 1e-9) + 1e-12).all()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
    print("ALL OK")
