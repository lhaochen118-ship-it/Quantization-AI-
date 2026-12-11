"""Unit tests for V17.5 CKVC (G0 admission). Run: python -m ckvc.test_ckvc (from research/V17.5_CKVC/code)."""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ckvc import quant, solve  # noqa: E402

torch.manual_seed(0)


def _setup(n=200, d=16, s=96, B=32, m=40, bk=2, bv=2):
    K, V = torch.randn(n, d, dtype=torch.float64), torch.randn(n, d, dtype=torch.float64)
    q = torch.randn(m, d, dtype=torch.float64) * 2
    lim = torch.randint(s + B, n + 1, (m,))
    kc, ks, kz = quant.quant_k_tile(K[s:s + B], bk)
    Kh = quant.dequant(kc, ks, kz)
    vc, vs, vz = quant.quant_v_tile(V[s:s + B], bv, 8)
    return K, V, q, lim, s, B, Kh, vc, vs, vz


def test_exact_identity():
    K, V, q, lim, s, B, Kh, vc, vs, vz = _setup()
    tr = solve.TileReadout(q, K, V, lim, 0.25, s, s + B)
    BT, R = tr.quantized(Kh)
    Vh = V.clone(); Vh[s:s + B] = quant.dequant(vc, vs, vz)
    Kq = K.clone(); Kq[s:s + B] = Kh
    mask = torch.arange(K.shape[0])[None] >= lim[:, None]
    A = torch.softmax(((q @ K.T) * 0.25).masked_fill(mask, -float("inf")), -1)
    Bm = torch.softmax(((q @ Kq.T) * 0.25).masked_fill(mask, -float("inf")), -1)
    direct = Bm @ Vh - A @ V
    ident = BT @ (Vh[s:s + B] - V[s:s + B]) - R
    assert torch.allclose(direct, ident, atol=1e-10), float((direct - ident).abs().max())


def test_centered_rest_identity():
    """R = (A_T - B_T)(V_T - 1 ybar_rest(q)), ybar_rest = A_~T V_~T / (1 - m_A): the Key error acts only through tile
    values centered at the query-dependent mean of the rest of the context (MATHEMATICAL_INSIGHTS MI-175-1)."""
    K, V, q, lim, s, B, Kh, vc, vs, vz = _setup()
    tr = solve.TileReadout(q, K, V, lim, 0.25, s, s + B)
    BT, R = tr.quantized(Kh)
    mA = tr.AT.sum(1, keepdim=True)
    ybar = tr.ArestV / (1 - mA)
    R2 = torch.einsum("mb,mbd->md", tr.AT - BT, V[s:s + B][None] - ybar[:, None, :])
    assert torch.allclose(R, R2, atol=1e-10), float((R - R2).abs().max())


def test_cd_monotone_and_legal():
    K, V, q, lim, s, B, Kh, vc, vs, vz = _setup()
    tr = solve.TileReadout(q, K, V, lim, 0.25, s, s + B)
    BT, R = tr.quantized(Kh)
    Vt = V[s:s + B]
    st = lambda x: x[None]
    codes, res, nm = solve.cd_search(st(BT), st(R), st(vc), st(vs), st(vz), st(Vt), 3, 1, st(vc), sweeps=4)
    l0 = ((BT @ (quant.dequant(vc, vs, vz) - Vt) - R) ** 2).sum()
    l1 = ((BT @ (quant.dequant(codes[0], vs, vz) - Vt) - R) ** 2).sum()
    assert l1 <= l0 + 1e-12
    assert torch.allclose(res[0], BT @ (quant.dequant(codes[0], vs, vz) - Vt) - R, atol=1e-9)
    assert codes.min() >= 0 and codes.max() <= 3 and (codes[0] - vc).abs().max() <= 1
    assert (codes == codes.round()).all()


def test_kswap_monotone():
    torch.manual_seed(1)
    P, B, d = 3, 8, 6
    Q = torch.randn(P, 20, d, dtype=torch.float64)
    H = torch.einsum("pmd,pme->pde", Q, Q)
    Kt = torch.randn(P, B, d, dtype=torch.float64)
    c0, s0, z0 = zip(*[quant.quant_k_tile(Kt[p], 2) for p in range(P)])
    c0, s0, z0 = torch.stack(c0), torch.stack(s0).expand(P, B, d), torch.stack(z0).expand(P, B, d)
    c = solve.kswap_codes(H, Kt, c0, s0, z0, 3, 1)
    f = lambda cc: torch.einsum("pbd,pde,pbe->p", cc * s0 + z0 - Kt, H, cc * s0 + z0 - Kt)
    assert (f(c) <= f(c0) + 1e-9).all() and c.min() >= 0 and c.max() <= 3 and (c - c0).abs().max() <= 1


def test_suffix_invariance():
    """the encoder only sees rows built from positions < tile end: changing every suffix token leaves codes intact"""
    K, V, q, lim, s, B, Kh, vc, vs, vz = _setup()
    e = s + B
    prox = q[:10]
    lim_p = torch.full((10,), e)
    t1 = solve.TileReadout(prox, K, V, lim_p, 0.25, s, e)
    K2, V2 = K.clone(), V.clone()
    K2[e:] = torch.randn_like(K2[e:]); V2[e:] = torch.randn_like(V2[e:])
    t2 = solve.TileReadout(prox, K2, V2, lim_p, 0.25, s, e)
    st = lambda x: x[None]
    c1 = solve.cd_search(st(t1.quantized(Kh)[0]), st(t1.quantized(Kh)[1]), st(vc), st(vs), st(vz), st(V[s:e]), 3, 1, st(vc))[0]
    c2 = solve.cd_search(st(t2.quantized(Kh)[0]), st(t2.quantized(Kh)[1]), st(vc), st(vs), st(vz), st(V2[s:e]), 3, 1, st(vc))[0]
    assert torch.equal(c1, c2)


def test_pack_roundtrip_and_bytes():
    for b in (2, 3, 4):
        c = torch.randint(0, 1 << b, (37, 11))
        assert quant.unpack(quant.pack(c, b), b, c.numel()) == c.reshape(-1).tolist()
    tb = quant.tile_bytes(64, 128, 2, 2, 32)
    assert tb["k_bytes"] == 64 * 128 * 2 // 8 + 512 and tb["v_bytes"] == 2048 + 64 * 4 * 4


def test_quant_grid():
    x = torch.randn(64, 128)
    c, s, z = quant.quant_v_tile(x, 2, 32)
    assert c.min() >= 0 and c.max() <= 3
    assert (quant.dequant(c, s, z) - x).abs().max() <= s.max() * 0.51 + 1e-3


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("ALL OK")
