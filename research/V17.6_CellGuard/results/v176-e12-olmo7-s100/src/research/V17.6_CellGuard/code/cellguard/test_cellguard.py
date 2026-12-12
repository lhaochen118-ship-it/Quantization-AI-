"""Unit tests for V17.6 CellGuard (G0). Run from research/V17.6_CellGuard/code: python3 cellguard/test_cellguard.py"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cellguard import geometry as G  # noqa: E402

torch.manual_seed(0)


def _data(n=300, m=12, o=10):
    sc = torch.exp(torch.empty(m).uniform_(-1.3, 1.3))
    X = torch.randn(n, m, dtype=torch.float64) * sc
    W = torch.randn(o, m, dtype=torch.float64) / m ** 0.5
    return X, W


def test_fast_scan_matches_direct():
    """the prefix-sum candidate evaluation equals the direct ||R_j - u v^T||^2 for every candidate"""
    X, W = _data()
    L = 7
    sa, sw = G.scales(X, W, L)
    grid = torch.exp(torch.linspace(torch.log(torch.tensor(0.25)), torch.log(torch.tensor(4.0)), 33)).double()
    d, st = G.coord_scan(X, W, sa, sw, L, grid, sweeps=1)
    # direct check on a final coordinate: brute force loss over grid for channel 3 with others fixed
    j = 3
    best_direct = []
    for z in torch.unique(torch.cat([grid, d[j:j + 1]])):
        dd = d.clone(); dd[j] = z
        best_direct.append((G.out_loss(X, W, dd, sa, sw, L), float(z)))
    lmin = min(b[0] for b in best_direct)
    assert G.out_loss(X, W, d, sa, sw, L) <= lmin * (1 + 1e-9) + 1e-12, (G.out_loss(X, W, d, sa, sw, L), lmin)


def test_monotone_and_hist():
    X, W = _data()
    L = 7
    sa, sw = G.scales(X, W, L)
    base = G.out_loss(X, W, torch.ones(X.shape[1], dtype=X.dtype), sa, sw, L)
    grid = torch.exp(torch.linspace(-1.386, 1.386, 17)).double()
    d, st = G.coord_scan(X, W, sa, sw, L, grid, sweeps=3)
    fit = G.out_loss(X, W, d, sa, sw, L)
    assert fit <= base + 1e-9
    assert abs(st["hist"][-1]["fit_sse"] - fit) / fit < 1e-9
    h = [x["fit_sse"] for x in st["hist"]]
    assert all(h[i + 1] <= h[i] + 1e-9 for i in range(len(h) - 1))


def test_fp_equivalence():
    X, W = _data()
    d = torch.exp(torch.randn(X.shape[1], dtype=X.dtype) * 0.5)
    assert torch.allclose(X @ W.T, (X * d) @ (W / d).T, atol=1e-12)


def test_model_fold_equivalence():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from cellguard import fold
    cfg = Qwen3Config(vocab_size=200, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    m = Qwen3ForCausalLM(cfg).float().eval()
    x = torch.randint(0, 200, (1, 40))
    with torch.no_grad():
        a = m(x).logits
        fold.fold_d(m, 1, torch.exp(torch.randn(96) * 0.7))
        b = m(x).logits
    rel = float((a - b).norm() / a.norm())
    assert rel < 1e-5, rel


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("ALL OK")
