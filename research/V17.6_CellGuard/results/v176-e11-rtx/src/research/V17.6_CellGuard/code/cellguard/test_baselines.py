import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cellguard import baselines as Bl  # noqa: E402

torch.manual_seed(0)
n, m, N, L = 256, 48, 600, 7
X = torch.randn(N, n) * torch.exp(torch.randn(n))      # heavy channel spread
X[:, 3] *= 30
W = torch.randn(m, n) / 16
R0 = torch.linalg.qr(torch.randn(n, n))[0]


def test_fp_exact():
    T = Bl.Transform("lrot", R0=R0, Q=Bl.cayley(torch.randn(4, 64, 64) * 0.1))
    assert torch.allclose(T.x(X) @ T.w(W).T, X @ W.T, atol=1e-3)
    T = Bl.Transform("flat", P1=torch.randn(16, 16) + 4 * torch.eye(16), P2=torch.randn(16, 16) + 4 * torch.eye(16))
    assert torch.allclose(T.x(X) @ T.w(W).T, X @ W.T, atol=1e-2, rtol=1e-3)
    T = Bl.Transform("omni", d=torch.rand(n) + 0.5)
    assert torch.allclose(T.x(X) @ T.w(W).T, X @ W.T, atol=1e-3)


def test_training_not_worse_than_init():
    e_rot = Bl.out_err(Bl.Transform("lrot", R0=R0, Q=torch.eye(64).expand(4, 64, 64)), X, W, L)
    T, e = Bl.fit_lrot(X, W, L, R0, block=64, steps=60)
    assert e <= e_rot * (1 + 1e-9), (e, e_rot)
    T, ef = Bl.fit_flat(X, W, L, steps=60, n1=16)
    T, eo = Bl.fit_omni(X, W, L, torch.ones(n), steps=60)
    e_id = Bl.out_err(Bl.Transform("omni", d=torch.ones(n)), X, W, L)
    assert eo <= e_id * (1 + 1e-9)
    print("err identity %.4g rot %.4g lrot %.4g flat %.4g omni %.4g" % (e_id, e_rot, e, ef, eo))


if __name__ == "__main__":
    test_fp_exact(); print("ok fp_exact")
    test_training_not_worse_than_init(); print("ok training")
