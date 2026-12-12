"""Strong learned baselines for one linear layer y = x W^T under static per-tensor activation / per-row weight
symmetric quantization (same quantizer family as CellGuard, D-176-26):

  lrot  SpinQuant-style learned rotation: R = R0 . blockdiag(Cayley(A_k)), R0 a fixed random rotation, A_k skew,
        trained with STE-Adam on the layer output error (layer-wise adaptation; SpinQuant trains R1/R2 end-to-end
        and keeps the down_proj R4 a fixed Hadamard -- we train the down_proj rotation directly, a stronger variant).
  flat  FlatQuant-style: learnable invertible Kronecker transform P = P1 (x) P2 (n = n1 n2), x -> x P,
        W -> W P^{-T}, plus learnable activation (per-tensor) and weight (per-row) clipping, STE-Adam.
  omni  OmniQuant-style: learnable per-channel equivalent scale (LET, no shift: down_proj has no bias to absorb it)
        + learnable per-row weight clipping (LWC), STE-Adam, init from the tuned smoothing gauge.

Every transform is exact in FP (tests in test_baselines.py). Each returns a Transform with x()/w() and the clipping
factors, so the caller (e2.DownQ) applies it online and quantizes with scales = clip * absmax / L."""
import math

import torch


def _q_ste(z, s, L):
    """symmetric fake quant, straight-through for round, gradient flows to s through the clamp and the scale"""
    zc = torch.maximum(torch.minimum(z, L * s), -L * s)
    return zc + (torch.round(zc / s) * s - zc).detach()


def cayley(A):
    """skew A [K,b,b] -> orthogonal (I - A)^{-1} (I + A)"""
    S = A - A.transpose(-1, -2)
    I = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype).expand_as(S)
    return torch.linalg.solve(I - S, I + S)


class Transform:
    """x -> x M, W -> W M^{-T} with M structured; also carries clip factors (ca scalar, cw [out] or None)"""

    def __init__(self, kind, R0=None, Q=None, P1=None, P2=None, d=None, ca=1.0, cw=None):
        self.kind, self.R0, self.Q, self.P1, self.P2, self.d = kind, R0, Q, P1, P2, d
        self.ca, self.cw = ca, cw

    def x(self, x):
        if self.kind == "lrot":
            z = x @ self.R0
            K, b = self.Q.shape[0], self.Q.shape[1]
            return torch.einsum("...kb,kbc->...kc", z.reshape(*z.shape[:-1], K, b), self.Q).reshape(z.shape)
        if self.kind == "flat":
            n1, n2 = self.P1.shape[0], self.P2.shape[0]
            Z = x.reshape(*x.shape[:-1], n1, n2)
            return (self.P1.T @ Z @ self.P2).reshape(x.shape)
        if self.kind == "omni":
            return x * self.d
        raise ValueError(self.kind)

    def w(self, W):
        if self.kind == "lrot":                 # orthogonal: W M^{-T} = W M
            return self.x(W)
        if self.kind == "flat":
            n1, n2 = self.P1.shape[0], self.P2.shape[0]
            Z = W.reshape(W.shape[0], n1, n2)
            return (torch.linalg.inv(self.P1) @ Z @ torch.linalg.inv(self.P2).T).reshape(W.shape)
        if self.kind == "omni":
            return W / self.d
        raise ValueError(self.kind)

    def detach(self):
        f = lambda t: None if t is None else (t.detach() if torch.is_tensor(t) else t)  # noqa: E731
        return Transform(self.kind, f(self.R0), f(self.Q), f(self.P1), f(self.P2), f(self.d),
                         float(self.ca) if torch.is_tensor(self.ca) else self.ca, f(self.cw))


def scales_of(T, X, W, L):
    """static per-tensor activation scale and per-row weight scale from absmax times the clip factors"""
    with torch.no_grad():
        xa = float(T.x(X).abs().max())
        Wt = T.w(W)
        wa = Wt.abs().amax(1, keepdim=True)
        cw = T.cw if T.cw is not None else 1.0
        return max(T.ca * xa / L, 1e-8), (cw * wa / L).clamp_min(1e-8)


def out_err(T, X, W, L, chunk=2048):
    sa, sw = scales_of(T, X, W, L)
    with torch.no_grad():
        Wq = torch.clamp(torch.round(T.w(W) / sw), -L, L) * sw
        tot = 0.0
        for i in range(0, X.shape[0], chunk):
            xb = X[i:i + chunk]
            xq = torch.clamp(torch.round(T.x(xb) / sa), -L, L) * sa
            tot += float(((xb @ W.T - xq @ Wq.T) ** 2).sum())
        return tot / X.shape[0]


def _train(build, params, X, W, L, steps, lr, bs, seed, eval_every=25):
    g = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.Adam(params, lr=lr)
    with torch.no_grad():
        best = (out_err(build().detach(), X, W, L), build().detach())
    for it in range(steps):
        idx = torch.randint(0, X.shape[0], (min(bs, X.shape[0]),), generator=g).to(X.device)
        xb = X[idx]
        T = build()
        xt, Wt = T.x(xb), T.w(W)
        sa = T.ca * xt.detach().abs().max() / L if not torch.is_tensor(T.ca) else T.ca * xt.detach().abs().max() / L
        cw = T.cw if T.cw is not None else 1.0
        sw = (cw * Wt.detach().abs().amax(1, keepdim=True) / L).clamp_min(1e-8)
        loss = ((xb @ W.T - _q_ste(xt, sa, L) @ _q_ste(Wt, sw, L).T) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % eval_every == 0 or it == steps - 1:
            with torch.no_grad():
                Td = build().detach()
                v = out_err(Td, X, W, L)
                if v < best[0]:
                    best = (v, Td)
    return best[1], best[0]


def fit_lrot(X, W, L, R0, block=256, steps=150, lr=2e-3, bs=1024, seed=0):
    n = W.shape[1]
    b = math.gcd(n, block)
    A = torch.zeros(n // b, b, b, device=W.device, requires_grad=True)
    return _train(lambda: Transform("lrot", R0=R0, Q=cayley(A)), [A], X, W, L, steps, lr, bs, seed)


def kron_dims(n, n1=64):
    n1 = math.gcd(n, n1)          # real models: 6144/8192/9728/11008 all = 64 x m
    return n1, n // n1


def fit_flat(X, W, L, steps=150, lr=1e-3, bs=1024, seed=0, n1=64):
    n = W.shape[1]
    n1, n2 = kron_dims(n, n1)
    g = torch.Generator(device="cpu").manual_seed(seed + 5)
    P1 = torch.linalg.qr(torch.randn(n1, n1, generator=g))[0].to(W).requires_grad_(True)   # init = kron rotation
    P2 = torch.linalg.qr(torch.randn(n2, n2, generator=g))[0].to(W).requires_grad_(True)
    la = torch.tensor(4.0, device=W.device, requires_grad=True)                            # sigmoid(4) ~ 0.98
    lw = torch.full((W.shape[0], 1), 4.0, device=W.device, requires_grad=True)
    return _train(lambda: Transform("flat", P1=P1, P2=P2, ca=torch.sigmoid(la), cw=torch.sigmoid(lw)),
                  [P1, P2, la, lw], X, W, L, steps, lr, bs, seed)


def fit_omni(X, W, L, d0, steps=150, lr=5e-3, bs=1024, seed=0, lo=0.25, hi=4.0):
    logd = torch.log(d0.clone().clamp(lo, hi)).requires_grad_(True)
    lw = torch.full((W.shape[0], 1), 4.0, device=W.device, requires_grad=True)
    build = lambda: Transform("omni", d=torch.exp(logd.clamp(math.log(lo), math.log(hi))), cw=torch.sigmoid(lw))  # noqa
    return _train(build, [logd, lw], X, W, L, steps, lr, bs, seed)
