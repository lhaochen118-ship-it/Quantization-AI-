"""V17.5 CKVC core: exact signed decomposition of the attention read error of one quantized tile, and legal
fixed-grid Value-code search (batched over independent problems).

For query rows q (each with a causal key limit), keys K[0:n], values V, tile T=[s,e) whose keys are replaced by K_hat:
    A = softmax(q K^T * scale + mask), Bm = same with K_hat on T
    out_err = Bm_T V_hat_T + Bm_~T V_~T - A V = Bm_T dV - R,   R = (A - Bm) V,  dV = V_hat_T - V_T
This is an exact identity (no Taylor expansion). Which rows exist at encode time (causal proxies) and which are
evaluation-only (future queries) is decided by the caller; nothing here looks at the future."""
import torch


class TileReadout:
    """Shared FP part of the readout of a set of rows against one KV head; per-bit K_hat tiles are cheap."""

    def __init__(self, q, K, V, lim, scale, s, e):
        n = K.shape[0]
        self.s, self.e = s, e
        lg = (q @ K.T) * scale
        mask = torch.arange(n, device=q.device)[None, :] >= lim[:, None]
        lg = lg.masked_fill(mask, float("-inf"))
        self.mask_t = mask[:, s:e]
        m = lg.amax(-1, keepdim=True)
        self.m = m
        ex = torch.exp(lg - m)
        self.ZA = ex.sum(-1, keepdim=True)
        exT = ex[:, s:e]
        self.Zrest = self.ZA - exT.sum(-1, keepdim=True)
        self.AT = exT / self.ZA
        A_rest = ex / self.ZA
        A_rest[:, s:e] = 0
        self.ArestV = A_rest @ V                      # [m, dv]
        self.VT = V[s:e]
        self.q = q
        self.scale = scale
        self.massA = self.AT.sum(-1)

    def quantized(self, K_hat_T):
        lt = (self.q @ K_hat_T.T) * self.scale
        lt = lt.masked_fill(self.mask_t, float("-inf"))
        m2 = torch.maximum(self.m, lt.amax(-1, keepdim=True))   # quantized tile logits may exceed the FP max
        f = torch.exp(self.m - m2)
        exq = torch.exp(lt - m2)
        ZB = self.Zrest * f + exq.sum(-1, keepdim=True)
        BT = exq / ZB
        # R = A V - B V with V fp: tile part (AT-BT)VT, rest part ArestV * (1 - ZA/ZB) (both Z on the m2 shift)
        R = (self.AT - BT) @ self.VT + self.ArestV * (1 - self.ZA * f / ZB)
        return BT, R


def cd_search(BT, target, codes0, step, zero, Vt, qmax, window, codes_rtn, sweeps=3, frozen=None):
    """Batched coordinate descent over integer V codes. Shapes: BT [P,m,B], target [P,m,dv], codes/step/zero/Vt/
    codes_rtn [P,B,dv]. Objective per problem ||BT dV - target||_F^2 is separable over value channels, so each
    token-row step updates all channels at once. Moves are +-1 code, kept in [0,qmax] and |code-rtn|<=window.
    Monotone non-increasing by construction. Returns codes, residual, accepted moves [P]."""
    codes = codes0.clone()
    dV = codes * step + zero - Vt
    res = torch.bmm(BT, dV) - target
    col2 = (BT * BT).sum(1)                                     # [P,B]
    P, m, B = BT.shape
    nm = torch.zeros(P, device=BT.device)
    for _ in range(sweeps):
        ch = 0
        for i in range(B):
            b = BT[:, :, i]                                     # [P,m]
            g = torch.einsum("pm,pmd->pd", b, res)              # [P,dv]
            c2 = col2[:, i:i + 1]
            st = step[:, i]
            best = torch.zeros_like(g)
            bestd = torch.zeros_like(g)
            for sg in (-1.0, 1.0):
                nc = codes[:, i] + sg
                ok = (nc >= 0) & (nc <= qmax) & ((nc - codes_rtn[:, i]).abs() <= window)
                if frozen is not None:                          # retrieval guard: token keeps its RTN code
                    ok = ok & ~frozen[:, i:i + 1]
                d = sg * st
                dl = 2 * d * g + d * d * c2
                better = ok & (dl < best - 1e-12 * (1 + best.abs()))
                best = torch.where(better, dl, best)
                bestd = torch.where(better, torch.full_like(g, sg), bestd)
            mv = bestd != 0
            if bool(mv.any()):
                codes[:, i] += bestd
                res += b[:, :, None] * (bestd * st)[:, None, :]
                k = mv.sum(-1)
                nm += k
                ch += int(k.sum())
        if ch == 0:
            break
    return codes, res, nm


def ridge_dv(BT, target, gamma_rel):
    G = torch.bmm(BT.transpose(1, 2), BT)
    lam = gamma_rel * (G.diagonal(dim1=1, dim2=2).mean(-1) + 1e-12)
    eye = torch.eye(G.shape[1], dtype=G.dtype, device=G.device)
    rhs = torch.bmm(BT.transpose(1, 2), target)
    # QR-A02: magma batched getrf crashes (illegal memory access) on T4 / torch 2.11+cu130 -> solve small SPD systems on CPU in fp64
    out = torch.linalg.solve((G + lam[:, None, None] * eye).cpu().double(), rhs.cpu().double())
    return out.to(device=G.device, dtype=G.dtype)


def round_legal(Vt, dV, step, zero, qmax, window, codes_rtn):
    c = torch.round((Vt + dV - zero) / step)
    return torch.minimum(torch.maximum(c, codes_rtn - window), codes_rtn + window).clamp(0, qmax)


def kswap_codes(H, Kt, codes0, step, zero, qmax, window, sweeps=2):
    """Zero-byte KEY-side baseline (reviewer objection O2, SQuat-like): per key token choose legal +-1 K codes that
    minimize the proxy score error e^T H e, e = K_hat_i - K_i, H = sum over proxy queries q q^T (d x d, per problem).
    Separable across key tokens; coordinate descent over channels, vectorized over (problem, token).
    Shapes: H [P,d,d]; Kt/codes0/step/zero [P,B,d]. Returns codes."""
    codes = codes0.clone()
    e = codes * step + zero - Kt                                  # [P,B,d]
    He = torch.einsum("pcd,pbd->pbc", H, e)                       # [P,B,d]
    diag = H.diagonal(dim1=1, dim2=2)                             # [P,d]
    d = Kt.shape[-1]
    for _ in range(sweeps):
        ch = 0
        for c in range(d):
            st = step[:, :, c]
            best = torch.zeros_like(st)
            bestd = torch.zeros_like(st)
            for sg in (-1.0, 1.0):
                nc = codes[:, :, c] + sg
                ok = (nc >= 0) & (nc <= qmax) & ((nc - codes0[:, :, c]).abs() <= window)
                dl = 2 * sg * st * He[:, :, c] + st * st * diag[:, c:c + 1]
                better = ok & (dl < best - 1e-12 * (1 + best.abs()))
                best = torch.where(better, dl, best)
                bestd = torch.where(better, torch.full_like(st, sg), bestd)
            if bool((bestd != 0).any()):
                delta = bestd * st                                # [P,B]
                codes[:, :, c] += bestd
                He += delta[:, :, None] * H[:, :, c][:, None, :]   # H symmetric: column c
                ch += int((bestd != 0).sum())
        if ch == 0:
            break
    return codes
