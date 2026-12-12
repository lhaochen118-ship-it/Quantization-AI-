"""V17.6 CellGuard: discrete gauge geometry of W/A quantization at the down_proj input.

Function-preserving gauge: Y = X W^T = (X D)(W D^-1)^T, D = diag(d), d>0 (folded into up_proj rows / down_proj columns).
Quantizers (fixed during search, theorem regime): activation static per-tensor symmetric scale s_a, weight per-output-row
symmetric scale s_w. Q(z; s) = s * clip(round(z/s), -L, L).

Fast exact coordinate scan. For channel j with the others frozen, residual R_j = Y - sum_{k!=j} u_k v_k^T and
loss(z) = ||R_j||^2 - 2 u(z)^T R_j v(z) + ||u(z)||^2 ||v(z)||^2,  u(z) = Q(x_j z; s_a), v(z) = Q(w_j / z; s_w).
Because code(x_ij z) is monotone in x_ij, tokens sorted by x_j fall into <= 2L+1 contiguous code groups for every z;
with prefix sums of the sorted rows of R_j, u(z)^T R_j costs O((2L+1) d_out) per candidate instead of O(n d_out).
The result is identical to the direct evaluation (tested in test_cellguard.py)."""
import torch


def qsym(x, s, L):
    return torch.clamp(torch.round(x / s), -L, L) * s


def scales(X, W, L, pa=0.985, pw=0.98):
    sa = torch.quantile(X.abs().flatten()[:: max(1, X.numel() // 4_000_000)].float(), pa) / L
    sw = torch.quantile(W.abs().float(), pw, dim=1, keepdim=True) / L       # [d_out,1]
    return float(sa.clamp_min(1e-8)), sw.clamp_min(1e-8)


def out_loss(X, W, d, sa, sw, L, mode="static", chunk=2048):
    """sum over tokens of ||x W^T - Q(x d) Q(W/d)^T||^2 (static: per-tensor sa; dyn: per-token absmax)"""
    Wq = qsym(W / d[None, :], sw, L)
    tot = 0.0
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk]
        y = x @ W.T
        xd = x * d[None, :]
        if mode == "static":
            xq = qsym(xd, sa, L)
        else:
            s = (xd.abs().amax(1, keepdim=True) / L).clamp_min(1e-8)
            xq = qsym(xd, s, L)
        tot += float(((y - xq @ Wq.T) ** 2).sum())
    return tot


def balance_d(X, W, lo=0.25, hi=4.0):
    d = torch.sqrt(W.pow(2).mean(0).sqrt() / X.pow(2).mean(0).sqrt().clamp_min(1e-12))
    d = d / torch.exp(torch.log(d).mean())
    return d.clamp(lo, hi)


def smooth_d(X, W, alpha=0.5, lo=0.25, hi=4.0):
    """SmoothQuant migration strength alpha, normalized to geometric mean 1 and clipped to the search box"""
    d = W.abs().amax(0).clamp_min(1e-12).pow(1 - alpha) / X.abs().amax(0).clamp_min(1e-12).pow(alpha)
    d = d / torch.exp(torch.log(d).mean())
    return d.clamp(lo, hi)


def coord_scan(X, W, sa, sw, L, grid, sweeps=2, d0=None, order=None, block=64, La=None):
    """Exact (over the candidate set) coordinate descent on d; grid: candidate multipliers (e.g. geomspace(0.25,4,K));
    the current d_j is always a candidate, so the fit loss is monotone non-increasing. Implementation: u(z)^T R for all
    candidates by one GEMM against the residual at the start of a channel block plus a low-rank correction for the
    channels already changed inside the block (R = R_bs + Up Vp^T); the block update is applied once by GEMM.
    Mathematically identical to the per-channel rank-one residual update (tests: test_cellguard.py).
    La: activation clip level (default L); a huge La with a tiny sa gives the weight-only objective (AWQ/PiSO-W control)."""
    La = L if La is None else La
    n, m = X.shape
    d = torch.ones(m, dtype=X.dtype, device=X.device) if d0 is None else d0.clone()
    U = qsym(X * d[None, :], sa, La)                    # [n,m]
    V = qsym(W / d[None, :], sw, L)                     # [d_out,m]
    R = X @ W.T - U @ V.T
    evals, hist = 0, []
    idx = (order if order is not None else torch.arange(m)).tolist()
    swv = sw[:, 0]
    for sw_ in range(sweeps):
        changed = 0
        for b0 in range(0, m, block):
            Up, Vp = [], []
            for j in idx[b0:b0 + block]:
                z = torch.unique(torch.cat([grid.to(d), d[j:j + 1]]))
                Uz = qsym(X[:, j][None, :] * z[:, None], sa, La)                 # [K,n]
                uR = Uz @ R                                                       # [K,d_out]
                if Up:
                    uR += (Uz @ torch.stack(Up, 1)) @ torch.stack(Vp, 1).T
                uR += (Uz @ U[:, j])[:, None] * V[:, j][None, :]                  # R_j = R + u_j v_j^T
                uu = (Uz * Uz).sum(1)
                Vz = qsym(W[:, j][None, :] / z[:, None], swv[None, :], L)         # [K,d_out]
                val = -2 * (uR * Vz).sum(1) + uu * (Vz * Vz).sum(1)
                evals += len(z)
                best = val.min()
                ok = torch.nonzero(val <= best + 1e-9 * max(1.0, abs(float(best)))).flatten()
                k = ok[torch.argmin(torch.abs(torch.log(z[ok] / d[j])))]          # tie -> closest to current
                if float(z[k]) != float(d[j]):
                    changed += 1
                    nu, nv = Uz[k], Vz[k]
                    Up += [U[:, j].clone(), -nu]
                    Vp += [V[:, j].clone(), nv]
                    d[j] = z[k]
                    U[:, j], V[:, j] = nu, nv
            if Up:
                R += torch.stack(Up, 1) @ torch.stack(Vp, 1).T
        hist.append({"sweep": sw_, "changed": changed, "fit_sse": float((R * R).sum())})
        if changed == 0:
            break
    return d, {"evals": evals, "hist": hist}


def margins(X, d, sa, L):
    """log-distance of each (token, channel) activation to the nearest code boundary under d (cell stability, I03)"""
    a = (X * d[None, :]).abs() / sa
    frac = a - torch.floor(a)
    dist = torch.abs(frac - 0.5)                         # 0 at boundary k+1/2
    clip = a > L + 0.5
    return dist, clip
