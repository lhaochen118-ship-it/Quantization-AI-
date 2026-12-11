# tier_slim.py — V14 WP4: 2-D bit allocation, tier rows x SliM column groups (+ S10 fast SliM group search).
#
# Works two ways:
#   * standalone module (tests, CPU analysis): `import tier_slim` imports qlab.py as a module;
#   * inlined into a Kaggle job after qlab.py (+ jobs.py) by build_jobs.py: qlab's names are then globals of the
#     job script, and `qlab` below is a live view of those globals.
#
# Contents
#   slim_search_ref / slim_search_fast   the SBA KL search over k (number of b-1 / b+1 column groups)
#   slim_quantize_fast                   slim_quantize with a search= switch; the fasterquant part is a verbatim
#                                        copy of qlab.slim_quantize (bit-identical given the same k; tested)
#   slim_row_cost / tier_slim_matrix_bits  exact ledger (WP4)
#   tier_slim_curves                     pass 1: per-row SliM D-R curves at t in {2,3,4} on FP inputs (per tg)
#   build_alloc_problem / alloc_tier_slim  Lagrangian allocation at a byte budget (jobs.lagrangian_alloc)
#   BudgetTracker                        final-pass budget reconciliation (the 1-bit charge of tier 2 depends on k)
#   tier_slim_sequential                 final pass, mirrors qlab.slim_sequential's statistics flow
#   slim_sequential_fast                 slim pass with the fast search (same return format as slim_sequential)
#   gate_forced_tier / gate_fast_vs_reference   in-job gates (W5)
import sys, math, time, contextlib

import numpy as np
import torch
import torch.nn.functional as F

if "slim_quantize" in globals() and "decoder_layers" in globals():   # inlined after qlab.py in a job script
    class _GlobalsView:
        def __init__(self, d):
            self.__dict__ = d                  # live: later definitions / monkeypatches are seen
    qlab = _GlobalsView(globals())
else:                                                                  # standalone module
    import qlab

_nullctx = contextlib.nullcontext
TS_TIERS = (2, 3, 4)
ROW_MIX_BITS = 20      # mixed-tier matrix: 16-bit row permutation + 4-bit tier id per row (= qlab.matrix_bits)
PATTERN_BITS = 2       # bits per column group of one group-bit pattern (= qlab.slim_matrix_bits)
FAST_STATS = {"searches": 0, "rechecks": 0, "recheck_cands": 0, "min_rel_gap": float("inf")}


def _resident(layer):
    return getattr(qlab, "resident", _nullctx)(layer)


# ==============================================================================================
# S10 — SliM SBA search
# ==============================================================================================
def _search_H(H_tok, T):
    """The reference's H at search time: 2*T*H_tok, dead diag -> 1, diag += 0.01 (slim_quantize, verbatim)."""
    H = H_tok.clone().float() * (2.0 * T)
    cols = H.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    H[range(cols), range(cols)] += 0.01
    return H


def _search_hinv(H_tok, T, hcache):
    """chol-inverse of the search H (depends on H only: shared by all tiers / group sizes / modules of a group)."""
    if hcache is None:
        return qlab._slim_chol_inv_upper(_search_H(H_tok, T))
    if "hinv_s" not in hcache:
        hcache["hinv_s"] = qlab._slim_chol_inv_upper(_search_H(H_tok, T))
    return hcache["hinv_s"]


def _group_blocks(W, b, g):
    """Per column group: block RTN at b-1, b, b+1 (exactly the blocks the reference assembles per candidate)."""
    cols = W.shape[1]
    return [{bb: qlab._slim_block_rtn(W[:, a:a + g], bb) for bb in (b - 1, b, b + 1)} for a in range(0, cols, g)]


def _assemble(W, blocks, lab, b, g):
    tmp = torch.zeros_like(W)
    for bi, a in enumerate(range(0, W.shape[1], g)):
        tmp[:, a:a + g] = blocks[bi][b - 1 if lab[bi] == 0 else (b + 1 if lab[bi] == 2 else b)]
    return tmp


@contextlib.contextmanager
def _tf32(on):
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = on
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _kl_exact(W, Wts, X, dev):
    """Reference KL errors (same ops, order, TF32 setting and float accumulation as qlab.slim_quantize)."""
    err = np.zeros(len(Wts))
    with _tf32(True):
        for x in X:
            x = x.to(dev).float()
            lt2 = torch.log(F.softmax(x @ W.t(), dim=-1).clamp(min=1e-6))
            for j, wt in enumerate(Wts):
                t1 = F.softmax(x @ wt.t(), dim=-1).clamp(min=1e-6)
                err[j] += float((t1 * (torch.log(t1) - lt2)).sum())
            del lt2
    return err


@torch.no_grad()
def slim_search_ref(W, H_tok, X, b, g, T):
    """Reference search (same result as the search inside qlab.slim_quantize). Returns (k_best, err)."""
    W = W.float(); cols = W.shape[1]; dev = W.device
    nb = math.ceil(cols / g)
    cands = list(range(1, nb // 2))
    if not cands:
        return 0, np.zeros(0)
    sal = qlab._slim_salience(W, qlab._slim_chol_inv_upper(_search_H(H_tok, T)), g)
    blocks = _group_blocks(W, b, g)
    err = _kl_exact(W, [_assemble(W, blocks, qlab._slim_labels(sal, k), b, g) for k in cands], X, dev)
    return cands[int(np.argmin(err / len(X)))], err


@torch.no_grad()
def slim_search_fast(W, H_tok, X, b, g, T, rel_margin=1e-3, mem_bytes=1 << 30, return_info=False, hcache=None):
    """S10 fast SBA search: y_{k+1} = y_k + x_{G_lo} dW_lo^T + x_{G_hi} dW_hi^T (candidates k, k+1 differ in exactly 2
    column groups), candidate increments batched (bmm + cumsum), fp32 (no TF32) for the approximate errors.
    Exactness: every candidate whose approximate error is within rel_margin (relative) of the approximate minimum is
    re-evaluated with the reference arithmetic (_kl_exact: same ops / TF32 / accumulation), and the reference rule
    argmin(err / len(X)) (first index on ties) is applied to those exact values. The reference's choice is therefore
    reproduced whenever |approx - reference| < rel_margin/2 * err_min for all candidates (fp32-vs-TF32 rounding is
    ~1e-5 relative; the in-job gate checks the patterns against the reference on every matrix anyway)."""
    W = W.float(); rows, cols = W.shape; dev = W.device
    nb = math.ceil(cols / g)
    cands = list(range(1, nb // 2))
    if not cands:
        return (0, {"cands": 0}) if return_info else 0
    sal = qlab._slim_salience(W, _search_hinv(H_tok, T, hcache), g)
    blocks = _group_blocks(W, b, g)
    o = sal.argsort()
    W1 = _assemble(W, blocks, qlab._slim_labels(sal, cands[0]), b, g)
    # increments for k -> k+1: group o[k] goes b -> b-1, group o[nb-1-k] goes b -> b+1
    # candidate k = candidate k-1 with group o[k-1] moved b -> b-1 and group o[nb-k] moved b -> b+1
    steps = [(int(o[k - 1]), int(o[nb - k])) for k in cands[1:]]
    gsl = [(a, min(a + g, cols)) for a in range(0, cols, g)]
    full = all(e - a == g for a, e in gsl)
    m = len(steps)
    if m:
        if full:
            idx = torch.stack([torch.cat([torch.arange(*gsl[lo], device=dev), torch.arange(*gsl[hi], device=dev)])
                               for lo, hi in steps])                                     # [m, 2g]
            DW = torch.stack([torch.cat([blocks[lo][b - 1] - blocks[lo][b], blocks[hi][b + 1] - blocks[hi][b]], 1).t()
                              for lo, hi in steps])                                      # [m, 2g, rows]
        else:
            DW = None
    errf = np.zeros(len(cands))
    T_ = max(int(X[0].reshape(-1, cols).shape[0]), 1)
    per = max(1, int(mem_bytes // (4 * T_ * rows * 4)))        # candidates per chunk (Y, t1, log, product)
    with _tf32(False):
        for x in X:
            x = x.to(dev).float().reshape(-1, cols)
            with _tf32(True):                                    # reference lt2 (identical values)
                lt2 = torch.log(F.softmax(x @ W.t(), dim=-1).clamp(min=1e-6))
            y = x @ W1.t()
            t1 = F.softmax(y, dim=-1).clamp(min=1e-6)
            errf[0] += float((t1 * (torch.log(t1) - lt2)).sum())
            del t1
            for c0 in range(0, m, per):
                c1 = min(c0 + per, m)
                if full:
                    inc = torch.bmm(x[:, idx[c0:c1]].permute(1, 0, 2), DW[c0:c1])      # [c, T, rows]
                else:
                    inc = torch.stack([x[:, gsl[lo][0]:gsl[lo][1]] @ (blocks[lo][b - 1] - blocks[lo][b]).t()
                                       + x[:, gsl[hi][0]:gsl[hi][1]] @ (blocks[hi][b + 1] - blocks[hi][b]).t()
                                       for lo, hi in steps[c0:c1]])
                Y = inc.cumsum_(0).add_(y)
                y = Y[-1].clone()
                t1 = F.softmax(Y, dim=-1).clamp_(min=1e-6)
                e = (t1 * (torch.log(t1) - lt2)).sum((1, 2))
                errf[1 + c0:1 + c1] += e.double().cpu().numpy()
                del inc, Y, t1, e
            del lt2, y
    emin = float(errf.min())
    thr = emin + rel_margin * abs(emin)
    short = [j for j in range(len(cands)) if errf[j] <= thr]
    srt = np.sort(errf)
    gap = float((srt[1] - srt[0]) / max(abs(srt[0]), 1e-30)) if len(srt) > 1 else float("inf")
    FAST_STATS["searches"] += 1
    FAST_STATS["min_rel_gap"] = min(FAST_STATS["min_rel_gap"], gap)
    if len(short) == 1:
        k_best = cands[short[0]]
    else:
        FAST_STATS["rechecks"] += 1; FAST_STATS["recheck_cands"] += len(short)
        ex = _kl_exact(W, [_assemble(W, blocks, qlab._slim_labels(sal, cands[j]), b, g) for j in short], X, dev)
        k_best = cands[short[int(np.argmin(ex / len(X)))]]
    if return_info:
        return k_best, {"cands": len(cands), "err_fast": errf, "shortlist": [cands[j] for j in short], "rel_gap": gap}
    return k_best


@torch.no_grad()
def slim_quantize_fast(W, H_tok, X, b, g, T, percdamp=0.01, search="fast", k_best=None, rel_margin=1e-3,
                       hcache=None):
    """qlab.slim_quantize with a search switch: search in {"fast", "reference"}, or a given k_best. With
    search="reference" this delegates to qlab.slim_quantize itself (reference numerics untouched). Otherwise the
    fasterquant part below is a verbatim copy of qlab.slim_quantize's (bit-identical given the same k; tested)."""
    if search == "reference" and k_best is None:
        return qlab.slim_quantize(W, H_tok, X, b, g, T, percdamp)
    if k_best is None:
        k_best = slim_search_fast(W, H_tok, X, b, g, T, rel_margin=rel_margin, hcache=hcache)
    W = W.clone().float(); cols = W.shape[1]
    nb = math.ceil(cols / g)
    hkey = ("hinv_q", percdamp)
    if hcache is not None and hkey in hcache:
        Hinv = hcache[hkey]                       # same H -> same value (cached across tiers / group sizes)
    else:
        H = _search_H(H_tok, T)
        # ---- verbatim from qlab.slim_quantize (after the search) ----
        H[range(cols), range(cols)] += percdamp * torch.mean(torch.diag(H))
        Hinv = qlab._slim_chol_inv_upper(H)
        if hcache is not None:
            hcache[hkey] = Hinv
    lab = qlab._slim_labels(qlab._slim_salience(W, Hinv, g), k_best) if k_best else [1] * nb
    bits = [b - 1 if l == 0 else (b + 1 if l == 2 else b) for l in lab]
    Q = torch.zeros_like(W)
    for bi, a in enumerate(range(0, cols, g)):
        e = min(a + g, cols)
        W1 = W[:, a:e].clone(); Q1 = torch.zeros_like(W1); Err1 = torch.zeros_like(W1); Hinv1 = Hinv[a:e, a:e]
        scale, zero = qlab._slim_sqc_fit(W1, bits[bi])
        for i in range(e - a):
            w = W1[:, i]; d = Hinv1[i, i]
            q = qlab._slim_q(w, bits[bi], scale, zero)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, a:e] = Q1
        W[:, e:] -= Err1.matmul(Hinv[a:e, e:])
    return Q, bits


def k_of_pattern(bits, b):
    """Number of b-1 groups of a SliM pattern (= the searched k; 0 if the search had no candidates)."""
    return sum(1 for x in bits if x == b - 1)


# ==============================================================================================
# Ledger (WP4). Per (row, group): b*n codes + fp16 scale + b-bit zero (1-bit groups: fp16 scale + fp16 mean)
# = qlab.slim_matrix_bits per row; + one 2-bit/group pattern per tier PRESENT in the matrix; + ROW_MIX_BITS per
# row if >1 tier is present (16-bit row permutation + 4-bit tier id, the qlab.matrix_bits convention for tier).
# No act-order index (SliM stores none: static column groups, no permutation).
# ==============================================================================================
def slim_row_cost(bits, cols, g):
    tot = 0.0
    for bi, a in enumerate(range(0, cols, g)):
        n = min(g, cols - a); b = bits[bi]
        tot += b * n + (32 if b == 1 else 16 + b)
    return tot


def tier_slim_matrix_bits(tiers_rows, patterns, cols, g):
    tr = [int(t) for t in tiers_rows]
    present = sorted(set(tr))
    cost = {t: slim_row_cost(patterns[t], cols, g) for t in present}
    tot = sum(cost[t] * tr.count(t) for t in present)
    tot += sum(PATTERN_BITS * len(patterns[t]) for t in present)
    if len(present) > 1:
        tot += ROW_MIX_BITS * len(tr)
    return tot


def max_overhead_bits(rows, cols, g, ntiers=len(TS_TIERS)):
    """Conservative per-matrix overhead reserved by the allocator (all tiers present, mixed)."""
    return PATTERN_BITS * math.ceil(cols / g) * ntiers + ROW_MIX_BITS * rows


# ==============================================================================================
# Per-layer statistics, exactly as qlab.slim_sequential: one pass through the layer, H (per token) and the
# per-sample inputs X of the first module of each LINEAR_GROUP.
# ==============================================================================================
def _layer_stats(layer, cache, dev, propagate=False):
    heads = [qlab.get_sub(layer, grp[0]) for grp in qlab.LINEAR_GROUPS]
    accs = [qlab.HessAcc(m.in_features, dev) for m in heads]; Xs = [[] for _ in heads]

    def mk(a, xl):
        def hk(m, i, o):
            a.add(i[0]); xl.append(i[0].reshape(-1, i[0].shape[-1]).detach())
        return hk
    hs_ = [m.register_forward_hook(mk(a, xl)) for m, a, xl in zip(heads, accs, Xs)]
    try:
        for si in range(len(cache)):
            hs, kw = cache[si]
            out = qlab.run_layer(layer, hs, kw)
            if propagate:                     # FP pass: weights unchanged -> stats and propagation in one pass
                cache[si] = (out, kw)
    finally:
        for h in hs_:
            h.remove()
    return [(grp, a.get(), X) for grp, a, X in zip(qlab.LINEAR_GROUPS, accs, Xs)]


def _quant_fn(search):
    """(W, H_tok, X, t, g, T, hcache) -> (Q, bits). "reference" = qlab.slim_quantize itself (no cache)."""
    if search == "reference":
        return lambda W, H, X, t, g, T, hcache=None: qlab.slim_quantize(W, H, X, t, g, T)
    if search == "fast":
        return lambda W, H, X, t, g, T, hcache=None: slim_quantize_fast(W, H, X, t, g, T, search="fast",
                                                                        hcache=hcache)
    raise ValueError(search)


# ==============================================================================================
# Pass 1: per-row SliM D-R curves on FP inputs
# ==============================================================================================
@torch.no_grad()
def tier_slim_curves(model, samples, dev, tgs=(64, 128), tiers=TS_TIERS, search="fast", log_every=7):
    """Non-modifying FP pass (statistics flow of slim_sequential; FP inputs at every layer, like the tier pass 1).
    Returns {tg: {(li, name): {"E": [rows, len(tiers)] float64 cpu (row_output_error with the per-token H),
                               "C": [rows, len(tiers)] float64 row costs, "patterns": {t: bits}}}}."""
    qf = _quant_fn(search)
    layers = qlab.decoder_layers(model)
    cache = qlab.capture_layer0_inputs(model, samples, dev)
    T = cache[0][0].shape[-2]
    out = {tg: {} for tg in tgs}
    for li, layer in enumerate(layers):
        with _resident(layer):
            stats = _layer_stats(layer, cache, dev, propagate=True)
            for grp, H, X in stats:
                hc = {}                                    # Hinv cache shared by the group's modules
                for n in grp:
                    W = qlab.get_sub(layer, n).weight.data
                    cols = W.shape[1]
                    for tg in tgs:
                        E, C, pats = [], [], {}
                        for t in tiers:
                            Q, bits = qf(W, H, X, t, tg, T, hc)
                            pats[t] = bits
                            E.append(qlab.row_output_error(W, Q, H).double().cpu())
                            C.append(torch.full((W.shape[0],), slim_row_cost(bits, cols, tg), dtype=torch.float64))
                            del Q
                        out[tg][(li, n)] = {"E": torch.stack(E, 1), "C": torch.stack(C, 1), "patterns": pats}
                X.clear()
            del stats
        if li % log_every == 0 or li == len(layers) - 1:
            qlab.log(f"  tier_slim curves layer {li} done")
    del cache
    return out


# ==============================================================================================
# Allocation
# ==============================================================================================
def build_alloc_problem(curves_tg, fis, tg, tiers=TS_TIERS):
    """D = per-row Fisher x SliM row output error; C = exact per-row cost at each tier's pass-1 pattern.
    fixed = conservative overhead (every matrix mixed, all tier patterns stored)."""
    keys = sorted(curves_tg)
    Ds, Cs, idx, fixed = [], [], [], 0.0
    for k in keys:
        c = curves_tg[k]
        r = c["E"].shape[0]
        f = fis[k].double().cpu().numpy()[:, None] if fis is not None else 1.0
        Ds.append(c["E"].numpy() * f)
        Cs.append(c["C"].numpy())
        idx.append((k, r))
        cols = len(c["patterns"][tiers[0]])          # number of groups
        fixed += PATTERN_BITS * cols * len(tiers) + ROW_MIX_BITS * r
    return np.concatenate(Ds), np.concatenate(Cs), idx, fixed


def alloc_tier_slim(curves_tg, fis, tg, budget_bits, allocator=None, tiers=TS_TIERS):
    """Lagrangian row allocation at budget_bits (all decoder linears). Returns (tiers per key, pred, planned row
    costs per key, fixed overhead)."""
    allocator = allocator or qlab.lagrangian_alloc
    D, C, idx, fixed = build_alloc_problem(curves_tg, fis, tg, tiers)
    ch = allocator(D, C, budget_bits - fixed)
    alloc, planned, o = {}, {}, 0
    for k, r in idx:
        sel = ch[o:o + r]
        alloc[k] = [tiers[j] for j in sel]
        planned[k] = float(C[o:o + r][np.arange(r), sel].sum())
        o += r
    return alloc, float(D[np.arange(len(ch)), ch].sum()), planned, fixed


class BudgetTracker:
    """Final-pass allocation callback. The final pass re-runs the SliM search per tier on quantised-prefix inputs,
    so a tier's pattern (and, at t=2, its 1-bit (scale, mean) charges) can differ from pass 1. Rows keep their
    planned tier; if the realised row bytes of a matrix exceed (planned + carried slack), rows are moved one tier
    down in increasing dD/dC order (final-pass curves x Fisher) until they fit; if bytes are left, rows are moved
    one tier up in decreasing dD/dC order while they fit. The difference is carried to the next matrix, so the
    total row bytes never exceed the planned total unless the very last matrices cannot repay (logged)."""

    def __init__(self, alloc, planned, fis, tiers=TS_TIERS):
        self.alloc, self.planned, self.fis, self.tiers = alloc, planned, fis, list(tiers)
        self.carry = 0.0
        self.moves = {"down": 0, "up": 0}

    def __call__(self, li, n, info):
        k = (li, n)
        ti = {t: j for j, t in enumerate(self.tiers)}
        ch = np.array([ti[t] for t in self.alloc[k]])
        C = info["C"].numpy(); r = C.shape[0]
        f = self.fis[k].double().cpu().numpy()[:, None] if self.fis is not None else 1.0
        D = info["E"].numpy() * f
        ar = np.arange(r)
        target = self.planned[k] + self.carry
        cost = float(C[ar, ch].sum())
        if cost > target:
            while cost > target:
                can = ch > 0
                if not can.any():
                    break
                dn = np.maximum(ch - 1, 0)
                dC = C[ar, ch] - C[ar, dn]; dD = D[ar, dn] - D[ar, ch]
                eff = np.where(can & (dC > 0), dD / np.where(dC > 0, dC, 1), np.inf)
                for i in np.argsort(eff, kind="stable"):
                    if not np.isfinite(eff[i]) or cost <= target:
                        break
                    ch[i] -= 1; cost -= dC[i]; self.moves["down"] += 1
                if not np.isfinite(eff).any():
                    break
        else:
            up = np.minimum(ch + 1, len(self.tiers) - 1)
            dC = C[ar, up] - C[ar, ch]; dD = D[ar, ch] - D[ar, up]
            ok = (ch < len(self.tiers) - 1) & (dC > 0) & (dD > 0)
            eff = np.where(ok, dD / np.where(dC > 0, dC, 1), -np.inf)
            for i in np.argsort(-eff, kind="stable"):
                if not np.isfinite(eff[i]):
                    break
                if dC[i] <= target - cost:
                    ch[i] += 1; cost += dC[i]; self.moves["up"] += 1
        self.carry = target - cost
        return [self.tiers[j] for j in ch]


# ==============================================================================================
# Final pass (sequential driver; statistics flow of qlab.slim_sequential)
# ==============================================================================================
def _tiers_for(alloc, li, n, rows):
    if isinstance(alloc, int):
        return [alloc] * rows
    return [int(t) for t in alloc[(li, n)]]


@torch.no_grad()
def tier_slim_matrix(W, H, X, T, tg, tiers_rows=None, alloc_fn=None, key=None, search="fast", tiers=TS_TIERS,
                     need_all=False, hcache=None):
    """Quantise one matrix: row r <- row r of SliM(W, mean t_r, group tg, that tier's searched pattern).
    tiers_rows: fixed per-row tiers; or alloc_fn(li, n, info) called with the final-pass curves of all tiers.
    Returns (Q, tiers_rows, patterns {t: bits} of the tiers present, info or None)."""
    qf = _quant_fn(search)
    rows, cols = W.shape
    compute = list(tiers) if (alloc_fn is not None or need_all) else sorted(set(tiers_rows))
    Qs, pats = {}, {}
    for t in compute:
        Qs[t], pats[t] = qf(W, H, X, t, tg, T, hcache)
    info = None
    if alloc_fn is not None or need_all:
        info = {"E": torch.stack([qlab.row_output_error(W, Qs[t], H).double().cpu() for t in tiers], 1),
                "C": torch.stack([torch.full((rows,), slim_row_cost(pats[t], cols, tg), dtype=torch.float64)
                                  for t in tiers], 1), "patterns": pats}
    if alloc_fn is not None:
        tiers_rows = [int(t) for t in alloc_fn(key[0], key[1], info)]
    present = sorted(set(tiers_rows))
    if len(present) == 1:
        Q = Qs[present[0]]                                     # forced tier: exactly SliM's output
    else:
        tr = torch.as_tensor(tiers_rows, device=W.device)
        Q = torch.empty_like(Qs[present[0]])
        for t in present:
            msk = tr == t
            Q[msk] = Qs[t][msk]
    return Q, tiers_rows, {t: pats[t] for t in present}, info


@torch.no_grad()
def gate_forced_tier(layer, stats, T, b, tg, ref_search="reference", search="fast"):
    """W5 gate (i) on one layer's statistics: tier_slim with every row forced to tier b must give weights
    bit-identical to SliM at (b, tg) (ref_search: "reference" = qlab.slim_quantize, or "fast"). Does not modify
    the layer. Returns (ok, details)."""
    ref = _quant_fn(ref_search)
    det = {}
    for grp, H, X in stats:
        hc = {}
        for n in grp:
            W = qlab.get_sub(layer, n).weight.data
            Qs, bs = ref(W, H, X, b, tg, T)
            Qt, _, pats, _ = tier_slim_matrix(W, H, X, T, tg, tiers_rows=[b] * W.shape[0], search=search, hcache=hc)
            Ws, Wt = Qs.to(W.dtype), Qt.to(W.dtype)      # what is written into the model
            det[n] = {"equal": bool(torch.equal(Qs, Qt) and torch.equal(Ws, Wt) and pats[b] == bs),
                      "max_abs": float((Qs - Qt).abs().max())}
    return all(v["equal"] for v in det.values()), det


@torch.no_grad()
def tier_slim_sequential(model, samples, alloc_or_callback, tg, dev, search="fast", tiers=TS_TIERS,
                         gate_forced=(), gate_ref_search="reference", keep_curves=False, log_every=7):
    """Final tier_slim pass. Statistics flow of qlab.slim_sequential: per layer ONE pass through the not-yet-quantised
    layer (H and per-sample inputs of every LINEAR_GROUP), every linear quantised, then the next layer's inputs are
    the quantised layer's outputs.
      alloc_or_callback: int (all rows that tier), {(li, n): per-row tiers}, or callable(li, n, info) -> per-row tiers
        (info: final-pass "E", "C" [rows, len(tiers)], "patterns"; e.g. a BudgetTracker).
      gate_forced: [(b, tg_b[, ref_search]), ...] -> gate_forced_tier asserted on layer 0 (before it is modified);
        raises AssertionError on a mismatch.
    Returns {"alloc": {key: tiers}, "patterns": {key: {t: bits}}, "bits": ledger bits, "weights": #weights,
             "bpw": bits / weights, "gates": {...}, "curves": {key: info} (if keep_curves)}."""
    layers = qlab.decoder_layers(model)
    cache = qlab.capture_layer0_inputs(model, samples, dev)
    T = cache[0][0].shape[-2]
    cb = alloc_or_callback if callable(alloc_or_callback) else None
    res = {"alloc": {}, "patterns": {}, "bits": 0.0, "weights": 0, "gates": {}, "curves": {}}
    for li, layer in enumerate(layers):
        with _resident(layer):
            stats = _layer_stats(layer, cache, dev)
            if li == 0:
                for gt in gate_forced:
                    gb, gtg = gt[0], gt[1]
                    rs = gt[2] if len(gt) > 2 else gate_ref_search
                    ok, det = gate_forced_tier(layer, stats, T, gb, gtg, ref_search=rs, search=search)
                    res["gates"][f"forced_b{gb}_g{gtg}_{rs}"] = ok
                    if not ok:
                        raise AssertionError(f"tier_slim forced-tier gate failed (b={gb}, tg={gtg}, ref={rs}): {det}")
                    qlab.log(f"  gate forced tier b={gb} tg={gtg} vs slim({rs}): bit-identical")
            for grp, H, X in stats:
                hc = {}
                for n in grp:
                    m = qlab.get_sub(layer, n)
                    W = m.weight.data
                    tr = None if cb else _tiers_for(alloc_or_callback, li, n, W.shape[0])
                    Q, tr, pats, info = tier_slim_matrix(W, H, X, T, tg, tiers_rows=tr, alloc_fn=cb, key=(li, n),
                                                         search=search, tiers=tiers, need_all=keep_curves,
                                                         hcache=hc)
                    m.weight.data.copy_(Q.to(m.weight.dtype))
                    res["alloc"][(li, n)] = tr
                    res["patterns"][(li, n)] = pats
                    if keep_curves:
                        res["curves"][(li, n)] = info
                    res["bits"] += tier_slim_matrix_bits(tr, pats, W.shape[1], tg)
                    res["weights"] += W.numel()
                    del Q
                X.clear()
            del stats
            for si in range(len(cache)):
                hs, kw = cache[si]
                cache[si] = (qlab.run_layer(layer, hs, kw), kw)
        if li % log_every == 0 or li == len(layers) - 1:
            qlab.log(f"  tier_slim layer {li} done")
    del cache
    res["bpw"] = res["bits"] / max(res["weights"], 1)
    return res


def slim_sequential_fast(model, samples, b, g, dev, search="fast"):
    """SliM pass with the fast search; same return format as qlab.slim_sequential: ({(li, n): bits}, bpw)."""
    r = tier_slim_sequential(model, samples, int(b), g, dev, search=search)
    return {k: v[int(b)] for k, v in r["patterns"].items()}, r["bpw"]


# ==============================================================================================
# In-job gate (ii): fast-search patterns == reference patterns on every matrix
# ==============================================================================================
def _norm_alloc(a):
    out = {}
    for k, v in a.items():
        if isinstance(k, str):
            li, n = k.split("|", 1); k = (int(li), n)
        out[(int(k[0]), k[1])] = [int(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]
    return out


def gate_fast_vs_reference(alloc_fast, alloc_ref):
    """alloc_*: {(li, n) or "li|n": bits (list / int8 tensor, as slim_sequential / alloc_slim.pt)}.
    Returns (ok, {"n": #matrices, "mismatch": [keys...], "missing": [...]})."""
    a, r = _norm_alloc(alloc_fast), _norm_alloc(alloc_ref)
    mism = [f"{k[0]}|{k[1]}" for k in sorted(r) if k in a and a[k] != r[k]]
    missing = [f"{k[0]}|{k[1]}" for k in sorted(set(r) ^ set(a))]
    return (not mism and not missing), {"n": len(r), "mismatch": mism, "missing": missing}


def slim_bits_from_alloc(alloc, shapes, g):
    """SliM ledger (qlab.slim_matrix_bits) from stored patterns: bytes depend only on the patterns."""
    a = _norm_alloc(alloc)
    return sum(qlab.slim_matrix_bits(a[k], shapes[k][0], shapes[k][1], g) for k in a)
