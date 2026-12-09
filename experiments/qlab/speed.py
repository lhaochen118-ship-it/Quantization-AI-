# speed.py — V13 job "speed": does per-row mixed precision ("tier") cost inference speed vs a uniform-bit kernel?
# Inlined by build_jobs.py after qlab.py (uses torch, np, F, math, time, json, os, log, append_jsonl, dump_json,
# finish, PROV, DEV from it). Entry point: job_speed(cfg). Triton is imported lazily (CPU test hosts may lack it).
#
# Packing format ("bit-plane", exact b bits/weight). A matrix W [N=out, K=in] has its rows sorted by bit width into
# contiguous segments [2-bit | 3-bit | 4-bit] (n2, n3, n4 rows; perm[j] = original row of sorted row j). Codes q in
# [0, 2^b) are split into planes packed along K (the input dim), N contiguous (coalesced loads along N):
#   A [K/16, N]  int32  low 2 bits of every row            (16 codes per word, code k%16 at bits 2*(k%16))
#   B [K/32, n3] int32  bit 2 of the 3-bit rows            (32 codes per word)
#   C [K/16, n4] int32  bits 2-3 of the 4-bit rows         (16 codes per word)
# so storage is exactly 2, 3, 4 bits per weight. Zero points (integers in [0, 2^b)) use the SAME plane format along
# the group axis (ZA [ceil(G/16), N], ZB [ceil(G/32), n3], ZC [ceil(G/16), n4]; G = K/g), i.e. b bits per (row, group)
# as in qlab.row_bits_cost (only padding to a whole word when G is not a multiple of 32, e.g. K=14336, g=128 -> G=112).
# Scales S [G, N] fp16. Dequant: w = (q - z) * s; the kernel accumulates x @ (q - z) per group tile (exact small
# integers in fp16, fp32 accumulate) and multiplies by s once per (group, column).
#
# Kernel (one Triton kernel for every method -> fair): program = (BLOCK_N output columns, K split, M block). Per K tile
# (BLOCK_K <= g, so one group per tile) it loads plane A for all columns, plane B only if HAS3 and plane C only if HAS4
# (constexpr), each masked to the columns of that bit width; q = a | b<<2 | c<<2. Uniform b=2/3/4 are the same kernel
# with only that plane present. M == 1: fp32 FMA + reduction (GEMV); M > 1: tl.dot with BLOCK_M >= 16. When there are
# too few column blocks to fill the GPU, split-K with fp32 atomics into a workspace + one cast kernel that also re-zeroes
# the workspace (2 launches). Tier variants:
#   fused          one launch over all segments, output in sorted-row order (permutation folded offline into the
#                  consumer: q/k/v/gate/up -> next op's input columns; o/down -> in-kernel scatter is then needed)
#   fused_perm     one launch, the store scatters columns to the original row order (y[:, perm[j]])
#   seg            one launch per present bit width (uniform kernel on each segment), sorted order
#   seg_scatter    seg + index_copy_ back to original order
# Correctness: every (module, M, method) is checked against an fp32 reference (dequantize then matmul) before timing;
# metric max|y - ref| / max|ref|; abort if > cfg["tol"] (1e-2).
# Timing: per call, L2 flushed (memset of >= 3x L2) before each iteration, CUDA events, median of cfg["iters"]
# (triton.testing.do_bench methodology: GPU time incl. inter-kernel gaps, cold L2). Layer = the 7 Llama-3-8B linears:
# CUDA-graph replay (cold L2) + sum of per-linear medians + eager wall clock (CPU launch-bound, warm L2).

SP_SHAPES = {"q": (4096, 4096), "k": (1024, 4096), "v": (1024, 4096), "o": (4096, 4096),
             "gate": (14336, 4096), "up": (14336, 4096), "down": (4096, 14336)}           # [out, in]
SP_TIER_FRACS = {
    "w3g128": {"down": {2: 0.001, 3: 0.886, 4: 0.112}, "gate": {2: 0.139, 3: 0.835, 4: 0.026},
               "up": {2: 0.022, 3: 0.926, 4: 0.052}, "k": {2: 0.106, 3: 0.561, 4: 0.333},
               "o": {2: 0.001, 3: 0.858, 4: 0.141}, "q": {2: 0.646, 3: 0.306, 4: 0.049},
               "v": {2: 0.0, 3: 0.003, 4: 0.997}},
    "w2g64": {"down": {2: 0.835, 3: 0.164, 4: 0.001}, "gate": {2: 0.97, 3: 0.029, 4: 0.001},
              "up": {2: 0.939, 3: 0.059, 4: 0.003}, "k": {2: 0.631, 3: 0.317, 4: 0.052},
              "o": {2: 0.796, 3: 0.202, 4: 0.002}, "q": {2: 0.944, 3: 0.053, 4: 0.004},
              "v": {2: 0.003, 3: 0.086, 4: 0.911}},
}
SP_PEAK_GBPS = [("RTX PRO 6000", 1792), ("L4", 300), ("T4", 320), ("P100", 732), ("V100", 900), ("A10G", 600),
                ("A100-SXM4-80GB", 2039), ("A100 80GB PCIe", 1935), ("A100", 1555), ("H100 PCIe", 2000),
                ("H100", 3350), ("RTX 4090", 1008), ("RTX 5090", 1792)]
SP_TIER_MODES = ["fused", "fused_perm", "seg", "seg_scatter"]

# Triton source lives in a real file (imported on first use): triton.jit needs inspect.getsource and module globals,
# and the inlined script must import without triton.
SP_KERNEL_SRC = r'''
import triton
import triton.language as tl


@triton.jit
def _plane(P, ld, col, cmask, t, NB: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
           UNPACK: tl.constexpr):
    PER: tl.constexpr = 32 // NB
    if UNPACK == 0:     # gather: each word loaded PER times (L1 hits), no shape ops
        kk = t * BLOCK_K + tl.arange(0, BLOCK_K)
        w = tl.load(P + (kk // PER)[:, None] * ld + col[None, :], mask=cmask[None, :], other=0)
    else:               # load each word once, broadcast + reshape to [BLOCK_K, BLOCK_N]
        WR: tl.constexpr = BLOCK_K // PER
        r = t * WR + tl.arange(0, WR)
        w0 = tl.load(P + r[:, None] * ld + col[None, :], mask=cmask[None, :], other=0)
        w = tl.reshape(tl.broadcast_to(w0[:, None, :], (WR, PER, BLOCK_N)), (BLOCK_K, BLOCK_N))
    sh = (tl.arange(0, BLOCK_K) % PER) * NB
    return (w >> sh[:, None]) & ((1 << NB) - 1)


@triton.jit
def _zero(P, ld, col, cmask, gi, NB: tl.constexpr):
    PER: tl.constexpr = 32 // NB
    w = tl.load(P + (gi // PER) * ld + col, mask=cmask, other=0)
    return (w >> ((gi % PER) * NB)) & ((1 << NB) - 1)


@triton.jit
def qgemm(X, Y, WS, A, B, C, ZA, ZB, ZC, S, PERM,
          M, N, K, stride_xm, stride_ym, n3s, n3e, n4s,
          ldA, ldB, ldC, ldZA, ldZB, ldZC, ldS, TPS,
          G: tl.constexpr, HAS3: tl.constexpr, HAS4: tl.constexpr, PERM_STORE: tl.constexpr,
          ATOMIC: tl.constexpr, USE_DOT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
          BLOCK_K: tl.constexpr, UNPACK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < N
    m3 = nmask & (offs_n >= n3s) & (offs_n < n3e)
    c3 = offs_n - n3s
    m4 = nmask & (offs_n >= n4s)
    c4 = offs_n - n4s
    KT = K // BLOCK_K
    t0 = pid_k * TPS
    t1 = tl.minimum(t0 + TPS, KT)
    if USE_DOT:
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mmask = offs_m < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for t in range(t0, t1):
        gi = (t * BLOCK_K) // G
        q = _plane(A, ldA, offs_n, nmask, t, 2, BLOCK_K, BLOCK_N, UNPACK)
        z = _zero(ZA, ldZA, offs_n, nmask, gi, 2)
        if HAS3:
            q = q | (_plane(B, ldB, c3, m3, t, 1, BLOCK_K, BLOCK_N, UNPACK) << 2)
            z = z | (_zero(ZB, ldZB, c3, m3, gi, 1) << 2)
        if HAS4:
            q = q | (_plane(C, ldC, c4, m4, t, 2, BLOCK_K, BLOCK_N, UNPACK) << 2)
            z = z | (_zero(ZC, ldZC, c4, m4, gi, 2) << 2)
        s = tl.load(S + gi * ldS + offs_n, mask=nmask, other=0.0).to(tl.float32)
        wd = q - z[None, :]
        offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        if USE_DOT:
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mmask[:, None], other=0.0)
            acc += tl.dot(x, wd.to(tl.float16)) * s[None, :]
        else:
            x = tl.load(X + pid_m * stride_xm + offs_k).to(tl.float32)
            acc += tl.sum(x[:, None] * wd.to(tl.float32), axis=0) * s
    if PERM_STORE:
        oc = tl.load(PERM + offs_n, mask=nmask, other=0)
    else:
        oc = offs_n
    if USE_DOT:
        po = offs_m[:, None] * stride_ym + oc[None, :]
        msk = mmask[:, None] & nmask[None, :]
        if ATOMIC:
            tl.atomic_add(WS + po, acc, mask=msk)
        else:
            tl.store(Y + po, acc.to(tl.float16), mask=msk)
    else:
        po = pid_m * stride_ym + oc
        if ATOMIC:
            tl.atomic_add(WS + po, acc, mask=nmask)
        else:
            tl.store(Y + po, acc.to(tl.float16), mask=nmask)


@triton.jit
def ws_cast(WS, Y, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = offs < numel
    v = tl.load(WS + offs, mask=msk, other=0.0)
    tl.store(Y + offs, v.to(tl.float16), mask=msk)
    tl.store(WS + offs, tl.zeros((BLOCK,), dtype=tl.float32), mask=msk)
'''
_SP_MOD = {}


def sp_kernels():
    """Import the Triton kernels (written to a temp file once). Raises if triton is unavailable."""
    if "mod" not in _SP_MOD:
        import importlib.util, tempfile
        d = tempfile.mkdtemp(prefix="qlab_speed_")
        p = os.path.join(d, "qlab_speed_kernels.py")
        with open(p, "w") as fh:
            fh.write(SP_KERNEL_SRC)
        spec = importlib.util.spec_from_file_location("qlab_speed_kernels", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SP_MOD["mod"] = mod
    return _SP_MOD["mod"]


def _sp_cdiv(a, b):
    return -(-a // b)


# ----------------------------------------------------------------------------------------------
# Quantize / pack / unpack (torch; the reference path and the no-Triton fallback)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def sp_quantize(W, bits, g):
    """RTN, qlab.qparams convention. W [N,K]; bits [N] in {2,3,4}. Returns q uint8 [N,K], z uint8 [N,G], s fp16 [N,G]."""
    N, K = W.shape
    assert K % g == 0
    G = K // g
    q = torch.empty(N, K, dtype=torch.uint8, device=W.device)
    z = torch.empty(N, G, dtype=torch.uint8, device=W.device)
    s = torch.empty(N, G, dtype=torch.float16, device=W.device)
    bits = torch.as_tensor(bits, device=W.device).view(-1)
    for r0 in range(0, N, 2048):
        r1 = min(N, r0 + 2048)
        Wg = W[r0:r1].float().view(r1 - r0, G, g)
        maxq = (2.0 ** bits[r0:r1].float() - 1).view(-1, 1, 1)
        xmin = Wg.amin(-1, keepdim=True).clamp(max=0)
        xmax = Wg.amax(-1, keepdim=True).clamp(min=0)
        tie = xmax == xmin
        xmin = torch.where(tie, xmin - 1, xmin)
        xmax = torch.where(tie, xmax + 1, xmax)
        sc = ((xmax - xmin) / maxq).half().float()
        sc = torch.where(sc == 0, torch.full_like(sc, 2.0 ** -24), sc)
        zz = torch.minimum(torch.clamp(torch.round(-xmin / sc), min=0), maxq)
        qq = torch.minimum(torch.clamp(torch.round(Wg / sc) + zz, min=0), maxq)
        q[r0:r1] = qq.view(r1 - r0, K).to(torch.uint8)
        z[r0:r1] = zz.view(r1 - r0, G).to(torch.uint8)
        s[r0:r1] = sc.view(r1 - r0, G).half()
    return q, z, s


def sp_pack_plane(c, nb):
    """c [R, N] integer codes < 2^nb -> int32 [ceil(R/PER), N], PER = 32/nb codes per word along R."""
    per = 32 // nb
    R, N = c.shape
    Rp = _sp_cdiv(R, per) * per
    c = c.to(torch.int64)
    if Rp != R:
        c = torch.cat([c, torch.zeros(Rp - R, N, dtype=torch.int64, device=c.device)], 0)
    out = torch.zeros(Rp // per, N, dtype=torch.int64, device=c.device)
    c = c.reshape(Rp // per, per, N)
    for j in range(per):                      # loop keeps peak memory at ~1 int64 copy of the codes
        out |= c[:, j, :] << (nb * j)
    out = torch.where(out >= 2 ** 31, out - 2 ** 32, out)
    return out.to(torch.int32).contiguous()


def sp_unpack_plane(w, nb, R):
    per = 32 // nb
    sh = (torch.arange(per, device=w.device, dtype=torch.int32) * nb).view(1, per, 1)
    c = (w.unsqueeze(1) >> sh) & ((1 << nb) - 1)
    return c.reshape(-1, w.shape[1])[:R]


def sp_pack(q, z, s, bits_sorted, g, perm=None):
    """Pack rows already sorted by bits (ascending). perm[j] = original row of sorted row j (None: identity)."""
    N, K = q.shape
    G = K // g
    assert K % 32 == 0 and K % g == 0, (K, g)
    b = torch.as_tensor(bits_sorted).view(-1).cpu()
    assert set(b.tolist()) <= {2, 3, 4} and bool((b[1:] >= b[:-1]).all()), "rows must be sorted by bits"
    n2, n3, n4 = int((b == 2).sum()), int((b == 3).sum()), int((b == 4).sum())
    qT, zT = q.t().to(torch.int64), z.t().to(torch.int64)
    P = {"N": N, "K": K, "g": g, "G": G, "n2": n2, "n3": n3, "n4": n4,
         "A": sp_pack_plane(qT & 3, 2), "ZA": sp_pack_plane(zT & 3, 2),
         "B": sp_pack_plane((qT[:, n2:n2 + n3] >> 2) & 1, 1), "ZB": sp_pack_plane((zT[:, n2:n2 + n3] >> 2) & 1, 1),
         "C": sp_pack_plane((qT[:, n2 + n3:] >> 2) & 3, 2), "ZC": sp_pack_plane((zT[:, n2 + n3:] >> 2) & 3, 2),
         "S": s.t().contiguous().half(),
         "perm": None if perm is None else torch.as_tensor(perm, device=q.device).to(torch.int32).contiguous()}
    P["bytes"] = sum(P[k].numel() * P[k].element_size() for k in ("A", "B", "C", "ZA", "ZB", "ZC", "S"))
    P["bytes_codes"] = sum(P[k].numel() * 4 for k in ("A", "B", "C"))
    P["bytes_zeros"] = sum(P[k].numel() * 4 for k in ("ZA", "ZB", "ZC"))
    P["bytes_scales"] = P["S"].numel() * 2
    P["bpw"] = P["bytes"] * 8.0 / (N * K)
    return P


def sp_unpack(P):
    """-> q [N,K] int32, z [N,G] int32 in sorted row order."""
    K, G, n2, n3 = P["K"], P["G"], P["n2"], P["n3"]
    q = sp_unpack_plane(P["A"], 2, K).clone()
    z = sp_unpack_plane(P["ZA"], 2, G).clone()
    if P["n3"]:
        q[:, n2:n2 + n3] |= sp_unpack_plane(P["B"], 1, K) << 2
        z[:, n2:n2 + n3] |= sp_unpack_plane(P["ZB"], 1, G) << 2
    if P["n4"]:
        q[:, n2 + n3:] |= sp_unpack_plane(P["C"], 2, K) << 2
        z[:, n2 + n3:] |= sp_unpack_plane(P["ZC"], 2, G) << 2
    return q.t().contiguous(), z.t().contiguous()


def sp_dequant(P):
    """fp32 [N,K] dequantized weight, sorted row order."""
    q, z = sp_unpack(P)
    g = P["g"]
    return (q - z.repeat_interleave(g, 1)).float() * P["S"].t().float().repeat_interleave(g, 1)


def sp_tier_bits(N, fracs, seed):
    """Row bit widths for fractions {2: f2, 3: f3, 4: f4} (largest remainder), randomly placed (fixed seed)."""
    fr = {int(k): float(v) for k, v in fracs.items()}
    tot = sum(fr.values())
    raw = {b: N * fr.get(b, 0.0) / tot for b in (2, 3, 4)}
    cnt = {b: int(math.floor(raw[b])) for b in raw}
    for b in sorted(raw, key=lambda b: raw[b] - cnt[b], reverse=True)[:N - sum(cnt.values())]:
        cnt[b] += 1
    bits = torch.cat([torch.full((cnt[b],), b, dtype=torch.int64) for b in (2, 3, 4)])
    gen = torch.Generator().manual_seed(seed)
    return bits[torch.randperm(N, generator=gen)]


def sp_build(W, bits_rows, g):
    """W [N,K] (original order), bits per original row -> packed P (rows sorted by bits) + perm."""
    bits_rows = torch.as_tensor(bits_rows).view(-1).cpu()
    perm = torch.argsort(bits_rows, stable=True)
    uniform = bool((bits_rows == bits_rows[0]).all())
    Ws = W if uniform else W[perm.to(W.device)]
    q, z, s = sp_quantize(Ws, bits_rows[perm], g)
    P = sp_pack(q, z, s, bits_rows[perm], g, perm=None if uniform else perm)
    return P


# ----------------------------------------------------------------------------------------------
# Runners: build a zero-arg callable computing y for a fixed x (buffers preallocated -> CUDA-graph capturable)
# ----------------------------------------------------------------------------------------------
_SP_DUMMY = {}


def _sp_dummy(dev, dtype):
    k = (str(dev), dtype)
    if k not in _SP_DUMMY:
        _SP_DUMMY[k] = torch.zeros(1, dtype=dtype, device=dev)
    return _SP_DUMMY[k]


def _sp_next_pow2(x):
    return 1 << max(0, int(x - 1).bit_length())


def sp_runner(P, x, mode="fused", kconf=(64, 128), unpack=1, sms=4, waves=2, split_k=None, backend="triton"):
    """Returns (fn, info). fn() -> y [M,N] fp16. info: launches, out_order ('orig'|'sorted'), split, config."""
    M, K = x.shape
    N = P["N"]
    assert K == P["K"]
    dev = x.device
    perm = P["perm"]
    if perm is None:
        mode = "fused" if mode in ("fused", "fused_perm") else "seg"
    to_orig = perm is not None and mode in ("fused_perm", "seg_scatter")
    out_order = "orig" if (perm is None or to_orig) else "sorted"
    perm_l = perm.long() if perm is not None else None
    if backend == "torch":                              # no-Triton fallback: dequantize every call + cuBLAS
        def fn_t():
            y = F.linear(x, sp_dequant(P).half())
            if to_orig:
                out = torch.empty_like(y)
                out.index_copy_(1, perm_l, y)
                return out
            return y
        return fn_t, {"launches": None, "out_order": out_order, "backend": "torch", "config": None}
    km = sp_kernels()
    BN, BK = kconf
    BK = min(BK, P["g"])
    assert P["g"] % BK == 0 and K % BK == 0 and BK % 32 == 0, (P["g"], K, BK)
    use_dot = M > 1
    BM = min(64, max(16, _sp_next_pow2(M))) if use_dot else 1
    nmb = _sp_cdiv(M, BM) if use_dot else M
    KT = K // BK
    n2, n3, n4 = P["n2"], P["n3"], P["n4"]
    di, df = _sp_dummy(dev, torch.int32), _sp_dummy(dev, torch.float32)
    if mode in ("fused", "fused_perm"):
        segs = [(0, N, None)]
    else:
        segs = [(s, e, b) for (s, e, b) in ((0, n2, 2), (n2, n2 + n3, 3), (n2 + n3, N, 4)) if e > s]
    plan = []
    for (s, e, b) in segs:
        Ns = e - s
        nprog = _sp_cdiv(Ns, BN) * nmb
        if split_k is None:
            sk = max(1, min(KT, _sp_cdiv(waves * sms, nprog)))
        else:
            sk = max(1, min(KT, int(split_k)))
        tps = _sp_cdiv(KT, sk)
        sk = _sp_cdiv(KT, tps)
        plan.append((s, e, b, sk, tps))
    atomic = any(p[3] > 1 for p in plan)
    y = torch.empty(M, N, dtype=torch.float16, device=dev)
    ws = torch.zeros(M, N, dtype=torch.float32, device=dev) if atomic else df
    perm_store = mode == "fused_perm" and perm is not None
    launches = []
    nw = 4 if BN * BK <= 8192 else 8
    for (s, e, b, sk, tps) in plan:
        Ns = e - s
        if b is None:       # fused: all planes, column ranges of the 3/4-bit segments
            has3, has4 = n3 > 0, n4 > 0
            n3s, n3e, n4s = n2, n2 + n3, n2 + n3
            A, ZA, S = P["A"], P["ZA"], P["S"]
            B, ZB = (P["B"], P["ZB"]) if has3 else (di, di)
            C, ZC = (P["C"], P["ZC"]) if has4 else (di, di)
        else:               # one segment: uniform kernel on a column slice
            has3, has4 = b == 3, b == 4
            n3s, n3e = (0, Ns) if has3 else (0, 0)
            n4s = 0 if has4 else Ns
            A, ZA, S = P["A"][:, s:e], P["ZA"][:, s:e], P["S"][:, s:e]
            B, ZB = (P["B"], P["ZB"]) if has3 else (di, di)
            C, ZC = (P["C"], P["ZC"]) if has4 else (di, di)
        lds = [t.stride(0) if t.dim() == 2 else 1 for t in (A, B, C, ZA, ZB, ZC, S)]
        Yv = y[:, s:e]
        WSv = ws[:, s:e] if atomic else df
        args = (x, Yv, WSv, A, B, C, ZA, ZB, ZC, S, perm if perm_store else di,
                M, Ns, K, x.stride(0), N, n3s, n3e, n4s, *lds, tps)
        kw = dict(G=P["g"], HAS3=has3, HAS4=has4, PERM_STORE=perm_store, ATOMIC=atomic, USE_DOT=use_dot,
                  BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, UNPACK=unpack, num_warps=nw)
        launches.append(((_sp_cdiv(Ns, BN), sk, nmb), args, kw))
    out = torch.empty(M, N, dtype=torch.float16, device=dev) if (to_orig and mode == "seg_scatter") else None
    qg, wc = km.qgemm, km.ws_cast
    cgrid = (_sp_cdiv(M * N, 1024),)

    def fn():
        for grid, args, kw in launches:
            qg[grid](*args, **kw)
        if atomic:
            wc[cgrid](ws, y, M * N, BLOCK=1024)
        if out is not None:
            out.index_copy_(1, perm_l, y)
            return out
        return y
    info = {"launches": len(launches) + int(atomic) + int(out is not None), "out_order": out_order,
            "backend": "triton", "config": {"BN": BN, "BK": BK, "BM": BM, "split": [p[3] for p in plan],
                                            "warps": nw, "unpack": unpack}}
    return fn, info


def sp_ref(P, x):
    """fp32 reference in ORIGINAL row order: x @ dequant(W)^T."""
    Wd = sp_dequant(P)
    ys = x.float() @ Wd.t()
    if P["perm"] is None:
        return ys
    y = torch.empty_like(ys)
    y[:, P["perm"].long()] = ys
    return y


def sp_relerr(y, yref_orig, P, out_order):
    ref = yref_orig
    if out_order == "sorted" and P["perm"] is not None:
        ref = yref_orig[:, P["perm"].long()]
    return float((y.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


# ----------------------------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------------------------
def _sp_sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def sp_bench(fn, iters, warmup=10, flush=None):
    """Median ms. CUDA: events per iteration, L2 flushed before each (outside the timed region)."""
    for _ in range(warmup):
        fn()
    _sp_sync()
    ts = []
    if DEV == "cuda":
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        for a, b in ev:
            if flush is not None:
                flush.zero_()
            a.record()
            fn()
            b.record()
        torch.cuda.synchronize()
        ts = [a.elapsed_time(b) for a, b in ev]
    else:
        for _ in range(iters):
            t = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


def sp_wall(fn, iters):
    """Eager back-to-back wall clock per call (CPU launch overhead included; L2 not flushed)."""
    fn()
    _sp_sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    _sp_sync()
    return (time.perf_counter() - t) * 1e3 / iters


def sp_graph(fns):
    """Capture fns (in order) into one CUDA graph; returns replay callable."""
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(2):
            for f in fns:
                f()
    torch.cuda.current_stream().wait_stream(st)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for f in fns:
            f()
    return gr.replay


def sp_peak_gbps(name):
    for k, v in SP_PEAK_GBPS:
        if k.lower() in name.lower():
            return v
    return None


# ----------------------------------------------------------------------------------------------
# Job
# ----------------------------------------------------------------------------------------------
def _sp_methods(include_tier=True):
    ms = [("uniform_w2g64", "u2", "fused"), ("uniform_w3g128", "u3", "fused"), ("uniform_w4g128", "u4", "fused")]
    if include_tier:
        for budget in ("w3g128", "w2g64"):
            ms += [(f"tier_{budget}_{m}", "t_" + budget, m) for m in SP_TIER_MODES]
    return ms


def _sp_probe_triton(dev, unpack):
    """Tiny compile + correctness check of every code path on the device. Raises on failure."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    W = (torch.randn(96, 256, generator=gen) * 0.02).to(dev)
    bits = torch.tensor([2] * 20 + [3] * 40 + [4] * 36)[torch.randperm(96, generator=gen)]
    P = sp_build(W, bits, 64)
    for M in (1, 3):
        x = torch.randn(M, 256, generator=gen).half().to(dev)
        ref = sp_ref(P, x)
        for mode in SP_TIER_MODES:
            for sk in (1, 2):
                fn, info = sp_runner(P, x, mode, (32, 64), unpack, split_k=sk)
                fn()
                e = sp_relerr(fn(), ref, P, info["out_order"])
                if not e < 1e-2:
                    raise RuntimeError(f"probe mismatch unpack={unpack} M={M} mode={mode} split={sk}: {e}")


def job_speed(cfg):
    t_start = time.time()
    PROV["start_utc"] = PROV.get("start_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Ms = [int(m) for m in cfg.get("M", [1, 8, 32])]
    iters = int(cfg.get("iters", 200))
    warmup = int(cfg.get("warmup", 25))
    tol = float(cfg.get("tol", 1e-2))
    seed = int(cfg.get("seed", 0))
    shapes = {k: tuple(v) for k, v in cfg.get("shapes", SP_SHAPES).items()}
    modules = list(cfg.get("modules", list(shapes)))
    fracs = {bud: dict(SP_TIER_FRACS[bud]) for bud in SP_TIER_FRACS}
    for bud, d in (cfg.get("tier_fracs") or {}).items():
        fracs.setdefault(bud, {}).update(d)
    configs = [tuple(c) for c in cfg.get("configs", [(32, 128), (64, 128), (128, 128), (64, 64)])]
    tune = bool(cfg.get("tune", True)) and len(configs) > 1
    tune_iters = int(cfg.get("tune_iters", 15))
    cuda = DEV == "cuda"
    dev = torch.device(DEV)
    sms = torch.cuda.get_device_properties(0).multi_processor_count if cuda else 4
    gpu = torch.cuda.get_device_name() if cuda else "cpu"
    PROV.update({"job": "speed", "cfg": cfg, "gpu": gpu, "sms": sms, "tier_fracs": fracs})
    peak = sp_peak_gbps(gpu) if cuda else None
    PROV["peak_gbps_spec"] = peak
    log(f"speed: gpu={gpu} sms={sms} M={Ms} iters={iters} modules={modules}")
    torch.backends.cuda.matmul.allow_tf32 = False
    flush = None
    if cuda:
        l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or 0
        flush = torch.empty(max(256 << 20, 3 * l2) // 4, dtype=torch.int32, device=dev)
        PROV["l2_bytes"] = l2
        PROV["flush_bytes"] = flush.numel() * 4

    # ---- backend selection: Triton probe (both unpack variants), else torch fallback
    backend = cfg.get("backend", "triton")
    unpack_ok = []
    if backend == "triton":
        try:
            import triton
            PROV["triton"] = triton.__version__
        except Exception as e:
            PROV["triton"] = None
            PROV["triton_error"] = repr(e)
            log("speed: triton import failed -> torch fallback:", repr(e))
            backend = "torch"
    if backend == "triton":
        for u in cfg.get("unpack_modes", [1, 0]):
            try:
                _sp_probe_triton(dev, u)
                unpack_ok.append(u)
            except Exception as e:
                PROV.setdefault("triton_probe_errors", {})[str(u)] = repr(e)[:2000]
                log(f"speed: triton probe unpack={u} FAILED:", repr(e)[:2000])
        if not unpack_ok:
            backend = "torch"
            log("speed: no Triton variant works on this device -> torch fallback (fp16 + dequant+matmul)")
    PROV["backend"] = backend

    # ---- weights, packed matrices, references
    gen = torch.Generator(device="cpu").manual_seed(seed)
    maxM = max(Ms)
    Kset = sorted({shapes[m][1] for m in modules})
    X = {K: torch.randn(maxM, K, generator=gen).half().to(dev) for K in Kset}
    mods = {}
    t0 = time.time()
    for mi, name in enumerate(modules):
        N, K = shapes[name]
        W = (torch.randn(N, K, generator=gen) * 0.02).half().to(dev)
        d = {"W": W, "P": {}, "ref": {}}
        vers = {"u2": (torch.full((N,), 2), 64), "u3": (torch.full((N,), 3), 128), "u4": (torch.full((N,), 4), 128)}
        for bud in ("w3g128", "w2g64"):
            vers["t_" + bud] = (sp_tier_bits(N, fracs[bud][name], seed * 1000 + mi * 10 + len(bud)), 128)
        for v, (bits, g) in vers.items():
            P = sp_build(W, bits, g)
            d["P"][v] = P
            d["ref"][v] = sp_ref(P, X[K])               # fp32, original row order, all maxM rows
        mods[name] = d
        PROV.setdefault("tier_rows", {})[name] = {v: [d["P"][v]["n2"], d["P"][v]["n3"], d["P"][v]["n4"]]
                                                  for v in vers}
        PROV.setdefault("bpw", {})[name] = {v: round(d["P"][v]["bpw"], 4) for v in vers}
    PROV["build_seconds"] = time.time() - t0
    log(f"speed: built {len(modules)} modules x 5 packed versions in {PROV['build_seconds']:.1f}s")

    # ---- choose the unpack variant once (same for every method -> fairness)
    unpack = unpack_ok[0] if unpack_ok else None
    if backend == "triton" and len(unpack_ok) > 1 and "unpack" not in cfg and cuda:
        big = max(modules, key=lambda m: shapes[m][0] * shapes[m][1])
        tm = {}
        for u in unpack_ok:
            tot = 0.0
            for M in sorted({min(Ms), maxM}):
                fn, _ = sp_runner(mods[big]["P"]["u3"], X[shapes[big][1]][:M], "fused", configs[0], u, sms)
                tot += sp_bench(fn, tune_iters, 3, flush)
            tm[u] = tot
        unpack = min(tm, key=tm.get)
        PROV["unpack_probe_ms"] = {str(k): v for k, v in tm.items()}
    elif "unpack" in cfg:
        unpack = int(cfg["unpack"])
    PROV["unpack_mode"] = unpack
    log(f"speed: backend={backend} unpack={unpack} (0=gather,1=reshape)")

    def rec(row):
        row.setdefault("backend", backend)
        append_jsonl("results.jsonl", row)

    methods = _sp_methods()
    max_err = {}
    layer_parts = {}            # (M, method) -> list of (fn, ms, bytes, launches)
    chosen = {}
    t_tune = 0.0
    for M in Ms:
        for name in modules:
            N, K = shapes[name]
            x = X[K][:M]
            d = mods[name]
            # fp16 cuBLAS baseline
            W = d["W"]
            f16 = (lambda W=W, x=x: F.linear(x, W))
            ms = sp_bench(f16, iters, warmup, flush)
            byt = N * K * 2
            rec({"bench": "linear", "module": name, "shape": [N, K], "M": M, "method": "fp16", "ms": ms,
                 "bytes": byt, "gbps": byt / ms / 1e6, "launches": 1, "backend": "torch"})
            layer_parts.setdefault((M, "fp16"), []).append((f16, ms, byt, 1))
            for meth, ver, mode in methods:
                P = d["P"][ver]
                ref = d["ref"][ver][:M]
                be = backend
                fn = info = None
                if be == "triton":
                    t1 = time.time()
                    best = None
                    cands = configs if tune else configs[:1]
                    seen = set()
                    for kc in cands:
                        kc = (kc[0], min(kc[1], P["g"]))
                        if kc in seen:
                            continue
                        seen.add(kc)
                        try:
                            f, inf = sp_runner(P, x, mode, kc, unpack, sms, split_k=cfg.get("split_k"))
                            f()
                            t = sp_bench(f, tune_iters, 2, flush) if len(cands) > 1 else 0.0
                        except Exception as e:
                            log(f"speed: config {kc} failed for {name}/{meth}/M={M}: {repr(e)[:300]}")
                            continue
                        if best is None or t < best[0]:
                            best = (t, f, inf)
                    t_tune += time.time() - t1
                    if best is None:
                        log(f"speed: every Triton config failed for {name}/{meth}/M={M} -> torch fallback")
                        be = "torch"
                    else:
                        fn, info = best[1], best[2]
                if be == "torch":
                    fn, info = sp_runner(P, x, mode, backend="torch")
                # correctness BEFORE timing (second call: also checks the split-K workspace re-zeroing)
                fn()
                err = sp_relerr(fn(), ref, P, info["out_order"])
                max_err[meth] = max(max_err.get(meth, 0.0), err)
                if not err <= tol:
                    PROV["max_rel_err"] = max_err
                    raise RuntimeError(f"speed: {name} {meth} M={M} rel err {err:.3g} > {tol} ({info})")
                chosen[f"{name}|{meth}|{M}"] = info["config"]
                ms = sp_bench(fn, iters, warmup, flush)
                byt = P["bytes"]
                extra = (N * 4 if P["perm"] is not None and info["out_order"] == "orig" else 0)
                row = {"bench": "linear", "module": name, "shape": [N, K], "M": M, "method": meth, "ms": ms,
                       "bytes": byt, "gbps": byt / ms / 1e6, "launches": info["launches"], "backend": be,
                       "bpw": P["bpw"], "rows_234": [P["n2"], P["n3"], P["n4"]], "out_order": info["out_order"],
                       "bytes_total": byt + extra + M * K * 2 + M * N * 2, "rel_err": err, "config": info["config"]}
                rec(row)
                layer_parts.setdefault((M, meth), []).append((fn, ms, byt, info["launches"]))
            log(f"speed: M={M} {name} done")
        # ---- whole decoder layer (7 linears)
        for (MM, meth), parts in layer_parts.items():
            if MM != M or len(parts) != len(modules):
                continue
            fns = [p[0] for p in parts]
            ms_sum = sum(p[1] for p in parts)
            byt = sum(p[2] for p in parts)
            nl = None if any(p[3] is None for p in parts) else sum(p[3] for p in parts)

            def layer(fns=fns):
                for f in fns:
                    f()
            ms_wall = sp_wall(layer, max(3, iters // 4))
            ms_graph = None
            if cuda:
                try:
                    ms_graph = sp_bench(sp_graph(fns), iters, warmup, flush)
                except Exception as e:
                    log(f"speed: graph capture failed for {meth} M={M}: {repr(e)[:300]}")
            ms = ms_graph if ms_graph is not None else ms_sum
            rec({"bench": "layer", "module": "layer", "shape": [list(shapes[m]) for m in modules], "M": M,
                 "method": meth, "ms": ms, "ms_graph": ms_graph, "ms_sum_linear": ms_sum, "ms_eager_wall": ms_wall,
                 "bytes": byt, "gbps": byt / ms / 1e6, "launches": nl,
                 "backend": "torch" if meth == "fp16" else backend})
            layer_parts[(MM, meth)] = {"ms": ms, "ms_graph": ms_graph, "ms_sum": ms_sum, "ms_eager_wall": ms_wall}
        log(f"speed: M={M} layer timings done")
    PROV["max_rel_err"] = max_err
    PROV["tune_seconds"] = t_tune
    PROV["configs_chosen"] = chosen

    # ---- absolute sanity: copy bandwidth and fp16 GEMV bandwidth vs device peak
    san = {"bench": "sanity", "gpu": gpu, "peak_gbps_spec": peak, "backend": "torch"}
    if cuda:
        n = 256 << 20
        a = torch.empty(n // 2, dtype=torch.float16, device=dev)
        b = torch.empty_like(a)
        cm = sp_bench(lambda: b.copy_(a), max(10, iters // 4), 5, None)
        san["copy_gbps"] = 2 * n / cm / 1e6
        del a, b
    gemv = {}
    if 1 in Ms:
        for r in (json.loads(l) for l in open(os.path.join(OUT, "results.jsonl"))):
            if r.get("bench") == "linear" and r["M"] == 1 and r["method"] == "fp16":
                gemv[r["module"]] = r["gbps"]
    san["fp16_gemv_gbps"] = gemv
    if gemv and peak:
        san["fp16_gemv_frac_of_peak"] = {k: v / peak for k, v in gemv.items()}
    rec(san)
    PROV["sanity"] = san

    # ---- summary
    summ = {"gpu": gpu, "backend": backend, "unpack_mode": unpack, "per_M": {}}
    for M in Ms:
        lay = {meth: v["ms"] for (MM, meth), v in layer_parts.items() if MM == M and isinstance(v, dict)}
        e = {"layer_ms": lay}
        rat = {}
        for meth in lay:
            if meth.startswith("tier_w3g128") and "uniform_w3g128" in lay:
                rat[meth + "/uniform_w3g128"] = lay[meth] / lay["uniform_w3g128"]
            if meth.startswith("tier_w2g64") and "uniform_w2g64" in lay:
                rat[meth + "/uniform_w2g64"] = lay[meth] / lay["uniform_w2g64"]
            if meth != "fp16" and "fp16" in lay:
                rat["fp16/" + meth] = lay["fp16"] / lay[meth]
        e["ratios"] = rat
        summ["per_M"][str(M)] = e
        log(f"speed summary M={M}: " + ", ".join(f"{k}={v:.4f}ms" for k, v in lay.items()))
        log(f"speed ratios M={M}: " + ", ".join(f"{k}={v:.3f}" for k, v in rat.items()))
    summ["max_rel_err"] = max_err
    summ["seconds"] = time.time() - t_start
    dump_json("summary.json", summ)
    finish({"job": "speed", "speed_seconds": time.time() - t_start})
    return summ
