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
#
# V14 (PLAN_V14 WP1; section at the end of this file): kernel v2 `tier_dispatch` (qgemm_tier), block table,
# tile_align (offline, Lagrangian) + proxy-cost report, and the one-session bench `bench_v14`
# (standalone: `python speed.py bench_v14 --out DIR`; as a job: job_speed_v14(cfg)).

try:            # inlined after qlab.py (or exec'd into its namespace by the tests): use its globals
    PROV
except NameError:   # standalone (python speed.py ...): minimal stand-ins for the qlab.py helpers used here
    import math, time, json, os, sys
    import numpy as np
    import torch
    import torch.nn.functional as F
    T0 = time.time()
    OUT = os.environ.get("QLAB_OUT", os.getcwd())
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    PROV = {}

    def log(*a):
        msg = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "run.log"), "a") as fh:
            fh.write(msg + "\n")

    def dump_json(name, obj):
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, name), "w") as fh:
            json.dump(obj, fh, indent=1, default=str)

    def append_jsonl(name, obj):
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, name), "a") as fh:
            fh.write(json.dumps(obj, default=str) + "\n")

    def finish(extra=None):
        PROV["wall_seconds"] = time.time() - T0
        if extra:
            PROV.update(extra)
        dump_json("provenance.json", PROV)
        log("DONE")

SP_SHAPES ={"q": (4096, 4096), "k": (1024, 4096), "v": (1024, 4096), "o": (4096, 4096),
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

    ck = {}

    def fn():
        for grid, args, kw in launches:
            k = qg[grid](*args, **kw)
            if not ck:      # first call: keep the compiled kernel (register / spill diagnostics)
                ck["k"] = k
        if atomic:
            wc[cgrid](ws, y, M * N, BLOCK=1024)
        if out is not None:
            out.index_copy_(1, perm_l, y)
            return out
        return y
    info = {"launches": len(launches) + int(atomic) + int(out is not None), "out_order": out_order,
            "backend": "triton", "config": {"BN": BN, "BK": BK, "BM": BM, "split": [p[3] for p in plan],
                                            "warps": nw, "unpack": unpack}, "_ck": ck}
    return fn, info


def _sp_kstats(info):
    """{'regs', 'spills'} of the runner's compiled Triton kernel (after its first call), {} if unavailable."""
    k = (info.get("_ck") or {}).get("k")
    out = {}
    for a, b in (("n_regs", "regs"), ("n_spills", "spills")):
        v = getattr(k, a, None)
        if isinstance(v, int):
            out[b] = v
    return out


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


# ==============================================================================================================
# V14 — kernel v2 `tier_dispatch` (PLAN_V14 WP1)
# ==============================================================================================================
# Storage: the rows sorted by bit width ([2 | 3 | 4], perm[j] = original row of sorted row j) are kept as <= 3
# UNIFORM sub-matrices, each in exactly the uniform kernel's plane format (A [K/16, ld], B or C, ZA, ZB or ZC,
# S [G, ld]) with its own base pointer and leading dimension ld_b = n_b rounded up to 16 (Triton specialises ints
# divisible by 16 -> the same 128-bit vector loads as the uniform kernel; the <= 15 padding columns per tier are
# zeros, never stored, and are not counted in the byte ledger).
# Block table (offline, per BLOCK_N): one int32 row per program, [bits, local tile index, n_rows, global row start];
# tier b's tiles start at its own column 0, so every tile is uniform in bits; vs the global tiling only the tiles
# that straddle the 2 tier boundaries are split (<= 2 extra programs, <= 3 partial tiles per matrix).
# Kernel qgemm_tier: ONE launch (+ the split-K cast kernel, exactly as uniform); each program loads its table row and
# takes a runtime scalar branch into the 2-, 3- or 4-bit body; the body (_tier_acc) is the uniform qgemm loop
# (same _plane/_zero unpack, same fp32-FMA GEMV for M == 1 and tl.dot for M > 1, same split-K atomics). Epilogue
# scatters y[:, perm[j]] (original row order: nothing has to be folded into the consumer). Same autotune space
# (BLOCK_N x BLOCK_K configs) and the same split-K heuristic as the uniform kernel.
SP_KERNEL_SRC_V14 = r'''


@triton.jit
def _plane_v2(P, ld, col, cmask, t, NB: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
              UNPACK: tl.constexpr):
    # UNPACK 0/1: exactly the V13 _plane. UNPACK 2: as 1, except that the 1-bit plane (32 codes/word) is expanded
    # through the 2-bit plane's [BK/16, 16, BN] layout (each word read twice from L1, its 16-bit half selected), so
    # the 3-bit body does not need a second reshape layout (register pressure; DRAM traffic unchanged).
    if UNPACK == 2:
        if NB == 1:
            WR: tl.constexpr = BLOCK_K // 16
            r = t * WR + tl.arange(0, WR)
            w0 = tl.load(P + (r // 2)[:, None] * ld + col[None, :], mask=cmask[None, :], other=0)
            w0 = w0 >> ((r % 2) * 16)[:, None]
            w = tl.reshape(tl.broadcast_to(w0[:, None, :], (WR, 16, BLOCK_N)), (BLOCK_K, BLOCK_N))
            sh = tl.arange(0, BLOCK_K) % 16
            return (w >> sh[:, None]) & 1
        else:
            return _plane(P, ld, col, cmask, t, NB, BLOCK_K, BLOCK_N, 1)
    else:
        return _plane(P, ld, col, cmask, t, NB, BLOCK_K, BLOCK_N, UNPACK)


@triton.jit
def _tier_acc(acc, X, A, P2, ZA, ZP2, S, ld, col, lmask, stride_xm, pid_m, offs_m, mmask, t0, t1,
              G: tl.constexpr, EXTRA: tl.constexpr, USE_DOT: tl.constexpr, BLOCK_K: tl.constexpr,
              BLOCK_N: tl.constexpr, UNPACK: tl.constexpr):
    # == the uniform qgemm loop on one sub-matrix. EXTRA: 0 -> 2-bit, 1 -> 3-bit (B plane), 2 -> 4-bit (C plane)
    # UNPACK 3 = split loop: w - z = (a - z) + 4 p is linear in the planes, so the 3/4-bit body runs the 2-bit loop
    # (low plane a, full zero) and then a second loop over the high plane p alone. Each loop holds one
    # [BLOCK_K, BLOCK_N] code tensor -> the kernel's register count (max over its bodies) stays at the 2-bit
    # body's level instead of being set by the rare 3/4-bit tiles. DRAM traffic unchanged (each plane read once;
    # x and the scales are re-read from L1/L2).
    if UNPACK == 3:
        acc = _tier_loop_lo(acc, X, A, ZA, ZP2, S, ld, col, lmask, stride_xm, pid_m, offs_m, mmask, t0, t1,
                            G, EXTRA, USE_DOT, BLOCK_K, BLOCK_N)
        if EXTRA > 0:
            acc = _tier_loop_hi(acc, X, P2, S, ld, col, lmask, stride_xm, pid_m, offs_m, mmask, t0, t1,
                                G, EXTRA, USE_DOT, BLOCK_K, BLOCK_N)
        return acc
    for t in range(t0, t1):
        gi = (t * BLOCK_K) // G
        q = _plane_v2(A, ld, col, lmask, t, 2, BLOCK_K, BLOCK_N, UNPACK)
        z = _zero(ZA, ld, col, lmask, gi, 2)
        if EXTRA == 1:
            q = q | (_plane_v2(P2, ld, col, lmask, t, 1, BLOCK_K, BLOCK_N, UNPACK) << 2)
            z = z | (_zero(ZP2, ld, col, lmask, gi, 1) << 2)
        if EXTRA == 2:
            q = q | (_plane_v2(P2, ld, col, lmask, t, 2, BLOCK_K, BLOCK_N, UNPACK) << 2)
            z = z | (_zero(ZP2, ld, col, lmask, gi, 2) << 2)
        s = tl.load(S + gi * ld + col, mask=lmask, other=0.0).to(tl.float32)
        wd = q - z[None, :]
        offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        if USE_DOT:
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mmask[:, None], other=0.0)
            acc += tl.dot(x, wd.to(tl.float16)) * s[None, :]
        else:
            x = tl.load(X + pid_m * stride_xm + offs_k).to(tl.float32)
            acc += tl.sum(x[:, None] * wd.to(tl.float32), axis=0) * s
    return acc


@triton.jit
def _tier_loop_lo(acc, X, A, ZA, ZP2, S, ld, col, lmask, stride_xm, pid_m, offs_m, mmask, t0, t1,
                  G: tl.constexpr, EXTRA: tl.constexpr, USE_DOT: tl.constexpr, BLOCK_K: tl.constexpr,
                  BLOCK_N: tl.constexpr):
    # split loop, pass 1: low 2-bit plane minus the FULL zero point (zero high bits from ZP2 when EXTRA > 0)
    for t in range(t0, t1):
        gi = (t * BLOCK_K) // G
        q = _plane(A, ld, col, lmask, t, 2, BLOCK_K, BLOCK_N, 1)
        z = _zero(ZA, ld, col, lmask, gi, 2)
        if EXTRA == 1:
            z = z | (_zero(ZP2, ld, col, lmask, gi, 1) << 2)
        if EXTRA == 2:
            z = z | (_zero(ZP2, ld, col, lmask, gi, 2) << 2)
        s = tl.load(S + gi * ld + col, mask=lmask, other=0.0).to(tl.float32)
        wd = q - z[None, :]
        offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        if USE_DOT:
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mmask[:, None], other=0.0)
            acc += tl.dot(x, wd.to(tl.float16)) * s[None, :]
        else:
            x = tl.load(X + pid_m * stride_xm + offs_k).to(tl.float32)
            acc += tl.sum(x[:, None] * wd.to(tl.float32), axis=0) * s
    return acc


@triton.jit
def _tier_loop_hi(acc, X, P2, S, ld, col, lmask, stride_xm, pid_m, offs_m, mmask, t0, t1,
                  G: tl.constexpr, NB: tl.constexpr, USE_DOT: tl.constexpr, BLOCK_K: tl.constexpr,
                  BLOCK_N: tl.constexpr):
    # split loop, pass 2: the high plane (NB = 1: 3-bit B plane, NB = 2: 4-bit C plane), weight 4
    for t in range(t0, t1):
        gi = (t * BLOCK_K) // G
        p = _plane_v2(P2, ld, col, lmask, t, NB, BLOCK_K, BLOCK_N, 2) << 2
        s = tl.load(S + gi * ld + col, mask=lmask, other=0.0).to(tl.float32)
        offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        if USE_DOT:
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mmask[:, None], other=0.0)
            acc += tl.dot(x, p.to(tl.float16)) * s[None, :]
        else:
            x = tl.load(X + pid_m * stride_xm + offs_k).to(tl.float32)
            acc += tl.sum(x[:, None] * p.to(tl.float32), axis=0) * s
    return acc


@triton.jit(do_not_specialize=["M", "TPS", "n2", "n3", "n4", "ch2", "ch3", "ch4"])
def qgemm_tier(X, Y, WS, PERM,
               A2, ZA2, S2, A3, B3, ZA3, ZB3, S3, A4, C4, ZA4, ZC4, S4,
               M, K, stride_xm, stride_ym, ld2, ld3, ld4, TPS, n2, n3, n4, ch2, ch3, ch4,
               G: tl.constexpr, PERM_STORE: tl.constexpr, ATOMIC: tl.constexpr, USE_DOT: tl.constexpr,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, UNPACK: tl.constexpr,
               PERM_ATOMIC: tl.constexpr):
    # Work item pid -> (bits, tile, K-chunk) by scalar arithmetic (no table load on the critical path, A44): items are
    # the 4-bit tiles, then the 3-bit, then the 2-bit ones (heavy first); a b-bit tile is cut into K-chunks of ch_b
    # K-tiles (ch_b = the split-K chunk, smaller for the heavier tiers when balanced). == sp_work_table order.
    pid = tl.program_id(0)
    pid_m = tl.program_id(2)
    KT = K // BLOCK_K
    kc4 = (KT + ch4 - 1) // ch4
    kc3 = (KT + ch3 - 1) // ch3
    kc2 = (KT + ch2 - 1) // ch2
    i4 = ((n4 + BLOCK_N - 1) // BLOCK_N) * kc4
    i3 = ((n3 + BLOCK_N - 1) // BLOCK_N) * kc3
    is4 = pid < i4
    is3 = (pid >= i4) & (pid < i4 + i3)
    bits = tl.where(is4, 4, tl.where(is3, 3, 2))
    q = tl.where(is4, pid, tl.where(is3, pid - i4, pid - i4 - i3))
    kc = tl.where(is4, kc4, tl.where(is3, kc3, kc2))
    ch = tl.where(is4, ch4, tl.where(is3, ch3, ch2))
    nb = tl.where(is4, n4, tl.where(is3, n3, n2))
    rs = tl.where(is4, n2 + n3, tl.where(is3, n2, 0))
    ti = q // kc
    t0 = (q - ti * kc) * ch
    t1 = tl.minimum(t0 + ch, KT)
    nr = tl.minimum(nb - ti * BLOCK_N, BLOCK_N)
    r0 = rs + ti * BLOCK_N
    loc = tl.arange(0, BLOCK_N)
    col = ti * BLOCK_N + loc                    # column inside the tier's sub-matrix (multiple of BLOCK_N + arange)
    smask = loc < nr                            # exact rows of this tile (store)
    grow = r0 + loc                             # global sorted row
    # split-K partials go to the fp32 workspace in SORTED row order (contiguous, coalesced atomics); the permutation
    # is applied by ws_cast_perm. Without split-K the fp16 result is scattered to perm[row] directly (perm loaded
    # before the K loop so that its latency is hidden).
    # PERM_ATOMIC: split-K partials are atomically added at the permuted position instead (perm also loaded here,
    # before the K loop), and the plain ws_cast finishes.
    if PERM_STORE and (PERM_ATOMIC or not ATOMIC):
        oc = tl.load(PERM + grow, mask=smask, other=0)
    else:
        oc = grow
    if USE_DOT:
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mmask = offs_m < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    else:
        offs_m = pid_m
        mmask = pid_m < M
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    # load masks use the padded leading dimension (an int arg divisible by 16 -> vectorisable, like `offs_n < N`)
    if bits == 2:
        acc = _tier_acc(acc, X, A2, A2, ZA2, ZA2, S2, ld2, col, col < ld2, stride_xm, pid_m, offs_m, mmask,
                        t0, t1, G, 0, USE_DOT, BLOCK_K, BLOCK_N, UNPACK)
    elif bits == 3:
        acc = _tier_acc(acc, X, A3, B3, ZA3, ZB3, S3, ld3, col, col < ld3, stride_xm, pid_m, offs_m, mmask,
                        t0, t1, G, 1, USE_DOT, BLOCK_K, BLOCK_N, UNPACK)
    else:
        acc = _tier_acc(acc, X, A4, C4, ZA4, ZC4, S4, ld4, col, col < ld4, stride_xm, pid_m, offs_m, mmask,
                        t0, t1, G, 2, USE_DOT, BLOCK_K, BLOCK_N, UNPACK)
    if USE_DOT:
        po = offs_m[:, None] * stride_ym + oc[None, :]
        msk = mmask[:, None] & smask[None, :]
        if ATOMIC:
            tl.atomic_add(WS + po, acc, mask=msk)
        else:
            tl.store(Y + po, acc.to(tl.float16), mask=msk)
    else:
        po = pid_m * stride_ym + oc
        if ATOMIC:
            tl.atomic_add(WS + po, acc, mask=smask)
        else:
            tl.store(Y + po, acc.to(tl.float16), mask=smask)


@triton.jit
def ws_cast_perm(WS, Y, PERM, numel, N, BLOCK: tl.constexpr):
    # WS [M, N] fp32 in sorted row order -> Y[m, PERM[j]] = fp16(WS[m, j]); WS re-zeroed (coalesced read + zero)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = offs < numel
    v = tl.load(WS + offs, mask=msk, other=0.0)
    j = offs % N
    oc = tl.load(PERM + j, mask=msk, other=0)
    tl.store(Y + (offs - j) + oc, v.to(tl.float16), mask=msk)
    tl.store(WS + offs, tl.zeros((BLOCK,), dtype=tl.float32), mask=msk)
'''
# unpack = 4 -> qgemm_tier_lohi (V14 kernel v3, "low plane in original order"). Since w - z = (a - z_lo) + 4 (p - z_hi),
# the low 2-bit plane of EVERY row (A, ZA, S) is stored in the ORIGINAL row order and handled by "lo" work items
# that are exactly the uniform 2-bit kernel (global tiles, coalesced, no permutation); the 3- and 4-bit rows add
# 4 (p - z_hi) from their compacted high planes (B/ZB or C/ZC, tier order) in light "hi" work items that scatter
# into those rows (index lists I3/I4 = perm of the tier rows, loaded before the K loop). One launch; all items
# atomically add into the fp32 workspace in original order, then the plain ws_cast (as uniform split-K).
# Same bytes as the tier storage (I3/I4 replace perm). Items: lo tiles x K-chunks, then 3-bit, then 4-bit tiles.
SP_KERNEL_SRC_V14_SPLIT = r'''


@triton.jit
def _lohi_hi(acc, X, P, ZP, S, ldP, ldS, cp, pmask, oc, stride_xm, pid_m, offs_m, mmask, t0, t1,
             G: tl.constexpr, NB: tl.constexpr, USE_DOT: tl.constexpr, BLOCK_K: tl.constexpr,
             BLOCK_N: tl.constexpr):
    for t in range(t0, t1):
        gi = (t * BLOCK_K) // G
        p = _plane_v2(P, ldP, cp, pmask, t, NB, BLOCK_K, BLOCK_N, 2)
        z = _zero(ZP, ldP, cp, pmask, gi, NB)
        s = tl.load(S + gi * ldS + oc, mask=pmask, other=0.0).to(tl.float32)
        wd = (p - z[None, :]) * 4
        offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        if USE_DOT:
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mmask[:, None], other=0.0)
            acc += tl.dot(x, wd.to(tl.float16)) * s[None, :]
        else:
            x = tl.load(X + pid_m * stride_xm + offs_k).to(tl.float32)
            acc += tl.sum(x[:, None] * wd.to(tl.float32), axis=0) * s
    return acc


@triton.jit(do_not_specialize=["M", "TPS", "n3", "n4", "KC", "NT", "NT3", "TPSH"])
def qgemm_tier_lohi(X, WS, A, ZA, S, B, ZB, I3, C, ZC, I4,
                    M, N, K, stride_xm, ldA, ld3, ld4, n3, n4, TPS, KC, NT, NT3, TPSH,
                    G: tl.constexpr, USE_DOT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    pid_m = tl.program_id(2)
    KT = K // BLOCK_K
    KCH = (KT + TPSH - 1) // TPSH               # K-chunks of a hi tile (TPSH K-tiles each)
    i_lo = NT * KC
    i_3 = i_lo + NT3 * KCH
    loc = tl.arange(0, BLOCK_N)
    if USE_DOT:
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mmask = offs_m < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    else:
        offs_m = pid_m
        mmask = pid_m < M
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if pid < i_lo:                              # lo item: the uniform 2-bit body on original rows
        ti = pid // KC
        t0 = (pid - ti * KC) * TPS
        t1 = tl.minimum(t0 + TPS, KT)
        oc = ti * BLOCK_N + loc
        om = oc < N
        acc = _tier_loop_lo(acc, X, A, ZA, ZA, S, ldA, oc, om, stride_xm, pid_m, offs_m, mmask, t0, t1,
                            G, 0, USE_DOT, BLOCK_K, BLOCK_N)
    elif pid < i_3:                             # 3-bit hi item: + 4 (b - zb) over the 1-bit plane
        q = pid - i_lo
        ti = q // KCH
        t0 = (q - ti * KCH) * TPSH
        t1 = tl.minimum(t0 + TPSH, KT)
        c = ti * BLOCK_N + loc
        om = c < n3
        oc = tl.load(I3 + c, mask=om, other=0)
        acc = _lohi_hi(acc, X, B, ZB, S, ld3, ldA, c, om, oc, stride_xm, pid_m, offs_m, mmask, t0, t1,
                       G, 1, USE_DOT, BLOCK_K, BLOCK_N)
    else:                                       # 4-bit hi item: + 4 (c - zc) over the high 2-bit plane
        q = pid - i_3
        ti = q // KCH
        t0 = (q - ti * KCH) * TPSH
        t1 = tl.minimum(t0 + TPSH, KT)
        c = ti * BLOCK_N + loc
        om = c < n4
        oc = tl.load(I4 + c, mask=om, other=0)
        acc = _lohi_hi(acc, X, C, ZC, S, ld4, ldA, c, om, oc, stride_xm, pid_m, offs_m, mmask, t0, t1,
                       G, 2, USE_DOT, BLOCK_K, BLOCK_N)
    if USE_DOT:
        tl.atomic_add(WS + offs_m[:, None] * N + oc[None, :], acc, mask=mmask[:, None] & om[None, :])
    else:
        tl.atomic_add(WS + pid_m * N + oc, acc, mask=om)
'''
SP_KERNEL_SRC = SP_KERNEL_SRC + SP_KERNEL_SRC_V14 + SP_KERNEL_SRC_V14_SPLIT   # one module: V13 kernels + V14

SP_TIERS = (2, 3, 4)
SP_LD_ALIGN = 16


def sp_block_table(counts, BN):
    """Per-program block table for tier sizes counts = (n2, n3, n4) (rows sorted by bits) and tile width BN, 4-bit
    tiles first, then 3-bit, then 2-bit.
    Row = [bits, local tile index (tile covers sub-matrix columns ti*BN ..), n_rows (<= BN), global sorted row start].
    Every tile is uniform in bits; programs = sum_b ceil(n_b / BN) <= ceil(N / BN) + 2."""
    rows, g0 = [], 0
    for b, n in zip(SP_TIERS, counts):
        n = int(n)
        for ti in range(_sp_cdiv(n, BN)):
            rows.append((b, ti, min(BN, n - ti * BN), g0 + ti * BN))
        g0 += n
    # heavy tiles first (4-bit, then 3-bit, then 2-bit): programs start roughly in pid order, so the 1.5-2x longer
    # 3/4-bit programs overlap the 2-bit ones instead of forming the tail of the last wave (A44)
    rows.sort(key=lambda r: -r[0])
    return torch.tensor(rows, dtype=torch.int32).view(-1, 4)


def sp_build_tiers(P, ld_align=SP_LD_ALIGN):
    """V13 packed matrix P (rows sorted by bits) -> tier_dispatch storage: <= 3 uniform sub-matrices with padded
    leading dimension. Same codes, zeros, scales and perm; 'bytes' = the ledger/traffic bytes of P (padding excluded)."""
    N, K, g, G = P["N"], P["K"], P["g"], P["G"]
    n2, n3, n4 = P["n2"], P["n3"], P["n4"]
    T = {"N": N, "K": K, "g": g, "G": G, "counts": (n2, n3, n4), "n2": n2, "n3": n3, "n4": n4, "perm": P["perm"],
         "bytes": P["bytes"], "bpw": P["bpw"], "tier": {}, "tabs": {}}
    alloc = 0
    for b, s, e in ((2, 0, n2), (3, n2, n2 + n3), (4, n2 + n3, N)):
        n = e - s
        if n == 0:
            continue
        ld = _sp_cdiv(n, ld_align) * ld_align

        def pad(t, n=n, ld=ld):
            out = torch.zeros(t.shape[0], ld, dtype=t.dtype, device=t.device)
            out[:, :n] = t
            return out
        d = {"n": n, "ld": ld, "A": pad(P["A"][:, s:e]), "ZA": pad(P["ZA"][:, s:e]), "S": pad(P["S"][:, s:e])}
        if b == 3:
            d["P2"], d["Z2"] = pad(P["B"]), pad(P["ZB"])
        elif b == 4:
            d["P2"], d["Z2"] = pad(P["C"]), pad(P["ZC"])
        T["tier"][b] = d
        alloc += sum(d[k].numel() * d[k].element_size() for k in ("A", "ZA", "S", "P2", "Z2") if k in d)
    T["bytes_alloc"] = alloc
    # unpack 4 (qgemm_tier_lohi): low plane / low zero / scales in ORIGINAL row order + compacted padded high planes
    # (the tier storage's P2/Z2) + their original-row index lists (padded with zeros, masked)
    pm = P["perm"]
    if pm is None:
        Ao, ZAo, So = P["A"], P["ZA"], P["S"]
    else:
        pl = pm.long()
        Ao, ZAo, So = (torch.empty_like(P[k]).index_copy_(1, pl, P[k]) for k in ("A", "ZA", "S"))
    lh = {"A": Ao, "ZA": ZAo, "S": So}
    for b, st, n in ((3, n2, n3), (4, n2 + n3, n4)):
        d = T["tier"].get(b)
        if d is None:
            lh[b] = None
            continue
        idx = torch.zeros(d["ld"], dtype=torch.int32, device=P["A"].device)
        idx[:n] = pm[st:st + n] if pm is not None else torch.arange(st, st + n, dtype=torch.int32, device=idx.device)
        lh[b] = (d["P2"], d["Z2"], idx, d["ld"])
    T["lohi"] = lh
    return T


# relative cost of one K tile per bit width, per balance level (1 = plane bytes; 2, 3 = also the heavier unpack ALU)
SP_TIER_WEIGHTS = {1: {2: 1.0, 3: 1.5, 4: 2.0}, 2: {2: 1.0, 3: 2.0, 4: 2.5}, 3: {2: 1.0, 3: 3.0, 4: 3.0}}


def sp_tier_chunk(tps, bits, balance):
    return max(1, int(round(tps / SP_TIER_WEIGHTS[int(balance)][bits]))) if balance else tps


def sp_work_table(tab, KT, tps, balance=0):
    """Block table [bits, ti, nr, r0] -> work items [bits, ti, nr, r0, t0, t1] in table order (heavy first). Each tile
    is cut into K-chunks of tps K-tiles (= the uniform split-K); balance = level > 0 gives b-bit tiles chunks of
    round(tps / w[b]) K-tiles, w = SP_TIER_WEIGHTS[balance], so every work item costs about the same (A44)."""
    rows = []
    for bits, ti, nr, r0 in tab.tolist():
        c = sp_tier_chunk(tps, bits, balance)
        for t0 in range(0, KT, c):
            rows.append((bits, ti, nr, r0, t0, min(KT, t0 + c)))
    return torch.tensor(rows, dtype=torch.int32).view(-1, 6)


def sp_tier_table(T, BN, dev):
    if BN not in T["tabs"]:
        T["tabs"][BN] = sp_block_table(T["counts"], BN).to(dev)
    return T["tabs"][BN]


def sp_tier_runner(T, x, kconf=(64, 128), unpack=2, sms=4, waves=2, split_k=None, perm_store=True,
                   perm_mode="atomic"):
    """tier_dispatch runner: one qgemm_tier launch (+ ws_cast iff split-K > 1). Returns (fn, info) like sp_runner.
    perm_store: scatter to the original row order (default); False -> sorted order (diagnostic).
    unpack: 0/1 = the V13 _plane modes; 2 (default) = mode 1 with the 1-bit plane expanded through the 2-bit layout
    (3-bit body ~ as many registers as the 4-bit body instead of 2-3x: see _plane_v2); 3 = split-loop 3/4-bit body;
    4 = qgemm_tier_lohi (low plane in original row order: no output permutation on the 2-bit path). + 10 * level:
    balanced K-chunks (heavier tiers get shorter chunks; for 4: shorter hi chunks).
    perm_mode (qgemm_tier with split-K): "atomic" (default) = perm loaded before the K loop, partials atomically
    added at the permuted row, plain ws_cast; "cast" = sorted workspace + ws_cast_perm."""
    M, K = x.shape
    N, g = T["N"], T["g"]
    assert K == T["K"]
    dev = x.device
    km = sp_kernels()
    BN, BK = kconf
    BK = min(BK, g)
    assert g % BK == 0 and K % BK == 0 and BK % 32 == 0, (g, K, BK)
    use_dot = M > 1
    BM = min(64, max(16, _sp_next_pow2(M))) if use_dot else 1
    nmb = _sp_cdiv(M, BM) if use_dot else M
    KT = K // BK
    balance = unpack // 10              # unpack + 10 * level: K-chunks weighted by bit width (sp_work_table)
    unpack = unpack % 10
    split4 = unpack == 4
    tab = None if split4 else sp_tier_table(T, BN, dev)
    ntile = _sp_cdiv(N, BN) if split4 else tab.shape[0]
    nprog = ntile * nmb
    if split_k is None:
        sk = max(1, min(KT, _sp_cdiv(waves * sms, nprog)))
    else:
        sk = max(1, min(KT, int(split_k)))
    tps = _sp_cdiv(KT, sk)
    sk = _sp_cdiv(KT, tps)
    chs = [sp_tier_chunk(tps, b, balance) for b in SP_TIERS]
    if split4:          # lo items over all rows + hi items over the 3- and 4-bit rows; always atomic
        n2, n3, n4 = (int(c) for c in T["counts"])
        kc, nt3, nt4 = _sp_cdiv(KT, tps), _sp_cdiv(n3, BN), _sp_cdiv(n4, BN)
        tpsh = sp_tier_chunk(tps, 4, balance)     # hi K-chunk (balanced: shorter, more hi items)
        nitems = ntile * kc + (nt3 + nt4) * _sp_cdiv(KT, tpsh)
        perm_store = True
    else:
        nitems = sum(_sp_cdiv(n, BN) * _sp_cdiv(KT, c) for n, c in zip(T["counts"], chs))   # == len(sp_work_table)
    atomic = sk > 1 or nitems > ntile or split4
    perm_store = bool(perm_store) and T["perm"] is not None
    di, df, dh = _sp_dummy(dev, torch.int32), _sp_dummy(dev, torch.float32), _sp_dummy(dev, torch.float16)
    y = torch.empty(M, N, dtype=torch.float16, device=dev)
    ws = torch.zeros(M, N, dtype=torch.float32, device=dev) if atomic else df
    targs, lds = [], []
    for b in ([] if split4 else SP_TIERS):
        d = T["tier"].get(b)
        if d is None:
            ptrs = [di, di, dh] if b == 2 else [di, di, di, di, dh]
            lds.append(SP_LD_ALIGN)
        else:
            ptrs = [d["A"], d["ZA"], d["S"]] if b == 2 else [d["A"], d["P2"], d["ZA"], d["Z2"], d["S"]]
            lds.append(d["ld"])
        targs += ptrs
    nw = 4 if BN * BK <= 8192 else 8
    if split4:
        lh = T["lohi"]
        h3 = lh[3] or (di, di, di, SP_LD_ALIGN)
        h4 = lh[4] or (di, di, di, SP_LD_ALIGN)
        args = (x, ws, lh["A"], lh["ZA"], lh["S"], h3[0], h3[1], h3[2], h4[0], h4[1], h4[2],
                M, N, K, x.stride(0), lh["A"].stride(0), h3[3], h4[3], n3, n4, tps, kc, ntile, nt3, tpsh)
        kw = dict(G=g, USE_DOT=use_dot, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=nw)
        qt = km.qgemm_tier_lohi
    else:
        args = (x, y, ws, T["perm"] if perm_store else di, *targs, M, K, x.stride(0), N, *lds, tps,
                *[int(c) for c in T["counts"]], *chs)
        kw = dict(G=g, PERM_STORE=perm_store, ATOMIC=atomic, USE_DOT=use_dot, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
                  UNPACK=unpack, PERM_ATOMIC=perm_mode == "atomic", num_warps=nw)
        qt = km.qgemm_tier
    grid = (nitems, 1, nmb)
    wc = km.ws_cast
    cgrid = (_sp_cdiv(M * N, 1024),)

    ck = {}

    cperm = atomic and perm_store and not split4 and perm_mode != "atomic"
    wcp, permt = km.ws_cast_perm, T["perm"]

    def fn():
        k = qt[grid](*args, **kw)
        if not ck:          # first call: keep the compiled kernel (register / spill diagnostics)
            ck["k"] = k
        if cperm:
            wcp[cgrid](ws, y, permt, M * N, N, BLOCK=1024)
        elif atomic:
            wc[cgrid](ws, y, M * N, BLOCK=1024)
        return y
    npart = (int(N % BN != 0) if split4 else int((tab[:, 2] < BN).sum())) if ntile else 0
    info = {"launches": 1 + int(atomic), "out_order": "orig" if (perm_store or T["perm"] is None) else "sorted",
            "backend": "triton", "config": {"BN": BN, "BK": BK, "BM": BM, "split": [sk], "warps": nw,
                                            "unpack": unpack, "balance": balance,
                                            "items": nitems,
                                            "tiles": ntile, "partial_tiles": npart,
                                            "uniform_tiles": _sp_cdiv(N, BN)}, "_ck": ck}
    return fn, info


# ---------------------------------------------------------------------------------------------- tier sizes / bytes
def sp_tier_counts(N, fracs):
    """Largest-remainder row counts (n2, n3, n4) for fractions {2: f2, 3: f3, 4: f4} (as sp_tier_bits)."""
    fr = {int(k): float(v) for k, v in fracs.items()}
    tot = sum(fr.values())
    raw = {b: N * fr.get(b, 0.0) / tot for b in SP_TIERS}
    cnt = {b: int(math.floor(raw[b])) for b in raw}
    for b in sorted(raw, key=lambda b: raw[b] - cnt[b], reverse=True)[:N - sum(cnt.values())]:
        cnt[b] += 1
    return [cnt[b] for b in SP_TIERS]


def sp_bits_from_counts(counts, seed):
    """Row bit widths with exactly these counts, randomly placed (fixed seed)."""
    bits = torch.cat([torch.full((int(n),), b, dtype=torch.int64) for b, n in zip(SP_TIERS, counts)])
    gen = torch.Generator().manual_seed(seed)
    return bits[torch.randperm(len(bits), generator=gen)]


def sp_row_bytes(b, K, g):
    """Packed bytes of one row at b bits (codes + zero planes padded to whole words + fp16 scales)."""
    G = K // g
    w16, w32 = _sp_cdiv(G, 16), _sp_cdiv(G, 32)
    return {2: K // 4 + 4 * w16 + 2 * G, 3: K // 4 + K // 8 + 4 * (w16 + w32) + 2 * G,
            4: K // 2 + 8 * w16 + 2 * G}[int(b)]


def sp_matrix_bytes(counts, K, g):
    return sum(int(n) * sp_row_bytes(b, K, g) for b, n in zip(SP_TIERS, counts))


def sp_align_counts(counts, align):
    """Round the two tier boundaries (n2, n2+n3) to the nearest multiple of `align` (tile_align without D-R data)."""
    N = int(sum(counts))
    c1, c2 = counts[0], counts[0] + counts[1]
    r = lambda c: min(N, int(round(c / align)) * align)
    c1, c2 = r(c1), r(c2)
    c2 = max(c1, c2)
    return [c1, c2 - c1, N - c2]


def sp_equal_bytes_counts(shapes, fracs, ub, ug, tg=128, quantum=1, align=None):
    """Tier row counts per matrix for a layer at EQUAL BYTES with uniform W{ub}g{ug}: start from the per-module tier
    fractions (optionally boundary-aligned to `align`), then move rows (in steps of `quantum` rows, largest matrices
    first) until the layer's tier bytes are the smallest value >= the uniform bytes (never favours tier).
    Returns ({module: [n2, n3, n4]}, tier_bytes, uniform_bytes)."""
    cnt = {m: sp_tier_counts(N, fracs[m]) for m, (N, K) in shapes.items()}
    if align:
        cnt = {m: sp_align_counts(c, align) for m, c in cnt.items()}
    U = sum(N * sp_row_bytes(ub, K, ug) for m, (N, K) in shapes.items())
    Tb = lambda: sum(sp_matrix_bytes(cnt[m], K, tg) for m, (N, K) in shapes.items())
    order = sorted(shapes, key=lambda m: -shapes[m][0] * shapes[m][1])
    rb = lambda i, K: sp_row_bytes(SP_TIERS[i], K, tg)
    for _ in range(1000):
        T = Tb()
        moved = False
        if T < U:       # promote (2->3, else 3->4) in the largest matrix that can, just enough to reach >= U
            for m in order:
                K = shapes[m][1]
                pair = next(((a, a + 1) for a in (0, 1) if cnt[m][a] >= quantum), None)
                if pair is None:
                    continue
                a, b = pair
                d = quantum * (rb(b, K) - rb(a, K))
                k = min(_sp_cdiv(U - T, d), cnt[m][a] // quantum)
                cnt[m][a] -= k * quantum
                cnt[m][b] += k * quantum
                moved = True
                break
        else:           # demote (3->2, else 4->3) wherever possible while staying >= U
            for m in order:
                K = shapes[m][1]
                pair = next(((a, a - 1) for a in (1, 2) if cnt[m][a] >= quantum), None)
                if pair is None:
                    continue
                a, b = pair
                d = quantum * (rb(a, K) - rb(b, K))
                k = min((T - U) // d, cnt[m][a] // quantum)
                if k > 0:
                    cnt[m][a] -= k * quantum
                    cnt[m][b] += k * quantum
                    T -= k * d
                    moved = True
        if not moved:
            break
    return cnt, Tb(), U


# ---------------------------------------------------------------------------------------------- tile_align (offline)
SP_TIERS_FULL = [0, 2, 3, 4, 8, 16]


def sp_row_bits_cost(b, cols, group):
    """== qlab.row_bits_cost for b in {2,3,4}."""
    return b * cols + math.ceil(cols / group) * (16 + b)


def sp_lagrange_lambda(D, C, B):
    """Smallest lam >= 0 with sum_i C[i, argmin_k(D + lam C)] <= B (bisection; D, C [n, k] float64)."""
    def used(lam):
        k = (D + lam * C).argmin(1)
        return C[np.arange(len(k)), k].sum()
    if used(0.0) <= B:
        return 0.0
    lo, hi = 0.0, 1.0
    while used(hi) > B:
        hi *= 4
        if hi > 1e300:
            return hi
    for _ in range(200):
        mid = math.sqrt(lo * hi) if lo > 0 else hi / 1e12
        if used(mid) > B:
            lo = mid
        else:
            hi = mid
        if lo > 0 and hi / lo < 1 + 1e-12:
            break
    return hi


def sp_exact_counts(cost, cur, target):
    """Min-cost re-assignment of rows to the 3 tiers with exact counts `target` (cost [n, 3] = Lagrangian D + lam C,
    cur [n] tier index 0/1/2). Successive shortest paths on the 3-tier residual graph: each unit of flow moves from a
    tier with excess to a tier with deficit along the cheaper of the direct move and the 2-move path through the third
    tier (moved rows may move again), with per-(a, b) lazy heaps of cost[r, b] - cost[r, a]. Exact (min-cost flow)
    when the start has no negative cycle, e.g. every row at its Lagrangian argmin. Returns (tiers, cost increase,
    rows whose tier changed)."""
    import heapq
    cost = np.asarray(cost, dtype=np.float64)
    cur0 = np.asarray(cur).astype(np.int64)
    cur = cur0.copy()
    need = np.asarray(target, dtype=np.int64) - np.bincount(cur, minlength=3)
    assert need.sum() == 0 and (np.asarray(target) >= 0).all(), (target, np.bincount(cur, minlength=3))
    heaps = {}
    for a in range(3):
        ra = np.nonzero(cur == a)[0]
        for b in range(3):
            if a != b:
                h = list(zip((cost[ra, b] - cost[ra, a]).tolist(), ra.tolist()))
                heapq.heapify(h)
                heaps[a, b] = h

    def peek(a, b):
        h = heaps[a, b]
        while h and cur[h[0][1]] != a:      # lazy deletion: row has left tier a
            heapq.heappop(h)
        return h[0] if h else (math.inf, -1)

    def move(r, a, b):
        heapq.heappop(heaps[a, b]) if heaps[a, b] and heaps[a, b][0][1] == r else None
        cur[r] = b
        for c in range(3):
            if c != b:
                heapq.heappush(heaps[b, c], (float(cost[r, c] - cost[r, b]), int(r)))
    total = 0.0
    while need.any():
        best = (math.inf, None)
        for a in range(3):
            if need[a] >= 0:
                continue
            for b in range(3):
                if need[b] <= 0:
                    continue
                d, r = peek(a, b)
                if d < best[0]:
                    best = (d, ((a, b),))
                m = 3 - a - b
                d1, r1 = peek(a, m)
                if d1 < math.inf:
                    # second leg out of m: the best row of m, or r1 itself (then it is the direct move, already seen)
                    d2, r2 = peek(m, b)
                    if d1 + d2 < best[0]:
                        best = (d1 + d2, ((a, m), (m, b)))
        if best[1] is None:
            raise RuntimeError("sp_exact_counts: infeasible")
        for (a, b) in best[1]:
            d, r = peek(a, b)
            move(r, a, b)
            total += d
        need[best[1][0][0]] += 1
        need[best[1][-1][1]] -= 1
    return cur, total, int((cur != cur0).sum())


def sp_tile_align_candidates(n_counts, BN):
    """Target counts with both tier boundaries on multiples of BN (floor/ceil of each; the matrix tail N may stay
    partial, as in the uniform kernel)."""
    N = int(sum(n_counts))
    c1, c2 = n_counts[0], n_counts[0] + n_counts[1]
    opts = lambda c: sorted({min(N, (c // BN) * BN), min(N, _sp_cdiv(c, BN) * BN)})
    out = []
    for a in opts(c1):
        for b in opts(c2):
            if a <= b:
                out.append((a, b - a, N - b))
    return out


def sp_tile_align(alloc, E, Fi, cols, group, BN, tiers=None, budget_bits=None, lam=None):
    """Offline tile_align: make every tier's row count of every matrix a multiple of BN (boundaries rounded) by moving
    the marginal rows in Lagrangian order, keeping total bits <= budget (default: the bits the input allocation uses).
    alloc {key: bits per row (original order), values in {2,3,4}}; E {key: [rows, len(tiers)] per-row output error};
    Fi {key: [rows] output Fisher}; cols {key: in-features}; proxy D_r(b) = E_r(b) * F_r; cost = row_bits_cost.
    Returns (new_alloc, report)."""
    tiers = list(tiers or SP_TIERS_FULL)
    ci = [tiers.index(b) for b in SP_TIERS]
    keys = sorted(alloc)
    D, C, cur = {}, {}, {}
    for k in keys:
        e = np.asarray(E[k], dtype=np.float64)[:, ci]
        f = np.asarray(Fi[k], dtype=np.float64)
        D[k] = e * f[:, None]
        C[k] = np.tile(np.array([sp_row_bits_cost(b, cols[k], group) for b in SP_TIERS], dtype=np.float64),
                       (len(f), 1))
        bk = np.asarray(alloc[k]).astype(np.int64).reshape(-1)
        assert set(np.unique(bk).tolist()) <= set(SP_TIERS), (k, np.unique(bk))
        cur[k] = bk - 2
    rows = lambda X, k: X[k][np.arange(len(cur[k])), cur[k]]
    P0 = sum(float(rows(D, k).sum()) for k in keys)
    used0 = sum(float(rows(C, k).sum()) for k in keys)
    B = used0 if budget_bits is None else float(budget_bits)
    if lam is None:
        lam = sp_lagrange_lambda(np.concatenate([D[k] for k in keys]), np.concatenate([C[k] for k in keys]), B)
    cand = {}
    for k in keys:
        cnt = np.bincount(cur[k], minlength=3)
        opts = []
        for tgt in sp_tile_align_candidates(cnt.tolist(), BN):
            new, _, nm = sp_exact_counts(D[k] + lam * C[k], cur[k], tgt)
            dD = float(D[k][np.arange(len(new)), new].sum() - rows(D, k).sum())
            dC = float(C[k][np.arange(len(new)), new].sum() - rows(C, k).sum())
            opts.append({"counts": list(tgt), "new": new, "dD": dD, "dC": dC, "moved": nm})
        cand[k] = opts
    choice = {k: min(range(len(cand[k])), key=lambda i: cand[k][i]["dD"] + lam * cand[k][i]["dC"]) for k in keys}
    slack = B - used0
    tot_dC = lambda: sum(cand[k][choice[k]]["dC"] for k in keys)
    repairs = 0
    while tot_dC() > slack + 1e-6:      # budget repair: cheapest proxy increase per bit saved
        best = None
        for k in keys:
            c0 = cand[k][choice[k]]
            for i, c in enumerate(cand[k]):
                saved = c0["dC"] - c["dC"]
                if saved > 0:
                    r = (c["dD"] - c0["dD"]) / saved
                    if best is None or r < best[0]:
                        best = (r, k, i)
        if best is None:
            raise RuntimeError("tile_align: cannot meet the budget")
        choice[best[1]] = best[2]
        repairs += 1
    fills = 0
    while True:         # budget fill: spend the freed bits on the best proxy reduction per bit that still fits
        rem = slack - tot_dC()
        best = None
        for k in keys:
            c0 = cand[k][choice[k]]
            for i, c in enumerate(cand[k]):
                extra, gain = c["dC"] - c0["dC"], c0["dD"] - c["dD"]
                if 0 < extra <= rem + 1e-6 and gain > 0 and (best is None or gain / extra > best[0]):
                    best = (gain / extra, k, i)
        if best is None:
            break
        choice[best[1]] = best[2]
        fills += 1
    new_alloc = {}
    for k in keys:
        new_alloc[k] = torch.as_tensor(cand[k][choice[k]]["new"] + 2, dtype=torch.int64)
    P1 = P0 + sum(cand[k][choice[k]]["dD"] for k in keys)
    rep = {"BN": BN, "group": group, "lambda": lam, "n_matrices": len(keys),
           "n_rows": int(sum(len(cur[k]) for k in keys)),
           "rows_moved": int(sum(cand[k][choice[k]]["moved"] for k in keys)),
           "proxy_before": P0, "proxy_after": P1, "proxy_rel_increase": P1 / P0 - 1 if P0 > 0 else 0.0,
           "bits_before": used0, "bits_after": used0 + tot_dC(), "budget_bits": B, "budget_repairs": repairs, "budget_fills": fills,
           "all_aligned": all(all(c % BN == 0 for c in cand[k][choice[k]]["counts"][:2]) for k in keys)}
    return new_alloc, rep


def _sp_shapes_of(E):
    """Rows/cols per 'layer|module' key of a dr_curves.pt (as analysis/theory_v14.shapes_of)."""
    rows = {k: v.shape[0] for k, v in E.items()}
    cols = {}
    for k in rows:
        li, n = k.split("|")
        g = lambda name: rows.get(f"{li}|{name}")
        hid = g("self_attn.o_proj")
        if n.endswith("o_proj"):
            c = g("self_attn.q_proj") or hid
        elif n.endswith("down_proj"):
            c = g("mlp.up_proj") or (g("mlp.gate_up_proj") // 2)
        else:
            c = hid
        cols[k] = c
    return cols


def sp_tile_align_report(job_dir, BNs=(32, 64, 128), alloc_name="alloc_tier_row_fisher_234.pt"):
    """CPU: proxy-loss cost of tile_align from a stored job (dr_curves.pt + the tier allocation), per BLOCK_N."""
    dr = torch.load(os.path.join(job_dir, "dr_curves.pt"), map_location="cpu")
    al = torch.load(os.path.join(job_dir, alloc_name), map_location="cpu")
    prov = {}
    pp = os.path.join(job_dir, "provenance.json")
    if os.path.exists(pp):
        prov = json.load(open(pp))
    tg = int(prov.get("tier_group", (prov.get("cfg") or {}).get("tier_group", 128)))
    E = {k: v.double().numpy() for k, v in dr["E"].items()}
    Fi = {k: v.double().numpy() for k, v in dr["F"].items()}
    cols = _sp_shapes_of(E)
    tiers = dr.get("tiers", SP_TIERS_FULL)
    keys = [k for k in al if k in E]
    out = {"job": os.path.basename(os.path.normpath(job_dir)), "tier_group": tg, "per_BN": {}}
    for BN in BNs:
        _, rep = sp_tile_align({k: al[k] for k in keys}, E, Fi, cols, tg, int(BN), tiers=tiers)
        out["per_BN"][str(BN)] = rep
    return out


# ---------------------------------------------------------------------------------------------- bench_v14
SP_MODELS = {   # [out, in] of the 7 decoder linears
    "llama3_8b": SP_SHAPES,
    "llama2_13b": {"q": (5120, 5120), "k": (5120, 5120), "v": (5120, 5120), "o": (5120, 5120),
                   "gate": (13824, 5120), "up": (13824, 5120), "down": (5120, 13824)},
    "llama3_70b": {"q": (8192, 8192), "k": (1024, 8192), "v": (1024, 8192), "o": (8192, 8192),
                   "gate": (28672, 8192), "up": (28672, 8192), "down": (8192, 28672)},
}
SP_CELLS = {"w3g128": (3, 128), "w2g64": (2, 64)}   # uniform bits, group; tier uses group SP_TIER_GROUP at equal bytes
SP_TIER_GROUP = 128
SP_E2E_DIMS = {"hidden": 4096, "inter": 14336, "heads": 32, "kv_heads": 8, "head_dim": 128, "layers": 32,
               "vocab": 128256, "ctx": 1024, "rope_theta": 500000.0, "model": "llama3_8b"}
# (BLOCK_N, BLOCK_K) autotune space, the same for every method. V13 space was [(32,128), (64,128), (128,128), (64,64)];
# since BLOCK_K = min(BLOCK_K, g), uniform g64 effectively searched {32,64,128} x 64 while the g128 kernels (W3g128
# uniform, all tier kernels) could not use BLOCK_K = 64 with BLOCK_N != 64. V14 adds the BLOCK_K = 64 shapes for every
# method (A44 in LESSONS_LEARNED): equal tuning effort, disclosed.
SP_V14_CONFIGS = [(32, 128), (64, 128), (128, 128), (32, 64), (64, 64), (128, 64), (256, 64)]
SP_V13_CONFIGS = [(32, 128), (64, 128), (128, 128), (64, 64)]
# v2-kernel variants tuned per linear for EVERY v2 method (uniform_dispatch, tier_dispatch, tier_aligned):
# 2 = qgemm_tier, 22 = qgemm_tier + K-chunks balanced by bit width, 4 / 14 / 24 = qgemm_tier_lohi (low plane in
# original order, hi items for the 3/4-bit rows; 14/24 = shorter hi K-chunks). See A44.
SP_V14_UNPACKS = [2, 22, 4, 14, 24]
# layer-level tuning (every method, A44): re-rank each linear's top-k per-linear configs inside the layer graph
SP_V14_LAYER_TOPK = 5
SP_V14_TASKS = [   # (name, model, methods), run in this priority order under the time budget
    ("core_8b", "llama3_8b", ["fp16", "uniform", "tier_dispatch"]),
    ("e2e", "llama3_8b", None),
    ("extra_8b", "llama3_8b", ["uniform_dispatch", "tier_aligned", "v13_fused", "v13_fused_perm", "v13_seg"]),
    ("all_70b", "llama3_70b", ["fp16", "uniform", "tier_dispatch", "uniform_dispatch", "tier_aligned"]),
    ("all_13b", "llama2_13b", ["fp16", "uniform", "tier_dispatch", "uniform_dispatch", "tier_aligned"]),
]
SP_V14_RESERVE_S = {"core_8b": 0, "e2e": 150, "extra_8b": 180, "all_70b": 330, "all_13b": 260}   # min. s left to start


def sp_random_packed(N, K, g, counts, seed, dev, scale=None):
    """Random packed matrix in the V13 format (random code/zero words, small positive fp16 scales) with the given
    tier counts; perm = random permutation if mixed. For timing (E2E) - same bytes and layout as a real one."""
    n2, n3, n4 = (int(c) for c in counts)
    assert n2 + n3 + n4 == N and K % 32 == 0 and K % g == 0
    G = K // g
    gen = torch.Generator(device=dev).manual_seed(seed)
    ri = lambda r, c: torch.randint(-2 ** 31, 2 ** 31 - 1, (r, c), dtype=torch.int32, device=dev, generator=gen)
    sc = scale if scale is not None else 0.02 / (8.0 * math.sqrt(K))
    P = {"N": N, "K": K, "g": g, "G": G, "n2": n2, "n3": n3, "n4": n4,
         "A": ri(K // 16, N), "ZA": ri(_sp_cdiv(G, 16), N), "B": ri(K // 32, n3), "ZB": ri(_sp_cdiv(G, 32), n3),
         "C": ri(K // 16, n4), "ZC": ri(_sp_cdiv(G, 16), n4),
         "S": ((torch.rand(G, N, device=dev, generator=gen) + 0.5) * sc).half()}
    mixed = sum(1 for c in (n2, n3, n4) if c) > 1
    P["perm"] = (torch.randperm(N, generator=torch.Generator().manual_seed(seed)).to(dev).to(torch.int32)
                 if mixed else None)
    P["bytes"] = sum(P[k].numel() * P[k].element_size() for k in ("A", "B", "C", "ZA", "ZB", "ZC", "S"))
    P["bpw"] = P["bytes"] * 8.0 / (N * K)
    return P


def _v14_bench_graph(fns, iters, warmup, flush):
    if DEV == "cuda":
        return sp_bench(sp_graph(fns), iters, warmup, flush), "graph"

    def f():
        for fn in fns:
            fn()
    return sp_bench(f, iters, min(warmup, 1), flush), "eager"


class _V14Budget(Exception):
    pass


def bench_v14(cfg=None):
    """V14 WP1 bench, one session per GPU type. Writes OUT/bench_v14.json (rewritten after every phase) and
    OUT/results.jsonl. cfg keys (all optional): Ms, iters, warmup, tune_iters, configs, tasks (names), models
    ({name: shapes} override), cells, budget_s, e2e_Ms, e2e_iters, e2e_dims, align, unpack, seed, tol."""
    cfg = dict(cfg or {})
    t_start = time.time()
    Ms = [int(m) for m in cfg.get("Ms", [1, 8, 32])]
    iters, warmup = int(cfg.get("iters", 200)), int(cfg.get("warmup", 25))
    tune_iters = int(cfg.get("tune_iters", 15))
    tol = float(cfg.get("tol", 1e-2))
    seed = int(cfg.get("seed", 0))
    budget_s = float(cfg.get("budget_s", 1380))
    configs = [tuple(c) for c in cfg.get("configs", SP_V14_CONFIGS)]
    align = int(cfg.get("align", 128))
    v2_unpacks = [int(u) for u in cfg.get("v2_unpacks", SP_V14_UNPACKS)]
    models = {k: {m: tuple(s) for m, s in v.items()} for k, v in (cfg.get("models") or SP_MODELS).items()}
    cells = {k: tuple(v) for k, v in (cfg.get("cells") or SP_CELLS).items()}
    fracs = {c: dict(SP_TIER_FRACS[c]) for c in cells}
    for c, d in (cfg.get("tier_fracs") or {}).items():
        fracs.setdefault(c, {}).update(d)
    task_list = [tuple(t) for t in cfg.get("task_list", SP_V14_TASKS)]
    task_names = cfg.get("tasks", [t[0] for t in task_list])
    tasks = [t for t in task_list if t[0] in task_names and (t[1] in models or t[0] == "e2e")]
    e2e_dims = dict(SP_E2E_DIMS, **(cfg.get("e2e_dims") or {}))
    e2e_Ms = [int(m) for m in cfg.get("e2e_Ms", Ms)]
    e2e_iters = int(cfg.get("e2e_iters", 50))
    cuda = DEV == "cuda"
    dev = torch.device(DEV)
    sms = torch.cuda.get_device_properties(0).multi_processor_count if cuda else 4
    gpu = torch.cuda.get_device_name() if cuda else "cpu"
    peak = sp_peak_gbps(gpu) if cuda else None
    torch.backends.cuda.matmul.allow_tf32 = False
    R = {"bench": "v14", "gpu": gpu, "sms": sms, "peak_gbps_spec": peak, "torch": torch.__version__,
         "cfg": cfg, "Ms": Ms, "iters": iters, "cells": cells, "tier_group": SP_TIER_GROUP, "align": align,
         "configs": configs, "linear": [], "layer": [], "e2e": [], "skipped": [], "errors": [], "equal_bytes": {},
         "phases": {}, "primary_model": cfg.get("primary_model", "llama3_8b")}
    try:
        import triton
        R["triton"] = triton.__version__
    except Exception as e:
        raise RuntimeError("bench_v14 needs triton: " + repr(e))
    R["triton_interpret"] = os.environ.get("TRITON_INTERPRET")
    flush = None
    if cuda:
        l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or 0
        flush = torch.empty(max(256 << 20, 3 * l2) // 4, dtype=torch.int32, device=dev)
        R["l2_bytes"], R["flush_bytes"] = l2, flush.numel() * 4
    PROV.update({"job": "speed_v14", "gpu": gpu, "sms": sms})

    def save():
        R["seconds"] = time.time() - t_start
        R["hspeed"] = _v14_verdict(R)
        dump_json("bench_v14.json", R)

    def rec(kind, row):
        R[kind].append(row)
        append_jsonl("results.jsonl", dict(row, kind=kind))

    def elapsed():
        return time.time() - t_start

    def check_time(where):
        if elapsed() > budget_s:
            raise _V14Budget(where)

    log(f"bench_v14: gpu={gpu} sms={sms} peak={peak} GB/s triton={R['triton']} Ms={Ms} iters={iters} "
        f"budget={budget_s:.0f}s tasks={[t[0] for t in tasks]}")

    # ---- probe + unpack choice (one choice for every method -> fair)
    _sp_probe_triton(dev, 1)
    _v14_probe(dev)
    unpack = int(cfg["unpack"]) if "unpack" in cfg else 1
    if cuda and "unpack" not in cfg:
        try:
            _sp_probe_triton(dev, 0)
            N, K = models[next(iter(models))]["gate"] if "gate" in models[next(iter(models))] else (4096, 4096)
            P = sp_random_packed(N, K, 128, (0, N, 0), seed, dev)
            tm = {}
            for u in (1, 0):
                tot = 0.0
                for M in sorted({min(Ms), max(Ms)}):
                    x = torch.randn(M, K, device=dev).half()
                    fn, _ = sp_runner(P, x, "fused", configs[0], u, sms)
                    tot += sp_bench(fn, tune_iters, 3, flush)
                tm[u] = tot
            unpack = min(tm, key=tm.get)
            R["unpack_probe_ms"] = {str(k): v for k, v in tm.items()}
            del P
        except Exception as e:
            R["errors"].append("unpack probe: " + repr(e)[:500])
    R["unpack"] = unpack
    R["v2_unpacks"] = v2_unpacks
    log(f"bench_v14: probes ok, unpack={unpack} ({elapsed():.0f}s)")

    # ---- sanity: copy bandwidth
    if cuda:
        n = 256 << 20
        a = torch.empty(n // 2, dtype=torch.float16, device=dev)
        b = torch.empty_like(a)
        R["copy_gbps"] = 2 * n / sp_bench(lambda: b.copy_(a), 50, 5, None) / 1e6
        del a, b

    chosen = {}
    ctx = dict(cfg=cfg, Ms=Ms, iters=iters, warmup=warmup, tune_iters=tune_iters, tol=tol, seed=seed, configs=configs,
               align=align, v2_unpacks=v2_unpacks, cells=cells, fracs=fracs, sms=sms, unpack=unpack, flush=flush, dev=dev, peak=peak,
               chosen=chosen, rec=rec, check_time=check_time, elapsed=elapsed, R=R)
    for (tname, model, methods) in tasks:
        res = SP_V14_RESERVE_S.get(tname, 0) * float(cfg.get("reserve_scale", 1.0))
        if elapsed() + res > budget_s:
            R["skipped"].append({"task": tname, "reason": f"budget: elapsed {elapsed():.0f}s + reserve {res:.0f}s"})
            log(f"bench_v14: SKIP {tname} (budget)")
            continue
        t1 = time.time()
        log(f"bench_v14: === {tname} ({model}) start at {elapsed():.0f}s")
        try:
            if tname == "e2e":
                _v14_e2e(ctx, e2e_dims, e2e_Ms, e2e_iters)
            else:
                _v14_model_task(ctx, tname, model, models[model], methods)
            status = "done"
        except _V14Budget as e:
            status = f"partial (budget at {e})"
            R["skipped"].append({"task": tname, "reason": status})
        except Exception as e:      # recorded; the other tasks still run (a correctness failure is an error here)
            status = "error"
            R["errors"].append(f"{tname}: " + repr(e)[:1000])
            log(f"bench_v14: {tname} FAILED: {repr(e)[:1000]}")
        if cuda:
            torch.cuda.empty_cache()
        R["phases"][tname] = {"status": status, "seconds": time.time() - t1}
        log(f"bench_v14: === {tname} {status} in {time.time() - t1:.0f}s (total {elapsed():.0f}s)")
        save()
    R["configs_chosen"] = {"|".join(map(str, k)): v for k, v in chosen.items()}
    save()
    v = R["hspeed"]
    log("bench_v14: H-SPEED " + json.dumps(v.get("primary", {}), default=str))
    log(f"bench_v14: done in {elapsed():.0f}s -> {os.path.join(OUT, 'bench_v14.json')}")
    return R


def _v14_probe(dev):
    """Tiny compile + bit-exact check of qgemm_tier (split tiles, empty tier, perm, split-K, both M paths)."""
    gen = torch.Generator().manual_seed(11)
    for counts in ((20, 41, 35), (0, 64, 32), (96, 0, 0)):
        K, g = 256, 64
        P = _v14_exact_packed(counts, K, g, gen, dev)
        T = sp_build_tiers(P)
        for M in (1, 3):
            x = torch.randint(-2, 3, (M, K), generator=gen).half().to(dev)
            ref = sp_ref(P, x)
            for sk, u in ((1, 2), (2, 1), (1, 0)):
                fn, info = sp_tier_runner(T, x, (32, 64), u, split_k=sk)
                y = fn()
                if not torch.equal(y.float(), ref.half().float()):
                    raise RuntimeError(f"qgemm_tier probe mismatch counts={counts} M={M} split={sk} unpack={u}")


def _v14_exact_packed(counts, K, g, gen, dev, perm=True):
    """Packed matrix whose fp32 reference is exact and fp16-representable for small-integer x (codes, zeros,
    power-of-two scales) -> any summation order gives the same bits."""
    N = int(sum(counts))
    bits = torch.cat([torch.full((int(n),), b, dtype=torch.int64) for b, n in zip(SP_TIERS, counts)])
    G = K // g
    q = torch.cat([torch.randint(0, 2 ** b, (1, K), generator=gen) for b in bits.tolist()]).to(torch.uint8)
    z = torch.cat([torch.randint(0, 2 ** b, (1, G), generator=gen) for b in bits.tolist()]).to(torch.uint8)
    s = (2.0 ** -torch.randint(4, 7, (N, G), generator=gen).float()).half()
    pm = torch.randperm(N, generator=gen) if perm else None
    P = sp_pack(q.to(dev), z.to(dev), s.to(dev), bits, g, perm=None if pm is None else pm.to(dev))
    return P


def _v14_version(model, mi, name, N, K, cell, kind, ctx, cnts):
    """Build one packed version: kind in u (uniform), t (tier), ta (tier, boundaries aligned). Returns V13 P."""
    ub, ug = ctx["cells"][cell]
    W = ctx["W"]
    seed = ctx["seed"] * 100003 + mi * 101 + (17 if cell == "w2g64" else 0)
    if kind == "u":
        return sp_build(W, torch.full((N,), ub), ug)
    if kind in ("d2", "d2n"):       # diagnostic: all rows 2-bit at the tier group (+ random perm for d2), not equal bytes
        P = sp_build(W, torch.full((N,), 2), SP_TIER_GROUP)
        if kind == "d2":
            P["perm"] = torch.randperm(N, generator=torch.Generator().manual_seed(seed)).to(W.device).to(torch.int32)
        return P
    c = cnts[(cell, kind)][name]
    return sp_build(W, sp_bits_from_counts(c, seed + (7 if kind == "ta" else 0)), SP_TIER_GROUP)


def _v14_model_task(ctx, tname, model, shapes, methods):
    dev, Ms, cells, R = ctx["dev"], ctx["Ms"], ctx["cells"], ctx["R"]
    rec, flush, sms, unpack = ctx["rec"], ctx["flush"], ctx["sms"], ctx["unpack"]
    iters, warmup, tune_iters, tol = ctx["iters"], ctx["warmup"], ctx["tune_iters"], ctx["tol"]
    configs = ctx["configs"]
    modules = list(shapes)
    gen = torch.Generator(device="cpu").manual_seed(ctx["seed"] * 7919 + sum(map(ord, model)))
    maxM = max(Ms)
    # tier counts at equal bytes per layer (per cell; aligned variant rounded to `align` rows)
    cnts = {}
    for cell, (ub, ug) in cells.items():
        fr = {m: ctx["fracs"][cell].get(m, {3: 1.0}) for m in modules}
        for kind, al in (("t", None), ("ta", ctx["align"])):
            c, Tb, Ub = sp_equal_bytes_counts(shapes, fr, ub, ug, SP_TIER_GROUP, quantum=al or 1, align=al)
            cnts[(cell, kind)] = c
            R["equal_bytes"][f"{model}|{cell}|{kind}"] = {"tier_bytes": Tb, "uniform_bytes": Ub,
                                                          "ratio": Tb / Ub, "counts": c}
    need = set()
    bases = [m.split("@")[0] for m in methods]
    for meth in methods:
        for cell in cells:
            if "@all2" in meth:
                need.add(("d2n" if "@all2np" in meth else "d2", cell))
                continue
            meth = meth.split("@")[0]
            if meth in ("uniform", "uniform_dispatch"):
                need.add(("u", cell))
            elif meth in ("tier_dispatch",) or meth.startswith("v13_"):
                need.add(("t", cell))
            elif meth == "tier_aligned":
                need.add(("ta", cell))
    X = {}
    for K in sorted({s[1] for s in shapes.values()}):
        X[K] = torch.randn(maxM, K, generator=gen).half().to(dev)
    data = {}
    t0 = time.time()
    for mi, name in enumerate(modules):
        N, K = shapes[name]
        W = (torch.randn(N, K, generator=gen) * 0.02).half().to(dev)
        ctx["W"] = W
        d = {"W": W if "fp16" in methods else None}
        for (kind, cell) in sorted(need):
            P = _v14_version(model, mi, name, N, K, cell, kind, ctx, cnts)
            d[("ref", kind, cell)] = sp_ref(P, X[K])
            if kind in ("t", "ta", "d2", "d2n") or "uniform_dispatch" in bases:
                d[("T", kind, cell)] = sp_build_tiers(P)
            keepP = (kind == "u" and "uniform" in bases) or (kind == "t" and any(m.startswith("v13_")
                                                                                   for m in methods))
            d[("P", kind, cell)] = P if keepP else {"perm": P["perm"], "bytes": P["bytes"], "bpw": P["bpw"],
                                                    "n2": P["n2"], "n3": P["n3"], "n4": P["n4"], "g": P["g"]}
            del P
        data[name] = d
        ctx["W"] = None
        del W
        ctx["check_time"](f"{tname} build {name}")
    log(f"bench_v14: {tname}: built {len(modules)} modules x {len(need)} versions in {time.time() - t0:.1f}s")

    v2m = ("uniform_dispatch", "tier_dispatch", "tier_aligned")

    def mk(meth, cell, d, x, kc):      # kc = (BLOCK_N, BLOCK_K, unpack)
        ps = "sorted" not in meth.split("@")[1:]       # diagnostic: output in sorted row order (no scatter)
        kd = kind_of(meth)
        meth_opts = meth.split("@")[1:]
        meth = meth.split("@")[0]
        if meth == "uniform":
            return sp_runner(d[("P", "u", cell)], x, "fused", kc[:2], kc[2], sms)
        if meth == "uniform_dispatch":
            return sp_tier_runner(d[("T", "u", cell)], x, kc[:2], kc[2], sms)
        if meth == "tier_dispatch":
            return sp_tier_runner(d[("T", kd, cell)], x, kc[:2], kc[2], sms, perm_store=ps,
                                  perm_mode="cast" if "pc" in meth_opts else "atomic")
        if meth == "tier_aligned":
            return sp_tier_runner(d[("T", "ta", cell)], x, kc[:2], kc[2], sms)
        if meth.startswith("v13_"):
            return sp_runner(d[("P", "t", cell)], x, meth[4:], kc[:2], kc[2], sms)
        raise ValueError(meth)
    kind_of = lambda meth: ("d2n" if "@all2np" in meth else "d2" if "@all2" in meth else "u" if meth.startswith("uniform")
                            else "ta" if meth.startswith("tier_aligned") else "t")

    def variant(meth):  # diagnostic method variants "<method>@<opt>[@<opt>]": uN = only unpack N, c13 = V13 configs
        base, opts = meth.split("@")[0], meth.split("@")[1:]
        cf = SP_V13_CONFIGS if "c13" in opts else configs
        us = [int(o[1:]) for o in opts if o[:1] == "u"] or (ctx["v2_unpacks"] if base in v2m else [unpack])
        return base, cf, us
    peak = ctx["peak"]
    layer_topk = int(ctx["cfg"].get("layer_topk", SP_V14_LAYER_TOPK))
    layer_iters = int(ctx["cfg"].get("layer_tune_iters", 30))
    for M in Ms:
        parts = {}
        for name in modules:
            N, K = shapes[name]
            x = X[K][:M]
            d = data[name]
            if "fp16" in methods:
                W = d["W"]
                f16 = (lambda W=W, x=x: F.linear(x, W))
                ms = sp_bench(f16, iters, warmup, flush)
                byt = N * K * 2
                rec("linear", {"model": model, "module": name, "shape": [N, K], "M": M, "cell": None,
                               "method": "fp16", "ms": ms, "bytes": byt, "gbps": byt / ms / 1e6,
                               "frac_peak": (byt / ms / 1e6 / peak) if peak else None, "launches": 1})
                parts.setdefault(("fp16", None), []).append((f16, ms, byt))
            for cell in cells:
                for meth in methods:
                    if meth == "fp16":
                        continue
                    kind = kind_of(meth)
                    Pm = d[("P", kind, cell)]
                    ref = d[("ref", kind, cell)][:M]
                    best = None
                    seen = set()
                    ranked = []
                    _, cf, us = variant(meth)
                    cands = [(c[0], min(c[1], Pm["g"]), u) for c in cf for u in us]
                    for kc in cands:
                        if kc in seen:
                            continue
                        seen.add(kc)
                        try:
                            f, inf = mk(meth, cell, d, x, kc)
                            f()
                            t = sp_bench(f, tune_iters, 2, flush) if len(cands) > 1 else 0.0
                        except Exception as e:
                            R["errors"].append(f"{model}/{name}/{cell}/{meth}/M={M} cfg {kc}: {repr(e)[:300]}")
                            continue
                        ranked.append((t, kc))
                        if best is None or t < best[0]:
                            best = (t, f, inf, kc)
                    if best is None:
                        raise RuntimeError(f"bench_v14: every config failed for {model}/{name}/{cell}/{meth}/M={M}")
                    _, fn, info, kc = best
                    fn()
                    err = sp_relerr(fn(), ref, Pm, info["out_order"])
                    if not err <= tol:
                        raise RuntimeError(f"bench_v14: {model}/{name}/{cell}/{meth}/M={M} rel err {err:.3g} > {tol}")
                    ctx["chosen"][(model, name, M, cell, meth)] = list(kc)
                    ms = sp_bench(fn, iters, warmup, flush)
                    byt = Pm["bytes"]
                    rec("linear", {"model": model, "module": name, "shape": [N, K], "M": M, "cell": cell,
                                   "method": meth, "ms": ms, "bytes": byt, "gbps": byt / ms / 1e6,
                                   "frac_peak": (byt / ms / 1e6 / peak) if peak else None,
                                   "bpw": Pm["bpw"], "rows_234": [Pm["n2"], Pm["n3"], Pm["n4"]],
                                   "out_order": info["out_order"], "launches": info["launches"],
                                   "rel_err": err, "config": dict(info["config"], **_sp_kstats(info))})
                    alt = {"name": name, "kc": kc, "ranked": [k for _, k in sorted(ranked, key=lambda r: r[0])],
                           "make": (lambda kc, meth=meth, cell=cell, d=d, x=x: mk(meth, cell, d, x, kc)),
                           "ref": ref, "Pm": Pm}
                    parts.setdefault((meth, cell), []).append((fn, ms, byt, alt))
            ctx["check_time"](f"{tname} M={M} {name}")
        log(f"bench_v14: {tname} M={M} linears done ({ctx['elapsed']():.0f}s)")
        # ---- layer = the 7 linears in one CUDA graph, cold L2, median of `iters`
        for (meth, cell), pl in parts.items():
            if len(pl) != len(modules):
                continue
            fns = [p[0] for p in pl]
            byt = sum(p[2] for p in pl)
            ltune = None
            if layer_topk > 1 and meth != "fp16":
                try:
                    fns, ltune = _v14_layer_tune(fns, [p[3] for p in pl], layer_topk, layer_iters, flush, tol)
                    for p, kc in zip(pl, ltune["configs"]):
                        ctx["chosen"][(model, p[3]["name"], M, cell, meth)] = list(kc)
                except Exception as e:
                    R["errors"].append(f"layer tune {model}/{meth}/{cell}/M={M}: {repr(e)[:300]}")
                    fns = [p[0] for p in pl]
            try:
                ms, how = _v14_bench_graph(fns, iters, warmup, flush)
            except Exception as e:
                R["errors"].append(f"layer graph {model}/{meth}/{cell}/M={M}: {repr(e)[:300]}")
                continue
            rec("layer", {"model": model, "M": M, "cell": cell, "method": meth, "ms": ms, "timing": how,
                          "ms_sum_linear": sum(p[1] for p in pl), "bytes": byt, "gbps": byt / ms / 1e6,
                          "frac_peak": (byt / ms / 1e6 / peak) if peak else None, "layer_tune": ltune})
        lay = {(r["method"], r["cell"]): r["ms"] for r in R["layer"] if r["model"] == model and r["M"] == M}
        msg = []
        for cell in cells:
            u = lay.get(("uniform", cell))
            for meth in methods:
                if meth not in ("fp16", "uniform") and (meth, cell) in lay and u:
                    msg.append(f"{meth}/{cell}={lay[(meth, cell)] / u:.3f}")
        log(f"bench_v14: {tname} M={M} layer ratios vs uniform: " + ", ".join(msg))
        del parts
    del data, X


def _v14_layer_tune(fns, alts, topk, iters, flush, tol):
    """Layer-level config choice (identical for every method): start from the per-linear winners, then one
    coordinate-descent pass over the linears trying each one's next topk-1 per-linear configs, timed as the WHOLE
    layer graph (same timing as the reported layer number, `iters` replays). Keeps a change only if the layer gets
    faster. Each candidate is checked for correctness first. Returns (fns, info)."""
    fns = list(fns)
    cur = [a["kc"] for a in alts]
    t0, _ = _v14_bench_graph(fns, iters, 3, flush)
    best_t, tried = t0, 0
    for i, a in enumerate(alts):
        for kc in [k for k in a["ranked"] if k != cur[i]][:topk - 1]:
            f, inf = a["make"](kc)
            f()
            if not sp_relerr(f(), a["ref"], a["Pm"], inf["out_order"]) <= tol:
                continue
            trial = fns[:i] + [f] + fns[i + 1:]
            t, _ = _v14_bench_graph(trial, iters, 3, flush)
            tried += 1
            if t < best_t:
                best_t, fns, cur[i] = t, trial, kc
    return fns, {"configs": [list(k) for k in cur], "per_linear_configs": [list(a["kc"]) for a in alts],
                 "t_start": t0, "t_best": best_t, "tried": tried, "topk": topk, "iters": iters}


def _v14_rms(h, w, out):
    torch.mul((h.float() * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-5)).half(), w, out=out)


def _v14_e2e(ctx, dims, Ms, iters):
    """End-to-end decode step: `layers` Llama decoder layers + final norm + fp16 LM head in ONE CUDA graph. Linears via
    the kernel under test (fp16: cuBLAS), RMSNorm, RoPE, SDPA over a ctx-token KV cache (+ the new token)."""
    dev, cells, R, rec = ctx["dev"], ctx["cells"], ctx["R"], ctx["rec"]
    sms, unpack, chosen = ctx["sms"], ctx["unpack"], ctx["chosen"]
    H, I, NH, KVH, D = dims["hidden"], dims["inter"], dims["heads"], dims["kv_heads"], dims["head_dim"]
    L, V, C = dims["layers"], dims["vocab"], dims["ctx"]
    model = dims.get("model", "llama3_8b")
    shapes = {"q": (NH * D, H), "k": (KVH * D, H), "v": (KVH * D, H), "o": (H, NH * D),
              "gate": (I, H), "up": (I, H), "down": (H, I)}
    variants = [("fp16", None)]
    for cell in cells:
        variants += [("uniform", cell), ("tier_dispatch", cell)]
    gen = torch.Generator(device="cpu").manual_seed(ctx["seed"] + 4242)
    lm_head = (torch.randn(V, H, generator=gen) * 0.02).half().to(dev)
    emb = (torch.randn(max(Ms), H, generator=gen)).half().to(dev)
    inv = 1.0 / (dims["rope_theta"] ** (torch.arange(0, D, 2).float() / D))
    ang = C * inv
    cos = torch.cat([ang.cos(), ang.cos()]).half().to(dev)
    sin = torch.cat([ang.sin(), ang.sin()]).half().to(dev)
    lnw = torch.ones(H, dtype=torch.float16, device=dev)
    cnts = {}
    for cell, (ub, ug) in cells.items():
        fr = {m: ctx["fracs"][cell].get(m, {3: 1.0}) for m in shapes}
        cnts[cell], Tb, Ub = sp_equal_bytes_counts(shapes, fr, ub, ug, SP_TIER_GROUP)
        R["equal_bytes"][f"e2e|{cell}"] = {"tier_bytes": Tb * L, "uniform_bytes": Ub * L, "ratio": Tb / Ub}

    def rope(t):    # t [..., D]
        t1, t2 = t[..., :D // 2], t[..., D // 2:]
        return t * cos + torch.cat([-t2, t1], -1) * sin

    for (meth, cell) in variants:
        ctx["check_time"](f"e2e {meth} {cell}")
        t0 = time.time()
        layers = []
        wbytes = 0
        for li in range(L):
            lay = {}
            for mi, (name, (N, K)) in enumerate(shapes.items()):
                s = ctx["seed"] * 1000003 + li * 31 + mi
                if meth == "fp16":
                    w = torch.empty(N, K, dtype=torch.float16, device=dev).normal_(0, 0.02,
                                                                                   generator=torch.Generator(device=dev).manual_seed(s))
                    lay[name] = w
                    wbytes += N * K * 2
                elif meth == "uniform":
                    ub, ug = cells[cell]
                    P = sp_random_packed(N, K, ug, (N if ub == 2 else 0, N if ub == 3 else 0, N if ub == 4 else 0),
                                         s, dev)
                    lay[name] = P
                    wbytes += P["bytes"]
                else:
                    P = sp_random_packed(N, K, SP_TIER_GROUP, cnts[cell][name], s, dev)
                    lay[name] = sp_build_tiers(P)
                    wbytes += P["bytes"]
                    if li == 0:
                        lay["_P_" + name] = P
                    del P
            layers.append(lay)
        build_s = time.time() - t0
        for M in Ms:
            ctx["check_time"](f"e2e {meth} {cell} M={M}")
            try:
                kc_ = [torch.zeros(M, KVH, C + 1, D, dtype=torch.float16, device=dev) for _ in range(L)]
                vc_ = [torch.zeros(M, KVH, C + 1, D, dtype=torch.float16, device=dev) for _ in range(L)]
                for t in kc_ + vc_:
                    t.normal_()
                xa = torch.zeros(M, H, dtype=torch.float16, device=dev)
                xo = torch.zeros(M, NH * D, dtype=torch.float16, device=dev)
                xd = torch.zeros(M, I, dtype=torch.float16, device=dev)
                hs = torch.zeros(M, H, dtype=torch.float16, device=dev)
                xf = torch.zeros(M, H, dtype=torch.float16, device=dev)
                inp = {"q": xa, "k": xa, "v": xa, "o": xo, "gate": xa, "up": xa, "down": xd}
                runs = []
                for li, lay in enumerate(layers):
                    r = {}
                    for name in shapes:
                        if meth == "fp16":
                            r[name] = (lambda w=lay[name], xx=inp[name]: F.linear(xx, w))
                        else:
                            kc = tuple(chosen.get((model, name, M, cell, meth),
                                                  (64, 128, unpack if meth == "uniform" else ctx["v2_unpacks"][0])))
                            if meth == "uniform":
                                fn, info = sp_runner(lay[name], inp[name], "fused", kc[:2], kc[2], sms)
                            else:
                                fn, info = sp_tier_runner(lay[name], inp[name], kc[:2], kc[2], sms)
                            if li == 0:     # correctness of the bound runners on layer 0
                                inp[name].normal_()
                                Pc = lay[name] if meth == "uniform" else lay["_P_" + name]
                                e = sp_relerr(fn(), sp_ref(Pc, inp[name]), Pc, info["out_order"])
                                if not e <= ctx["tol"]:
                                    raise RuntimeError(f"e2e {meth} {cell} {name} M={M}: rel err {e}")
                            r[name] = fn
                    runs.append(r)

                st = {"runs": runs, "kc": kc_, "vc": vc_}      # cleared after timing (frees the caches before next M)

                def step(st=st):
                    hs.copy_(emb[:M])
                    for li in range(L):
                        r, kcl, vcl = st["runs"][li], st["kc"][li], st["vc"][li]
                        _v14_rms(hs, lnw, xa)
                        q, k, v = r["q"](), r["k"](), r["v"]()
                        qh = rope(q.view(M, KVH, NH // KVH, D))
                        kh = rope(k.view(M, KVH, D))
                        kcl[:, :, C].copy_(kh)
                        vcl[:, :, C].copy_(v.view(M, KVH, D))
                        o = F.scaled_dot_product_attention(qh, kcl, vcl)    # GQA: the group's heads as 4 queries
                        xo.copy_(o.reshape(M, NH * D))
                        hs.add_(r["o"]())
                        _v14_rms(hs, lnw, xa)
                        torch.mul(F.silu(r["gate"]()), r["up"](), out=xd)
                        hs.add_(r["down"]())
                    _v14_rms(hs, lnw, xf)
                    return F.linear(xf, lm_head)
                if DEV == "cuda":
                    replay = sp_graph([step])
                    ms = sp_bench(replay, iters, 5, None)
                    how = "graph"
                else:
                    ms = sp_bench(step, iters, 1, None)
                    how = "eager"
                tot = wbytes + V * H * 2
                rec("e2e", {"model": model, "layers": L, "ctx": C, "M": M, "cell": cell, "method": meth, "ms": ms,
                            "tok_s": M * 1000.0 / ms, "timing": how, "weight_bytes": wbytes, "bytes_total": tot,
                            "gbps_weights": tot / ms / 1e6, "build_s": build_s})
                log(f"bench_v14: e2e {meth} {cell} M={M}: {ms:.3f} ms/step = {M * 1000.0 / ms:.1f} tok/s "
                    f"({ctx['elapsed']():.0f}s)")
                st.clear()
                del runs, kc_, vc_
                if DEV == "cuda":
                    del replay
            except (_V14Budget, KeyboardInterrupt):
                raise
            except Exception as e:
                R["errors"].append(f"e2e {meth} {cell} M={M}: {repr(e)[:500]}")
                log(f"bench_v14: e2e {meth} {cell} M={M} FAILED: {repr(e)[:300]}")
            if DEV == "cuda":
                torch.cuda.empty_cache()
        del layers
        if DEV == "cuda":
            torch.cuda.empty_cache()


def _v14_verdict(R):
    """H-SPEED (PLAN_V14 WP1): tier_dispatch / uniform layer time <= 1.05 at M = 1 per cell (Llama-3-8B layer =
    7 linears, CUDA graph, cold L2). Uniform reference = the faster of the V13 uniform kernel and the v2 kernel on
    the uniform matrix (uniform_dispatch) when both were measured (conservative). Secondary: M = 8, 32; the other
    models; E2E tokens/s ratio >= 0.95."""
    lay = {}
    for r in R["layer"]:
        lay[(r["model"], r["M"], r["cell"], r["method"])] = r["ms"]
    out = {"criterion": "layer_ms(tier_dispatch)/layer_ms(uniform) <= 1.05 at M=1, Llama-3-8B layer, per cell",
           "gpu": R.get("gpu"), "primary": {}, "secondary": {}, "e2e": {}, "diagnostics": {}}
    models = sorted({k[0] for k in lay})
    for model in models:
        for cell in R["cells"]:
            for M in R["Ms"]:
                u13 = lay.get((model, M, cell, "uniform"))
                ud = lay.get((model, M, cell, "uniform_dispatch"))
                t = lay.get((model, M, cell, "tier_dispatch"))
                if t is None or (u13 is None and ud is None):
                    continue
                ub = min(v for v in (u13, ud) if v is not None)
                e = {"tier_ms": t, "uniform_ms": u13, "uniform_dispatch_ms": ud, "uniform_best_ms": ub,
                     "ratio": t / ub, "ratio_vs_uniform_v13": (t / u13) if u13 else None,
                     "pass": t / ub <= 1.05}
                ta = lay.get((model, M, cell, "tier_aligned"))
                if ta is not None:
                    e["tier_aligned_ratio"] = ta / ub
                for ref in ("v13_fused", "v13_fused_perm", "v13_seg"):
                    if (model, M, cell, ref) in lay:
                        e[ref + "_ratio"] = lay[(model, M, cell, ref)] / ub
                f16 = lay.get((model, M, None, "fp16"))
                if f16:
                    e["speedup_vs_fp16_tier"] = f16 / t
                    e["speedup_vs_fp16_uniform"] = f16 / ub
                if model == R.get("primary_model", "llama3_8b") and M == 1:
                    out["primary"][cell] = e
                else:
                    out["secondary"].setdefault(model, {}).setdefault(cell, {})[str(M)] = e
    if out["primary"]:
        out["primary_pass"] = all(e["pass"] for e in out["primary"].values()) and \
            set(out["primary"]) == set(R["cells"])
    e2e = {(r["M"], r["cell"], r["method"]): r["tok_s"] for r in R.get("e2e", [])}
    for cell in R["cells"]:
        for M in sorted({k[0] for k in e2e}):
            u, t = e2e.get((M, cell, "uniform")), e2e.get((M, cell, "tier_dispatch"))
            if u and t:
                out["e2e"].setdefault(cell, {})[str(M)] = {
                    "tok_s_tier": t, "tok_s_uniform": u, "tok_s_fp16": e2e.get((M, None, "fp16")),
                    "ratio": t / u, "pass": t / u >= 0.95}
    return out


def job_speed_v14(cfg):
    """jobs.py entry (dispatch key 'speed_v14' must be added there): bench_v14 into OUT."""
    PROV["start_utc"] = PROV.get("start_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    R = bench_v14(cfg)
    finish({"job": "speed_v14", "bench_seconds": R.get("seconds"), "hspeed": R.get("hspeed")})
    return R


def _sp_cli(argv):
    import argparse
    global OUT
    ap = argparse.ArgumentParser(prog="speed.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench_v14", help="one-session kernel v2 bench (offline, random weights)")
    b.add_argument("--out", required=True)
    b.add_argument("--budget-s", type=float, default=None, help="time budget in s (default 1380)")
    b.add_argument("--cfg", default=None, help="JSON string or file with bench_v14 cfg overrides")
    b.add_argument("--quick", action="store_true", help="smoke run: llama3_8b core only, iters 20, M=1")
    t = sub.add_parser("tile_align_report", help="CPU: proxy-loss cost of tile_align from stored job dirs")
    t.add_argument("job_dirs", nargs="+")
    t.add_argument("--bn", default="32,64,128")
    t.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "bench_v14":
        OUT = a.out
        os.makedirs(OUT, exist_ok=True)
        cfg = {}
        if a.cfg:
            cfg = json.load(open(a.cfg)) if os.path.exists(a.cfg) else json.loads(a.cfg)
        if a.quick:
            cfg = dict({"tasks": ["core_8b"], "iters": 20, "Ms": [1]}, **cfg)
        if a.budget_s is not None:
            cfg["budget_s"] = a.budget_s
        PROV["start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        R = bench_v14(cfg)
        PROV["hspeed"] = R.get("hspeed")
        dump_json("provenance.json", dict(PROV, wall_seconds=time.time() - T0))
        print(json.dumps(R["hspeed"], indent=1, default=str))
    else:
        BNs = [int(v) for v in a.bn.split(",")]
        reps = []
        for d in a.job_dirs:
            r = sp_tile_align_report(d, BNs)
            reps.append(r)
            print(r["job"], {bn: f"{v['proxy_rel_increase'] * 100:.4f}% moved={v['rows_moved']} "
                                 f"bits {v['bits_after'] - v['bits_before']:+.0f}" for bn, v in r["per_BN"].items()},
                  flush=True)
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(reps, fh, indent=1, default=str)


if __name__ == "__main__" and os.path.basename(globals().get("__file__") or "") == "speed.py":
    _sp_cli(sys.argv[1:])
