"""SDV-KV: sequence-axis error-feedback quantization of the Value cache, with explicit per-request state.

u_t = v_t + beta * e_{t-1};  (mn_t, s_t) = min-max of u_t per channel group (stored as fp16);
q_t = mn_t + s_t * round((u_t - mn_t)/s_t);  e_t = u_t - q_t   (computed from the STORED fp16 mn/s, so the
carry is exactly what the decoder cannot see). beta = 0 is per-token RTN (KIVI-style V), beta = 1 is plain SD,
beta in (0,1) per head is SDV-beta (theory note W0-03).

State rules (W1-02): the carry belongs to one request; reset on new request; copied (never shared) on fork/beam;
snapshotted with a registered prefix; batch order never matters. Bytes: codes + fp16 scale + fp16 min per group
per token; the carry is transient state (H*d fp32 per live request) and is reported separately.
"""
from __future__ import annotations

import torch

from .pack import pack_bits


def quant_step(u: torch.Tensor, bits: int, g: int):
    """u [..., d] -> codes uint8 [..., d], mn/scale fp16 [..., d/g], deq (float32)."""
    *lead, d = u.shape
    ug = u.float().reshape(*lead, d // g, g)
    mn = ug.amin(-1).half()
    mx = ug.amax(-1)
    qmax = (1 << bits) - 1
    sc = ((mx - mn.float()) / qmax).half()
    s = sc.float().clamp_min(1e-12)[..., None]
    m = mn.float()[..., None]
    codes = torch.clamp(torch.round((ug - m) / s), 0, qmax)
    deq = (codes * s + m).reshape(*lead, d)
    return codes.to(torch.uint8).reshape(*lead, d), mn, sc, deq


def sdv_quantize(V: torch.Tensor, bits: int, g: int, beta, carry=None, order=None):
    """V [..., T, d] (any leading dims, e.g. B,H). beta: float or tensor broadcastable to V[..., 0, :]
    (e.g. [H,1] per head). Returns deq [..., T, d], codes, mn, sc, final carry, residuals E, n_saturated.
    order: optional permutation of time (shuffled-order control)."""
    T = V.shape[-2]
    e = torch.zeros_like(V[..., 0, :], dtype=torch.float32) if carry is None else carry.float().clone()
    beta = torch.as_tensor(beta, dtype=torch.float32, device=V.device)
    deq = torch.empty(V.shape, dtype=torch.float32, device=V.device)
    E = torch.empty_like(deq)
    codes = torch.empty(V.shape, dtype=torch.uint8, device=V.device)
    mn = torch.empty((*V.shape[:-1], V.shape[-1] // g), dtype=torch.float16, device=V.device)
    sc = torch.empty_like(mn)
    nsat = 0
    idx = range(T) if order is None else order
    for t in idx:
        u = V[..., t, :].float() + beta * e
        c, m, s, q = quant_step(u, bits, g)
        e = u - q
        # with scale computed on u, |e| <= s/2 (+fp16 rounding of mn/s); count anything beyond as saturation
        half = (s.float().repeat_interleave(g, -1) / 2) * (1 + 1e-2) + 1e-6
        nsat += int((e.abs() > half).sum())
        deq[..., t, :], E[..., t, :], codes[..., t, :], mn[..., t, :], sc[..., t, :] = q, e, c, m, s
    return deq, codes, mn, sc, e, E, nsat


def kv_bytes(n_tokens: int, n_heads: int, d: int, bits: int, g: int) -> dict:
    """Exact bytes of n_tokens quantized V vectors (packed codes per token-head padded to a byte + fp16 mn + fp16 scale)."""
    code = n_tokens * n_heads * (-(-d * bits // 8))
    meta = n_tokens * n_heads * (d // g) * 4
    return {"code_bytes": code, "meta_bytes": meta, "total_bytes": code + meta,
            "eff_bits_per_value": (code + meta) * 8 / (n_tokens * n_heads * d)}


class SDVCache:
    """Per-request V-cache state for SDV (reference implementation used for correctness tests and diagnostics).
    Token blocks are immutable tensors shared by reference on fork (copy-on-write); the carry is always copied."""

    def __init__(self, n_heads: int, d: int, bits: int, g: int, beta):
        self.H, self.d, self.bits, self.g = n_heads, d, bits, g
        self.beta = torch.as_tensor(beta, dtype=torch.float32)
        self.seqs: dict[str, dict] = {}
        self.prefixes: dict[str, dict] = {}

    def new(self, sid: str, prefix: str | None = None):
        if prefix is None:
            self.seqs[sid] = {"blocks": [], "carry": torch.zeros(self.H, self.d), "len": 0, "nsat": 0}
        else:
            p = self.prefixes[prefix]
            self.seqs[sid] = {"blocks": list(p["blocks"]), "carry": p["carry"].clone(), "len": p["len"], "nsat": 0}

    reset = new

    def append(self, sid: str, v: torch.Tensor):
        """v [H, T, d] new tokens of request sid (prefill chunk or one decode step)."""
        s = self.seqs[sid]
        b = self.beta.view(-1, 1) if self.beta.dim() else self.beta
        deq, codes, mn, sc, e, _, nsat = sdv_quantize(v, self.bits, self.g, b, carry=s["carry"])
        s["blocks"].append((codes, mn, sc, deq))  # immutable after append
        s["carry"], s["len"], s["nsat"] = e, s["len"] + v.shape[1], s["nsat"] + nsat
        return deq

    def fork(self, src: str, dst: str):
        s = self.seqs[src]
        self.seqs[dst] = {"blocks": list(s["blocks"]), "carry": s["carry"].clone(), "len": s["len"], "nsat": 0}

    def register_prefix(self, key: str, sid: str):
        s = self.seqs[sid]
        self.prefixes[key] = {"blocks": list(s["blocks"]), "carry": s["carry"].clone(), "len": s["len"]}

    def free(self, sid: str):
        self.seqs.pop(sid, None)

    def values(self, sid: str) -> torch.Tensor:
        return torch.cat([blk[3] for blk in self.seqs[sid]["blocks"]], dim=1)

    def codes(self, sid: str) -> torch.Tensor:
        return torch.cat([blk[0] for blk in self.seqs[sid]["blocks"]], dim=1)

    def serialized_bytes(self, sid: str) -> int:
        """Bytes from actual packing (per token-head rows padded to a byte), must equal kv_bytes()."""
        tot = 0
        for codes, mn, sc, _ in self.seqs[sid]["blocks"]:
            H, T, d = codes.shape
            for row in codes.reshape(-1, d).numpy():
                tot += len(pack_bits(row, self.bits))
            tot += mn.numel() * 2 + sc.numel() * 2
        return tot
