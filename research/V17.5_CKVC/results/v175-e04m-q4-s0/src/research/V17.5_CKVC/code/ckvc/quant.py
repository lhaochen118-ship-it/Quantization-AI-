"""V17.5 CKVC: fixed-grid KIVI-style KV quantizers, bit packing and byte ledger.
K: per-channel asymmetric affine over the tokens of a closed tile (KIVI); V: per-token asymmetric affine over channel
groups. Scales and zero points are stored in fp16 and the dequantizer uses the fp16-rounded values, so QDQ here is
bit-identical to a packed decode. CKVC never changes scales/zeros/bit-width: only integer codes inside the grid."""
import math
import torch


def _affine(x, bits, dim):
    qmax = (1 << bits) - 1
    mn = x.amin(dim=dim, keepdim=True)
    mx = x.amax(dim=dim, keepdim=True)
    scale = ((mx - mn) / qmax).clamp_min(1e-8).to(torch.float16).to(x.dtype)
    zero = mn.to(torch.float16).to(x.dtype)
    codes = torch.round((x - zero) / scale).clamp_(0, qmax)
    return codes, scale, zero


def quant_k_tile(k, bits):
    """k [B, d] -> codes [B, d] (float holding ints), scale [1, d], zero [1, d]"""
    return _affine(k, bits, 0)


def quant_v_tile(v, bits, group=32):
    """v [B, d] -> codes [B, d], scale [B, d] (expanded per group), zero [B, d]"""
    B, d = v.shape
    g = min(group, d)
    assert d % g == 0
    vg = v.reshape(B, d // g, g)
    codes, scale, zero = _affine(vg, bits, 2)
    return codes.reshape(B, d), scale.expand(B, d // g, g).reshape(B, d), zero.expand(B, d // g, g).reshape(B, d)


def dequant(codes, scale, zero):
    return codes * scale + zero


def pack(codes, bits):
    """codes: int tensor/array of values in [0, 2^bits) -> bytes (little-endian bitstream)"""
    flat = [int(c) for c in codes.reshape(-1).tolist()]
    acc, nacc, out = 0, 0, bytearray()
    for c in flat:
        acc |= c << nacc
        nacc += bits
        while nacc >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nacc -= 8
    if nacc:
        out.append(acc & 0xFF)
    return bytes(out)


def unpack(buf, bits, n):
    acc, nacc, out, it = 0, 0, [], iter(buf)
    mask = (1 << bits) - 1
    while len(out) < n:
        while nacc < bits:
            acc |= next(it) << nacc
            nacc += 8
        out.append(acc & mask)
        acc >>= bits
        nacc -= bits
    return out


def tile_bytes(B, d, bk, bv, vgroup=32):
    """Exact payload of one closed tile of one KV head: packed codes + fp16 scale/zero metadata."""
    k = math.ceil(B * d * bk / 8) + 2 * 2 * d                 # per-channel scale+zero, fp16
    v = math.ceil(B * d * bv / 8) + 2 * 2 * B * (d // min(vgroup, d))
    return {"k_bytes": k, "v_bytes": v, "total": k + v, "bf16_bytes": 2 * 2 * B * d}
