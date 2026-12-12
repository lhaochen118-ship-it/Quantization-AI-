"""Exact quantizers, bit packing and serialization (W1-02).

Every reported bit budget must come from `serialize()` bytes, never from nominal bits (plan §11, §12).
Integer formats: asymmetric INT{2,3,4,8} with group size g along the last axis; fp16 scale per group,
zero-point (integer, `bits` wide) bit-packed across groups (GPTQ `qzeros` layout).
FP4 formats: MXFP4 (E2M1, block 32, E8M0 power-of-two scale, 1 byte) and NVFP4 (E2M1, block 16,
FP8-E4M3 block scale + one fp32 tensor scale).
"""
from __future__ import annotations

import json
import struct

import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)  # magnitudes, code = sign<<3 | idx


def _e4m3_table() -> np.ndarray:
    vals = []
    for code in range(256):
        s, e, m = code >> 7, (code >> 3) & 0xF, code & 0x7
        if e == 0xF and m == 0x7:
            vals.append(np.nan)  # E4M3FN: only NaN, no inf
            continue
        v = (m / 8) * 2.0 ** (-6) if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        vals.append(-v if s else v)
    return np.array(vals, dtype=np.float64)


E4M3 = _e4m3_table()
_E4M3_POS = np.unique(E4M3[(~np.isnan(E4M3)) & (E4M3 >= 0)])


def to_e4m3(x: np.ndarray) -> np.ndarray:
    """round-to-nearest onto the positive E4M3 grid (scales are positive), saturating at 448."""
    x = np.clip(x, 0, 448.0)
    i = np.clip(np.searchsorted(_E4M3_POS, x), 1, len(_E4M3_POS) - 1)
    lo, hi = _E4M3_POS[i - 1], _E4M3_POS[i]
    return np.where(x - lo <= hi - x, lo, hi)


# ---------------------------------------------------------------- bit packing ----------------------------------
def pack_bits(codes: np.ndarray, bits: int) -> bytes:
    """Little-endian contiguous bitstream of unsigned codes < 2**bits."""
    c = np.asarray(codes, dtype=np.uint64).ravel()
    assert c.size == 0 or int(c.max()) < (1 << bits), "code out of range"
    if bits == 8:
        return c.astype(np.uint8).tobytes()
    bitarr = ((c[:, None] >> np.arange(bits, dtype=np.uint64)) & 1).astype(np.uint8).ravel()
    return np.packbits(bitarr, bitorder="little").tobytes()


def unpack_bits(buf: bytes, bits: int, n: int) -> np.ndarray:
    if bits == 8:
        return np.frombuffer(buf, dtype=np.uint8)[:n].astype(np.int64)
    bitarr = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")[: n * bits]
    return (bitarr.reshape(n, bits).astype(np.int64) << np.arange(bits)).sum(1)


# ---------------------------------------------------------------- quantizers -----------------------------------
def quant_int(W: np.ndarray, bits: int, g: int):
    """Asymmetric min-max RTN per group of g along the last axis. Returns codes, scale(fp16), zero(int)."""
    assert W.shape[-1] % g == 0, "group must divide the row (legal packing only)"
    Wg = W.reshape(-1, g).astype(np.float32)
    lo, hi = Wg.min(1), Wg.max(1)
    qmax = (1 << bits) - 1
    scale = ((hi - lo) / qmax).astype(np.float16)
    s = scale.astype(np.float32)
    s[s == 0] = 1.0
    zero = np.clip(np.round(-lo / s), 0, qmax).astype(np.int64)
    codes = np.clip(np.round(Wg / s[:, None]) + zero[:, None], 0, qmax).astype(np.int64)
    return codes, scale, zero


def dequant_int(codes, scale, zero, shape):
    s = scale.astype(np.float32)
    s[s == 0] = 1.0
    return ((codes - zero[:, None]) * s[:, None]).reshape(shape)


def quant_fp4(W: np.ndarray, fmt: str):
    blk = 32 if fmt == "mxfp4" else 16
    assert W.shape[-1] % blk == 0
    Wb = W.reshape(-1, blk).astype(np.float32)
    amax = np.abs(Wb).max(1)
    tensor_scale = np.float32(1.0)
    if fmt == "mxfp4":
        e = np.ceil(np.log2(np.maximum(amax, 1e-30) / 6.0))
        e = np.clip(e, -127, 127)
        scale = 2.0 ** e
        scale_codes = (e + 127).astype(np.int64)  # E8M0
    else:
        tensor_scale = np.float32(max(amax.max(), 1e-30) / (6.0 * 448.0))
        scale = to_e4m3(amax / 6.0 / tensor_scale) * tensor_scale
        scale_codes = np.array([np.nanargmin(np.abs(E4M3 - v)) for v in scale / tensor_scale], dtype=np.int64)
    scale = np.where(scale == 0, 1.0, scale)
    x = Wb / scale[:, None]
    idx = np.abs(np.abs(x)[..., None] - E2M1).argmin(-1)
    codes = (np.signbit(x).astype(np.int64) << 3) | idx
    return codes, scale_codes, scale.astype(np.float32), tensor_scale


def dequant_fp4(codes, scale, shape):
    mag = E2M1[codes & 7]
    return (np.where(codes >> 3, -mag, mag) * scale[:, None]).reshape(shape)


# ---------------------------------------------------------------- serialization --------------------------------
def serialize(name: str, W: np.ndarray, fmt: str, bits: int = 4, g: int = 128) -> tuple[bytes, dict]:
    """Returns (blob, ledger_row). blob = 4-byte header length + JSON header + sections; every byte counted."""
    shape = list(W.shape)
    if fmt == "int":
        codes, scale, zero = quant_int(W, bits, g)
        sections = {"codes": pack_bits(codes, bits), "scale": scale.tobytes(), "zero": pack_bits(zero, bits)}
        hdr = {"name": name, "fmt": "int", "bits": bits, "g": g, "shape": shape}
    elif fmt in ("mxfp4", "nvfp4"):
        codes, scale_codes, _, ts = quant_fp4(W, fmt)
        sections = {"codes": pack_bits(codes, 4), "scale": scale_codes.astype(np.uint8).tobytes()}
        if fmt == "nvfp4":
            sections["tensor_scale"] = struct.pack("<f", float(ts))
        hdr = {"name": name, "fmt": fmt, "shape": shape}
    elif fmt == "bf16":
        import torch  # bf16 has no numpy dtype
        sections = {"raw": torch.from_numpy(W.astype(np.float32)).to(torch.bfloat16).view(torch.int16).numpy().tobytes()}
        hdr = {"name": name, "fmt": "bf16", "shape": shape}
    else:
        raise ValueError(fmt)
    hdr["sections"] = {k: len(v) for k, v in sections.items()}
    hj = json.dumps(hdr, sort_keys=True).encode()
    blob = struct.pack("<I", len(hj)) + hj + b"".join(sections[k] for k in hdr["sections"])
    n = int(np.prod(shape))
    row = {"name": name, "fmt": fmt, "bits": bits if fmt == "int" else (4 if "fp4" in fmt else 16), "g": g,
           "n_params": n, "total_bytes": len(blob), "header_bytes": 4 + len(hj),
           **{f"{k}_bytes": len(v) for k, v in sections.items()}, "eff_bpw": len(blob) * 8 / n}
    return blob, row


def deserialize(blob: bytes) -> tuple[dict, np.ndarray]:
    hl = struct.unpack("<I", blob[:4])[0]
    hdr = json.loads(blob[4:4 + hl])
    off, sec = 4 + hl, {}
    for k, ln in hdr["sections"].items():
        sec[k] = blob[off:off + ln]
        off += ln
    assert off == len(blob), "trailing bytes"
    shape, n = hdr["shape"], int(np.prod(hdr["shape"]))
    if hdr["fmt"] == "int":
        b, g = hdr["bits"], hdr["g"]
        codes = unpack_bits(sec["codes"], b, n).reshape(-1, g)
        scale = np.frombuffer(sec["scale"], dtype=np.float16).copy()
        zero = unpack_bits(sec["zero"], b, n // g)
        return hdr, dequant_int(codes, scale, zero, shape)
    if hdr["fmt"] in ("mxfp4", "nvfp4"):
        blk = 32 if hdr["fmt"] == "mxfp4" else 16
        codes = unpack_bits(sec["codes"], 4, n).reshape(-1, blk)
        sc = np.frombuffer(sec["scale"], dtype=np.uint8).astype(np.int64)
        if hdr["fmt"] == "mxfp4":
            scale = 2.0 ** (sc - 127)
        else:
            ts = struct.unpack("<f", sec["tensor_scale"])[0]
            scale = E4M3[sc] * ts
        scale = np.where(scale == 0, 1.0, scale)
        return hdr, dequant_fp4(codes, scale, shape)
    import torch
    raw = torch.from_numpy(np.frombuffer(sec["raw"], dtype=np.int16).copy()).view(torch.bfloat16).float().numpy()
    return hdr, raw.reshape(shape)
