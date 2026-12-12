"""F2 — format-agnostic dequantizers: public quantized checkpoint tensors -> dense W [out, in] (float32).

Why: the RTX PRO 6000 tier runs with internet off on a Python 3.13 / Blackwell image, so format-specific CUDA
kernels (gptqmodel, autoawq, exllamav2, llama.cpp) are not admissible. Every checkpoint is dequantized to dense
weights once, then evaluated by ONE shared bf16 Llama forward -> quality differences come only from the stored
values, never from kernels. Bytes are counted separately (plan_v2/f1).

Each function takes a dict {suffix: torch.Tensor} holding the tensors of ONE linear layer (suffix = part after
the layer prefix, e.g. 'qweight') and returns W [out, in]. Verified against the BF16 base by test_dequant.py.
"""
import json
import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
AWQ_REVERSE = [0, 4, 1, 5, 2, 6, 3, 7]


def _nib_i32(x, axis, bits=4):
    """int32 tensor packed with 32/bits values along `axis` -> unpacked (lowest bits first). bits in {2,4,8}."""
    n, m = 32 // bits, (1 << bits) - 1
    sh = torch.arange(0, 32, bits, dtype=torch.int32)
    if axis == 0:
        v = (x.unsqueeze(1) >> sh.view(1, n, 1)) & m
        return v.reshape(-1, x.shape[1])
    v = (x.unsqueeze(-1) >> sh) & m
    return v.reshape(x.shape[0], -1)


def gptq(t, zero_plus_one=True, bits=4):
    q = _nib_i32(t["qweight"], 0, bits)                       # [in, out]
    z = _nib_i32(t["qzeros"], 1, bits) + int(zero_plus_one)    # [G, out]  (AutoGPTQ v1 stores z-1)
    s = t["scales"].float()                              # [G, out]
    gi = t["g_idx"].long() if "g_idx" in t else torch.arange(q.shape[0]) // (q.shape[0] // s.shape[0])
    return ((q - z[gi]).float() * s[gi]).T.contiguous()


def awq(t, group=128):
    def un(x):
        v = _nib_i32(x, 1)
        idx = torch.arange(v.shape[1]).view(-1, 8)[:, AWQ_REVERSE].reshape(-1)
        return v[:, idx]
    q, z, s = un(t["qweight"]), un(t["qzeros"]), t["scales"].float()   # [in,out], [G,out], [G,out]
    gi = torch.arange(q.shape[0]) // group
    return ((q - z[gi]).float() * s[gi]).T.contiguous()


def _fp4(packed):
    p = packed.to(torch.int64)
    v = torch.stack([E2M1[p & 15], E2M1[p >> 4]], dim=-1)   # low nibble = even element
    return v.reshape(packed.shape[0], -1)


def nvfp4(t):
    w = _fp4(t["weight_packed"] if "weight_packed" in t else t["weight"])
    sc = t["weight_scale"].float()                                         # [out, in/16] E4M3
    if "weight_global_scale" in t:   # compressed-tensors: x = q * s / gs
        sc = sc / t["weight_global_scale"].float().reshape(())
    else:                            # modelopt: x = q * s * s2
        sc = sc * t["weight_scale_2"].float().reshape(())
    return (w.view(w.shape[0], -1, 16) * sc.unsqueeze(-1)).reshape(w.shape[0], -1)


def mxfp4_fpquant(t, mode="fwd", global_scale=3.0):
    """FP-Quant (fp_quant 0.3.2, linear.py L196): 'MXFP4 abs_max quantization implicitly multiplies by 3.0'
    -> W = fp4 * 2^(e-127) / 3, stored in the Hadamard (block 32) domain."""
    w = _fp4(t["qweight"])
    sc = torch.pow(2.0, t["scales"].float() - 127) / global_scale          # E8M0, block 32
    w = (w.view(w.shape[0], -1, 32) * sc.unsqueeze(-1))
    if mode == "none":
        return w.reshape(w.shape[0], -1)
    H = {"fwd": t["forward_hadamard_matrix"], "bwd": t["backward_hadamard_matrix"]}[mode[:3]].float()
    if mode.endswith("T"):
        H = H.T
    return (w @ H).reshape(w.shape[0], -1)


def bnb_nf4(t, out_in):
    qs = json.loads(bytes(t["weight.quant_state.bitsandbytes__nf4"].tolist()).decode())
    bs, nbs = qs["blocksize"], qs.get("nested_blocksize", 256)
    am = t["weight.absmax"]
    if "weight.nested_absmax" in t:
        idx = torch.arange(am.numel()) // nbs
        am = t["weight.nested_quant_map"].float()[am.long()] * t["weight.nested_absmax"].float()[idx] + float(qs.get("nested_offset", 0.0))
    p = t["weight"].reshape(-1).to(torch.int64)
    v = torch.stack([p >> 4, p & 15], dim=-1).reshape(-1)                  # high nibble first
    w = t["weight.quant_map"].float()[v].view(-1, bs) * am.float().view(-1, 1)
    return w.reshape(out_in)


def hqq(t):
    shape = tuple(int(x) for x in t["shape"].tolist())
    p = t["W_q"]
    q = torch.cat([(p >> 4) & 15, p & 15], dim=0).float()                  # hqq '4bit_u8': halves along dim 0
    w = (q - t["zero"].float()) * t["scale"].float()
    return w.reshape(shape)


def aqlm(t, offset=0):
    codes = t["codes"].long()                                              # [out, in/8, K]
    cb = t["codebooks"].float()                                            # [K, C, 1, 8]
    K, C = cb.shape[0], cb.shape[1]
    codes = (codes + offset) % C
    w = sum(cb[k, codes[..., k], 0, :] for k in range(K))                  # [out, in/8, 8]
    return (w.reshape(codes.shape[0], -1) * t["scales"].float().view(-1, 1))


def gguf_tensor(data_u8, qtype, shape_out_in):
    import numpy as np
    from gguf import quants, GGMLQuantizationType
    a = quants.dequantize(np.frombuffer(bytes(data_u8), dtype=np.uint8), GGMLQuantizationType(qtype))
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).reshape(shape_out_in)


def gguf_unpermute(w, n_head):
    """llama.cpp convert permutes q/k rows for rotary layout; undo it to get the HF layout."""
    out, inp = w.shape
    return w.reshape(n_head, out // n_head // 2, 2, inp).transpose(1, 2).reshape(out, inp)
