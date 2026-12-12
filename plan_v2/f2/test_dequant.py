"""CPU check of dequant.py on REAL public checkpoints: fetch one linear (layer 0) per format by HTTP range,
dequantize, compare with the BF16 base. Pass = relative Frobenius error in the range expected for the bit width
(4-bit: 0.03-0.20; 2-bit: 0.15-0.60) AND cosine > 0.95 (4-bit) / > 0.80 (2-bit). A layout bug gives ~1.0.
Usage: python3 test_dequant.py [o_proj|q_proj]   (writes dequant_check_<proj>.json)
"""
import json, struct, sys, urllib.request
import numpy as np
import torch
import dequant as D

HF = "https://huggingface.co"
DT = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "I32": torch.int32, "U8": torch.uint8,
      "I8": torch.int8, "I16": torch.int16, "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn}
PROJ = sys.argv[1] if len(sys.argv) > 1 else "o_proj"
GG = {"o_proj": "attn_output", "q_proj": "attn_q", "k_proj": "attn_k", "down_proj": "ffn_down"}[PROJ]


def get(url, a, b):
    req = urllib.request.Request(url, headers={"User-Agent": "qv1-f2-test", "Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req, timeout=120).read()


def tree(repo):
    req = urllib.request.Request(f"{HF}/api/models/{repo}/tree/main?recursive=1", headers={"User-Agent": "qv1-f2-test"})
    return [f["path"] for f in json.loads(urllib.request.urlopen(req, timeout=60).read()) if f["path"].endswith(".safetensors")]


def layer(repo, prefix):
    out = {}
    for fn in tree(repo):
        url = f"{HF}/{repo}/resolve/main/{fn}"
        n = struct.unpack("<Q", get(url, 0, 7))[0]
        h = json.loads(get(url, 8, 8 + n - 1))
        for k, v in h.items():
            if k.startswith(prefix + "."):
                a, b = v["data_offsets"]
                raw = get(url, 8 + n + a, 8 + n + b - 1) if b > a else b""
                t = torch.frombuffer(bytearray(raw), dtype=DT[v["dtype"]]) if raw else torch.zeros(0, dtype=DT[v["dtype"]])
                out[k[len(prefix) + 1:]] = t.reshape(v["shape"]).clone()
    return out


def gguf_layer(repo, fn, name):
    """Minimal GGUF v3 header parse (KV + tensor infos) on the first 16 MB, then range-fetch one tensor."""
    import gguf
    from gguf.constants import GGML_QUANT_SIZES
    url = f"{HF}/{repo}/resolve/main/{fn}"
    buf = get(url, 0, 16 * 2**20 - 1)
    o = 8
    nt, nkv = struct.unpack_from("<QQ", buf, o); o += 16
    def rstr(o):
        n = struct.unpack_from("<Q", buf, o)[0]; return buf[o + 8:o + 8 + n].decode(), o + 8 + n
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    align = 32
    def rval(t, o):
        if t == 8: return rstr(o)
        if t == 9:
            at, n = struct.unpack_from("<IQ", buf, o); o += 12
            for _ in range(n): _, o = rval(at, o)
            return None, o
        v = struct.unpack_from({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t], buf, o)[0]
        return v, o + SZ[t]
    for _ in range(nkv):
        k, o = rstr(o); t = struct.unpack_from("<I", buf, o)[0]; o += 4; v, o = rval(t, o)
        if k == "general.alignment": align = int(v)
    infos = {}
    for _ in range(nt):
        nm, o = rstr(o); nd = struct.unpack_from("<I", buf, o)[0]; o += 4
        dims = struct.unpack_from("<" + "Q" * nd, buf, o); o += 8 * nd
        ty, off = struct.unpack_from("<IQ", buf, o); o += 12
        infos[nm] = (dims, ty, off)
    base = (o + align - 1) // align * align
    dims, ty, off = infos[name]
    n = 1
    for d in dims: n *= d
    bs, ts = GGML_QUANT_SIZES[gguf.GGMLQuantizationType(ty)]
    raw = get(url, base + off, base + off + n // bs * ts - 1)
    return raw, ty, tuple(int(x) for x in reversed(dims))


def score(W, ref):
    W, ref = W.float(), ref.float()
    rel = float((W - ref).norm() / ref.norm())
    cos = float(torch.nn.functional.cosine_similarity(W.flatten(), ref.flatten(), dim=0))
    c = float((W * ref).sum() / (W * W).sum())
    return round(rel, 4), round(cos, 5), round(c, 4)


def main():
    pre = f"model.layers.0.self_attn.{PROJ}" if PROJ in ("o_proj", "q_proj", "k_proj") else f"model.layers.0.mlp.{PROJ}"
    ref = layer("unsloth/Meta-Llama-3.1-8B-Instruct", pre)["weight"]
    out_in = tuple(ref.shape)
    res = {}
    cases = [
        ("gptq", 4, "hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4", lambda t: D.gptq(t)),
        ("gptq-redhat", 4, "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16", lambda t: D.gptq(t)),
        ("gptq-modelcloud", 4, "ModelCloud/Meta-Llama-3.1-8B-Instruct-gptq-4bit", lambda t: D.gptq(t)),
        ("autoround-4b-sym", 4, "kaitchup/Meta-Llama-3.1-8B-Instruct-autoround-gptq-4bit-sym", lambda t: D.gptq(t)),
        ("autoround-2b", 2, "kaitchup/Llama-3.1-8B-Instruct-AutoRoundGPTQ-2bit", lambda t: D.gptq(t, bits=2)),
        ("awq-gs64", 4, "fbaldassarri/meta-llama_Llama-3.1-8B-Instruct-auto_awq-int4-gs64-sym", lambda t: D.awq(t, group=64)),
        ("awq", 4, "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", lambda t: D.awq(t)),
        ("nvfp4-modelopt", 4, "nvidia/Llama-3.1-8B-Instruct-NVFP4", lambda t: D.nvfp4(t)),
        ("nvfp4-ct", 4, "RedHatAI/Llama-3.1-8B-Instruct-NVFP4", lambda t: D.nvfp4(t)),
        ("bnb-nf4", 4, "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", lambda t: D.bnb_nf4(t, out_in)),
        ("hqq", 4, "dropbox-dash/Llama-3.1-8B-Instruct_4bitgs64_hqq_hf", lambda t: D.hqq(t)),
        ("aqlm-2x8", 2, "ISTA-DASLab/Meta-Llama-3.1-8B-Instruct-AQLM-PV-2Bit-2x8-hf", None),
        ("aqlm-1x16", 2, "ISTA-DASLab/Meta-Llama-3.1-8B-Instruct-AQLM-PV-2Bit-1x16-hf", None),
        ("mxfp4-fpquant", 4, "ISTA-DASLab/Llama-3.1-8B-Instruct-FPQuant-GPTQ-MXFP4", None),
    ]
    for name, bits, repo, fn in cases:
        try:
            t = layer(repo, pre)
            if name.startswith("aqlm"):
                cand = {f"offset{o}": score(D.aqlm(t, o), ref) for o in (0, 128)}
            elif name == "mxfp4-fpquant":
                cand = {m: score(D.mxfp4_fpquant(t, m), ref) for m in ("fwd", "fwdT", "none")}
            else:
                cand = {"default": score(fn(t), ref)}
            best = min(cand, key=lambda k: cand[k][0])
            res[name] = dict(bits=bits, variants=cand, chosen=best, rel=cand[best][0], cos=cand[best][1])
        except Exception as e:
            res[name] = dict(bits=bits, error=repr(e)[:300])
        print(name, res[name], flush=True)
    for q, bits in (("Q4_K_M", 4), ("IQ4_XS", 4), ("Q3_K_M", 3), ("IQ2_M", 2), ("Q2_K", 2)):
        try:
            raw, ty, shape = gguf_layer("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", f"Meta-Llama-3.1-8B-Instruct-{q}.gguf", f"blk.0.{GG}.weight")
            W = D.gguf_tensor(raw, ty, shape)
            cand = {"raw": score(W, ref)}
            if PROJ in ("q_proj", "k_proj"):
                cand["unpermuted"] = score(D.gguf_unpermute(W, 32 if PROJ == "q_proj" else 8), ref)
            best = min(cand, key=lambda k: cand[k][0])
            res[f"gguf-{q}"] = dict(bits=bits, ggml_type=ty, variants=cand, chosen=best, rel=cand[best][0], cos=cand[best][1])
        except Exception as e:
            res[f"gguf-{q}"] = dict(bits=bits, error=repr(e)[:300])
        print(q, res[f"gguf-{q}"], flush=True)
    ok = {}
    for k, r in res.items():
        if "error" in r:
            ok[k] = False; continue
        lo, hi, cmin = (0.03, 0.20, 0.95) if r["bits"] >= 4 else (0.03, 0.40, 0.90) if r["bits"] == 3 else (0.03, 0.60, 0.80)  # GGUF mixes keep some linears at higher types
        ok[k] = lo <= r["rel"] <= hi and r["cos"] >= cmin
    json.dump(dict(proj=PROJ, results=res, pass_=ok), open(f"dequant_check_{PROJ}.json", "w"), indent=1)
    print("PASS" if all(ok.values()) else "FAIL", {k: v for k, v in ok.items() if not v})


if __name__ == "__main__":
    main()
