# D-VNS: test of V10-PROPOSAL's TV-NS (value-cache noise shaping, leaky feedback alpha) on a real LLM (CPU).
# V-only quantization; K kept FP. Per-token asym grid (per-token scale computed on v_t, as in their writer);
# feedback z_t = v_t + alpha*u_{t-1}, u reset at block boundary B; alpha in {0, .5, 1}. Also per-channel (KIVI-V-alt).
import torch, json, sys, time
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import sdpa_mask
from huggingface_hub import hf_hub_download
import pandas as pd
torch.manual_seed(0); torch.set_num_threads(4)
MODEL = "Qwen/Qwen3-0.6B-Base"; L = 2048; NEV = 3; B = int(sys.argv[1]) if len(sys.argv) > 1 else 32
tok = AutoTokenizer.from_pretrained(MODEL)
p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
ids = tok("\n\n".join(pd.read_parquet(p)["text"].tolist()), return_tensors="pt").input_ids[0]
ev = [ids[i*L:(i+1)*L] for i in range(NEV)]
CFG = {"mode": "fp", "bits": 2, "alpha": 0.0, "tv": None}
def qrow(x, bits):
    mx, mn = x.amax(-1, keepdim=True), x.amin(-1, keepdim=True); mq = 2 ** bits - 1
    s = ((mx - mn) / mq).clamp_min(1e-8); z = torch.round(-mn / s)
    return (torch.clamp(torch.round(x / s) + z, 0, mq) - z) * s
def quant_v(v, mode, bits, alpha):
    b, H, T, d = v.shape
    if mode == "fp": return v
    if mode == "chan":
        nb = T // B; out = v.clone()
        vb = v[:, :, :nb*B].reshape(b, H, nb, B, d).transpose(-1, -2)
        out[:, :, :nb*B] = qrow(vb, bits).transpose(-1, -2).reshape(b, H, nb*B, d); return out
    out = torch.empty_like(v); u = torch.zeros_like(v[:, :, 0])
    for t in range(T):
        if t % B == 0: u = torch.zeros_like(u)
        zt = v[:, :, t] + alpha * u
        q = qrow(zt, bits); u = zt - q; out[:, :, t] = q
    return out
def attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    bq, Hq, T, d = query.shape; Hkv = key.shape[1]; rep = Hq // Hkv; scaling = scaling or d ** -0.5
    vq = quant_v(value.float(), CFG["mode"], CFG["bits"], CFG["alpha"])
    K = key.float().repeat_interleave(rep, 1); V = vq.repeat_interleave(rep, 1)
    sc = torch.matmul(query.float(), K.transpose(-1, -2)) * scaling
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    P = torch.softmax(sc.masked_fill(~causal, float("-inf")), -1)
    if CFG["tv"] is not None:   # temporal total variation of attention rows (their predictor), sampled
        CFG["tv"].append((P[..., 1:] - P[..., :-1]).abs().sum(-1)[..., 256:].mean().item())
    return torch.matmul(P, V).transpose(1, 2).contiguous().to(query.dtype), None
AttentionInterface.register("vns", attn); AttentionMaskInterface.register("vns", sdpa_mask)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="vns").eval()
@torch.no_grad()
def nll():
    return torch.stack([torch.nn.functional.cross_entropy(model(s[None]).logits[0, :-1].float(), s[1:], reduction="none") for s in ev])
t0 = time.time(); CFG["tv"] = []; Pfp = nll(); tvs = CFG["tv"]; CFG["tv"] = None
print(f"B={B} fp NLL {Pfp.mean():.4f}  mean attention temporal-TV (per row, pos>256) {sum(tvs)/len(tvs):.3f}", flush=True)
res = {"B": B, "fp": Pfp.mean().item(), "attn_tv": sum(tvs)/len(tvs), "runs": []}
for bits in (2, 3):
    for mode, a in [("tok", 0.0), ("tok", 0.5), ("tok", 1.0), ("chan", 0.0)]:
        CFG.update(mode=mode, bits=bits, alpha=a); P = nll(); dl = (P - Pfp).mean(1)   # per-sequence
        res["runs"].append({"bits": bits, "mode": mode, "alpha": a, "dnll": (P - Pfp).mean().item(), "per_seq": dl.tolist()})
        print(f"V{bits} {mode:4s} alpha={a:.1f} dNLL {(P-Pfp).mean():+.4f} per-seq {[round(x,4) for x in dl.tolist()]} t={time.time()-t0:.0f}s", flush=True)
json.dump(res, open(f"vns_B{B}.json", "w"), indent=1)
