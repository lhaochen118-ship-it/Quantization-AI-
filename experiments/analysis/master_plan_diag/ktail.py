# Diagnostic D-KTAIL: key quantization -> score-error tail, attention hijack, and position dependence.
# Methods (keys only, V kept fp): tok (per-token asym), chan (KIVI per-channel over 128-token blocks),
# chanqm (same per-channel grid + GPTQ-style error feedback across channels in the query metric H=E[q q^T],
# H estimated on SEPARATE calibration sequences), chanclip (per-channel grid shrunk to 90% range: a biased quantizer).
import torch, json, sys, math, time
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.masking_utils import sdpa_mask
from transformers import AttentionMaskInterface
from huggingface_hub import hf_hub_download
import pandas as pd
torch.manual_seed(0); torch.set_num_threads(4)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B-Base"
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
NCAL, NEV = 2, 3
BITS = [int(b) for b in (sys.argv[3] if len(sys.argv) > 3 else "2,3").split(",")]
tok = AutoTokenizer.from_pretrained(MODEL)
def text_of(split):
    p = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset")
    return "\n\n".join(pd.read_parquet(p)["text"].tolist())
cal_ids = tok(text_of("train")[:1_500_000], return_tensors="pt").input_ids[0]
ev_ids = tok(text_of("test"), return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(2)
cal = [cal_ids[s:s+L] for s in torch.randint(0, cal_ids.numel()-L-1, (NCAL,), generator=g).tolist()]
ev = [ev_ids[i*L:(i+1)*L] for i in range(NEV)]
CFG = {"mode": "fp", "bits": 2, "B": 128, "stats": None}
HQ = {}  # layer -> [Hkv, d, d] query second moments (summed over heads sharing a kv head)
TAIL = {}  # layer -> list of stats

def qparams_rows(x, bits, shrink=1.0):  # asym per row of x[..., n] over last dim
    mx, mn = x.amax(-1, keepdim=True), x.amin(-1, keepdim=True)
    c, r = (mx + mn) / 2, (mx - mn) / 2 * shrink
    mx, mn = c + r, c - r
    maxq = 2 ** bits - 1
    s = ((mx - mn) / maxq).clamp_min(1e-8); z = torch.round(-mn / s)
    return s, z, maxq
def qdq(x, s, z, maxq): return (torch.clamp(torch.round(x / s) + z, 0, maxq) - z) * s

def quant_keys(k, layer, mode, bits, B):
    # k: [b, Hkv, T, d] float
    b, H, T, d = k.shape; nb = T // B
    out = k.clone()
    if mode == "fp" or nb == 0: return out
    kb = k[:, :, :nb*B].reshape(b, H, nb, B, d)
    if mode == "tok":
        s, z, mq = qparams_rows(kb, bits); q = qdq(kb, s, z, mq)
    elif mode in ("chan", "chanclip"):
        kt = kb.transpose(-1, -2)
        s, z, mq = qparams_rows(kt, bits, 0.9 if mode == "chanclip" else 1.0)
        q = qdq(kt, s, z, mq).transpose(-1, -2)
    elif mode == "chanqm":
        kt = kb.transpose(-1, -2)                       # [b,H,nb,d,B]
        s, z, mq = qparams_rows(kt, bits)               # per channel grid  [b,H,nb,d,1]
        q = torch.empty_like(kb)
        Hm = HQ[layer]                                  # [H,d,d]
        for h in range(H):
            Hh = Hm[h].double(); damp = 0.01 * Hh.diag().mean()
            Hh = Hh + damp * torch.eye(d, dtype=torch.float64)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hh)), upper=True).float()
            W = kb[:, h].clone()                         # [b,nb,B,d]  rows=tokens, cols=channels
            sh, zh = s[:, h].transpose(-1, -2), z[:, h].transpose(-1, -2)  # [b,nb,1,d]
            for c in range(d):
                w = W[..., c]
                qc = qdq(w, sh[..., c], zh[..., c], mq)
                err = (w - qc) / Hinv[c, c]
                W[..., c+1:] -= err.unsqueeze(-1) * Hinv[c, c+1:]
                q[:, h, :, :, c] = qc
    else: raise ValueError(mode)
    out[:, :, :nb*B] = q.reshape(b, H, nb*B, d)
    return out

def attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    li = module.layer_idx
    bq, Hq, T, d = query.shape; Hkv = key.shape[1]; rep = Hq // Hkv
    scaling = scaling or d ** -0.5
    if CFG["mode"] == "collect":
        qf = query.float().reshape(bq, Hkv, rep, T, d)
        m = torch.einsum("bhrtd,bhrte->hde", qf, qf)
        HQ[li] = HQ.get(li, 0) + m
    kq = key.float() if CFG["mode"] in ("fp", "collect") else quant_keys(key.float(), li, CFG["mode"], CFG["bits"], CFG["B"])
    K = kq.repeat_interleave(rep, 1); V = value.float().repeat_interleave(rep, 1)
    q = query.float()
    sc = torch.matmul(q, K.transpose(-1, -2)) * scaling
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    P = torch.softmax(sc.masked_fill(~causal, float("-inf")), -1)
    if CFG["stats"] is not None and CFG["mode"] not in ("fp", "collect") and li in (0, 7, 14, 21, 27):
        Kf = key.float().repeat_interleave(rep, 1)
        sf = torch.matmul(q, Kf.transpose(-1, -2)) * scaling
        Pf = torch.softmax(sf.masked_fill(~causal, float("-inf")), -1)
        E = (sc - sf).masked_fill(~causal, float("nan"))
        of, oq = Pf @ V, P @ V
        rel = ((oq - of).norm(dim=-1) / of.norm(dim=-1).clamp_min(1e-6))   # [b,H,T]
        kl = (Pf * (torch.log(Pf.clamp_min(1e-30)) - torch.log(P.clamp_min(1e-30)))).sum(-1)
        tv = 0.5 * (Pf - P).abs().sum(-1)
        Ev = E[~torch.isnan(E)]
        rec = {"layer": li, "sd": Ev.std().item(), "p999": Ev.quantile(0.999).item() if Ev.numel() < 16_000_000 else Ev[torch.randperm(Ev.numel())[:8_000_000]].quantile(0.999).item(),
               "max": Ev.max().item(), "min": Ev.min().item()}
        bins = [(0, 128), (128, 512), (512, 1024), (1024, T)]
        for a, bb in bins:
            rec[f"rel_{a}"] = rel[..., a:bb].median().item(); rec[f"tv_{a}"] = tv[..., a:bb].mean().item()
            rec[f"kl_{a}"] = kl[..., a:bb].mean().item()
            # max positive score error seen by queries in this bin (over their causal keys)
            rec[f"emax_{a}"] = E[..., a:bb, :].nan_to_num(-1e9).amax(-1).median().item()
        CFG["stats"].append(rec)
    o = torch.matmul(P, V)
    return o.transpose(1, 2).contiguous().to(query.dtype), None

AttentionInterface.register("kt", attn); AttentionMaskInterface.register("kt", sdpa_mask)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="kt"); model.eval()

@torch.no_grad()
def nll(seqs):
    tot, per = [], []
    for s in seqs:
        lo = model(s[None]).logits[0, :-1].float()
        l = torch.nn.functional.cross_entropy(lo, s[1:], reduction="none"); per.append(l)
    P = torch.stack(per)  # [n, T-1]
    bins = [(0, 128), (128, 512), (512, 1024), (1024, L - 1)]
    return P.mean().item(), {f"{a}": P[:, a:b].mean().item() for a, b in bins}, P

t0 = time.time()
CFG["mode"] = "collect"; nll(cal); print("collected H", len(HQ), f"t={time.time()-t0:.0f}s", flush=True)
CFG["mode"] = "fp"; base, basebins, Pfp = nll(ev); print("fp", base, basebins, flush=True)
res = {"model": MODEL, "L": L, "fp": base, "fp_bins": basebins, "runs": []}
for bits in BITS:
    for mode in ["tok", "chan", "chanclip", "chanqm"]:
        CFG.update(mode=mode, bits=bits, stats=[])
        m, bns, P = nll(ev)
        d = (P - Pfp)
        r = {"mode": mode, "bits": bits, "nll": m, "dnll": m - base, "bins": {k: bns[k] - basebins[k] for k in bns},
             "frac_tokens_dnll_gt1": (d > 1).float().mean().item(), "attn": CFG["stats"]}
        res["runs"].append(r)
        print(f"b{bits} {mode:8s} dNLL {m-base:+.4f} bins " + " ".join(f"{k}:{v:+.3f}" for k, v in r["bins"].items())
              + f"  frac>1nat {r['frac_tokens_dnll_gt1']:.4f}  t={time.time()-t0:.0f}s", flush=True)
        for s in CFG["stats"]:
            print(f"    L{s['layer']:2d} sd {s['sd']:.3f} p999 {s['p999']:+.2f} max {s['max']:+.2f} min {s['min']:+.2f} | "
                  + " ".join(f"tv{a}:{s['tv_'+str(a)]:.3f}" for a in (0, 128, 512, 1024))
                  + " | " + " ".join(f"emax{a}:{s['emax_'+str(a)]:+.2f}" for a in (0, 128, 512, 1024)), flush=True)
        CFG["stats"] = None
json.dump(res, open(f"ktail_{MODEL.split('/')[-1]}.json", "w"), indent=1)
print("done", f"t={time.time()-t0:.0f}s")
