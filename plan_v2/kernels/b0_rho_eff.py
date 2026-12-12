# Plan V2 / B0 (CPU Kaggle + internet, 0 GPU-h): token-correlation of KV quantization error.
# rho_eff = sum_q ||sum_t a_qt e_t||^2 / sum_q sum_t a_qt^2 ||e_t||^2   (=1 for errors independent across tokens)
# V: per-token groups (g=128 along d, KIVI-V). K: per-channel groups over 128-token blocks (KIVI-K).
# Methods: RTN vs position-seeded SUBTRACTIVE dither (3 seeds; zero storage). K side also reports the EXACT read-out
# error through softmax. Preregistered gate G-B0 in plan_v2/PLAN_V2.md. Env: B0_MODEL=[name, repo, rev]
import base64, json, math, os, random, subprocess, sys, time, zlib
_B = os.environ.pop("B0_DOCS_B64", None)          # 150 KB: keep it out of child-process environments (E2BIG)
import importlib.metadata as _md
try:
    _tv = _md.version("transformers")
except Exception:
    _tv = None
if _tv != "5.27.1":   # install BEFORE any transformers import (mixing versions breaks imports)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "huggingface_hub>=0.34", "hf_transfer"], check=True)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
import torch
torch.set_num_threads(os.cpu_count())
T0 = time.time(); OUT = os.environ.get("QV1_OUT", "/kaggle/working")
def log(*a):
    m = f"[{time.time()-T0:7.1f}s] " + " ".join(map(str, a)); print(m, flush=True)
    open(f"{OUT}/run.log", "a").write(m + "\n")
NAME, REPO, REV = json.loads(os.environ["B0_MODEL"])
CTX, NQ = int(os.environ.get("B0_CTX", 4096)), int(os.environ.get("B0_NQ", 256))
G, BITS, SEEDS = 128, (2, 3, 4), (0, 1, 2)
_b = open(os.environ["B0_DOCS_FILE"]).read() if os.environ.get("B0_DOCS_FILE") else _B
DOCS = json.loads(zlib.decompress(base64.b64decode(_b)))

def q_groups(x, bits, u=None):
    """x [..., n, G] asymmetric min-max per last-dim group; u = dither in step units (same shape) or None."""
    mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((mx - mn) / qmax).clamp_min(1e-8)
    z = (x - mn) / s
    if u is None:
        return torch.round(z).clamp(0, qmax) * s + mn
    return (torch.round(z + u).clamp(0, qmax) - u) * s + mn

def gen(seed, li, shape):
    g = torch.Generator().manual_seed(1_000_003 * seed + 7919 * li + 17)   # stands in for a counter RNG over (seed, layer, head, pos, ch)
    return torch.rand(shape, generator=g) - 0.5

def quant_v(v, bits, seed, li):   # v [H,T,d], groups along d per token
    H, T, d = v.shape; x = v.reshape(H, T, d // G, G)
    u = None if seed is None else gen(seed, li, x.shape)
    return q_groups(x, bits, u).reshape(H, T, d)

def quant_k(k, bits, seed, li):   # k [H,T,d], per-channel groups over 128-token blocks
    H, T, d = k.shape; Tb = T // G * G
    x = k[:, :Tb].reshape(H, Tb // G, G, d).transpose(2, 3)               # [H, nb, d, G]
    u = None if seed is None else gen(seed, li + 10_000, x.shape)
    out = k.clone(); out[:, :Tb] = q_groups(x, bits, u).transpose(2, 3).reshape(H, Tb, d)
    return out

CAP = {}
def cap_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    qi = CAP["qidx"]
    CAP["layers"][module.layer_idx] = (query[0, :, qi].float().clone(), key[0].float().clone(), value[0].float().clone(), scaling or query.shape[-1] ** -0.5)
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)

def analyse(li, q, k, v, scale, acc):
    Hq, Hkv = q.shape[0], k.shape[0]; rep = Hq // Hkv; T = k.shape[1]
    qi = CAP["qidx"]
    mask = torch.arange(T)[None, :] > qi[:, None]
    kr, vr = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
    S = torch.einsum("hqd,htd->hqt", q, kr) * scale
    A = torch.softmax(S.masked_fill(mask[None], float("-inf")), -1)          # [Hq,Nq,T]
    y = torch.einsum("hqt,htd->hqd", A, vr)
    A2 = A * A
    for bits in BITS:
        for meth, seed in [("rtn", None)] + [(f"dith{s}", s) for s in SEEDS]:
            # V side: linear read-out error
            ev = (quant_v(v, bits, seed, li) - v).repeat_interleave(rep, 0)  # [Hq,T,d]
            num = torch.linalg.vector_norm(torch.einsum("hqt,htd->hqd", A, ev), dim=-1).pow(2)   # [Hq,Nq]
            den = torch.einsum("hqt,ht->hq", A2, ev.pow(2).sum(-1))
            # K side: exact read-out error through softmax, plus linearised rho_eff on r_t = ds_t (v_t - y)
            ek = (quant_k(k, bits, seed, li) - k).repeat_interleave(rep, 0)
            dS = torch.einsum("hqd,htd->hqt", q, ek) * scale
            Aq = torch.softmax((S + dS).masked_fill(mask[None], float("-inf")), -1)
            errk = torch.linalg.vector_norm(torch.einsum("hqt,htd->hqd", Aq - A, vr), dim=-1).pow(2)
            dSm = dS.masked_fill(mask[None], 0.0)
            lin = torch.einsum("hqt,htd->hqd", A * dSm, vr) - (A * dSm).sum(-1, keepdim=True) * y
            numk = torch.linalg.vector_norm(lin, dim=-1).pow(2)
            rn2 = (vr.pow(2).sum(-1)[:, None, :] - 2 * torch.einsum("hqd,htd->hqt", y, vr) + y.pow(2).sum(-1, keepdim=True))  # ||v_t - y||^2
            denk = (A2 * dSm.pow(2) * rn2).sum(-1)
            mass = (Aq - A).abs().sum(-1) / 2                                  # TV distance of attention rows
            for h in range(Hkv):
                sl = slice(h * rep, (h + 1) * rep)
                key = f"{li}|{h}|{bits}|{meth}"
                a = acc.setdefault(key, [0.0] * 7)
                for j, t in enumerate((num, den, errk, numk, denk, mass, y.pow(2).sum(-1))):
                    a[j] += float(t[sl].sum())

def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
    d = os.environ.get("B0_LOCAL") or snapshot_download(REPO, revision=REV, local_dir="/tmp/m", max_workers=8, ignore_patterns=["*.pth", "original/*", "*.gguf", "*.bin"])
    AttentionInterface.register("qv1cap", cap_attn)
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="qv1cap").eval()
    log("loaded", NAME, REV[:8])
    docs, seen = [], set()
    for r in DOCS:
        ids = tok(r["text"], return_tensors="pt").input_ids[0]
        if ids.numel() >= CTX and r["task"] not in seen:
            docs.append((r["task"], r["key"], ids[:CTX])); seen.add(r["task"])
    rng = random.Random(0)
    CAP["qidx"] = torch.tensor(sorted(set(range(CTX - NQ // 2, CTX)) | set(rng.sample(range(CTX // 2, CTX - NQ // 2), NQ // 2))))
    acc = {}
    for task, key, ids in docs:
        CAP["layers"] = {}
        with torch.no_grad():
            model.model(ids.view(1, -1))
        for li, (q, k, v, sc) in sorted(CAP["layers"].items()):
            analyse(li, q, k, v, sc, acc)
        log("doc", task, key, "layers", len(CAP["layers"]))
    json.dump({"model": NAME, "repo": REPO, "rev": REV, "docs": [(t, k) for t, k, _ in docs], "acc": acc,
               "cols": ["v_num", "v_den", "k_err_exact", "k_num_lin", "k_den_lin", "k_tv", "y2"]}, open(f"{OUT}/b0_acc.json", "w"))
    S = {}
    for key, a in acc.items():
        li, h, bits, meth = key.split("|")
        s = S.setdefault((bits, meth), {"v_num": 0, "v_den": 0, "k_err": 0, "k_num": 0, "k_den": 0, "heads_v": [], "heads_k": []})
        s["v_num"] += a[0]; s["v_den"] += a[1]; s["k_err"] += a[2]; s["k_num"] += a[3]; s["k_den"] += a[4]
        s["heads_v"].append(a[0] / max(a[1], 1e-30)); s["heads_k"].append(a[3] / max(a[4], 1e-30))
    summ = {}
    for bits in map(str, BITS):
        r = S[(bits, "rtn")]
        dv = [math.sqrt(S[(bits, f"dith{s}")]["v_num"] / r["v_num"]) for s in SEEDS]
        dk = [math.sqrt(S[(bits, f"dith{s}")]["k_err"] / r["k_err"]) for s in SEEDS]
        mv, mk = sum(dv) / 3, sum(dk) / 3
        sv = math.sqrt(sum((x - mv) ** 2 for x in dv) / 2); sk = math.sqrt(sum((x - mk) ** 2 for x in dk) / 2)
        summ[bits] = {"rho_eff_v_rtn_pooled": r["v_num"] / r["v_den"], "rho_eff_k_rtn_pooled": r["k_num"] / r["k_den"],
                      "share_heads_v_rho_gt_1.5": sum(x > 1.5 for x in r["heads_v"]) / len(r["heads_v"]),
                      "share_heads_k_rho_gt_1.5": sum(x > 1.5 for x in r["heads_k"]) / len(r["heads_k"]),
                      "rho_eff_v_dither_pooled": sum(S[(bits, f"dith{s}")]["v_num"] / S[(bits, f"dith{s}")]["v_den"] for s in SEEDS) / 3,
                      "readout_ratio_v_dither_over_rtn": [mv, sv], "readout_ratio_k_exact_dither_over_rtn": [mk, sk],
                      "n_heads": len(r["heads_v"])}
    s2 = summ["2"]
    summ["gate_inputs_2bit"] = {
        "rho_side_alive": s2["share_heads_v_rho_gt_1.5"] >= 0.10 or s2["share_heads_k_rho_gt_1.5"] >= 0.10,
        "dither_wins_v": s2["readout_ratio_v_dither_over_rtn"][0] < 1 - 2 * s2["readout_ratio_v_dither_over_rtn"][1],
        "dither_wins_k": s2["readout_ratio_k_exact_dither_over_rtn"][0] < 1 - 2 * s2["readout_ratio_k_exact_dither_over_rtn"][1]}
    json.dump(summ, open(f"{OUT}/b0_summary.json", "w"), indent=1)
    log(json.dumps(summ["gate_inputs_2bit"]), json.dumps({b: [round(summ[b]["rho_eff_v_rtn_pooled"], 3), round(summ[b]["rho_eff_k_rtn_pooled"], 3)] for b in map(str, BITS)}))
    print("] DONE", flush=True)

main()
