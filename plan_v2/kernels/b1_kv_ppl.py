# Plan V2 / B1 (GPU RTX, internet off): PPL with simulated KV quantization (KIVI layout: K per-channel over 128-token
# blocks, V per-token groups of 128), RTN vs position-seeded SUBTRACTIVE dither (3 seeds, zero storage).
# Part 1: whole-model configs. Part 2: per-layer V-only 2-bit intervention (RTN vs dither seed 0) -> per-layer gain,
# for the preregistered Spearman(gain_l, rho_eff_l from B0) >= 0.5 test.  Env: B1_MODELS=[[name, dirname], ...]
import glob, json, math, os, subprocess, sys, time
import importlib.metadata as _md
IN = os.environ.get("QV1_IN", "/kaggle/input"); OUT = os.environ.get("QV1_OUT", "/kaggle/working")
if _md.version("transformers") != "5.27.1":       # Qwen3.5 needs >= 5.27; install offline BEFORE importing it
    w = [p for p in sorted(glob.glob(f"{IN}/**/wheels/*.whl", recursive=True))
         if os.path.basename(p).split("-")[0].lower() in ("transformers", "huggingface_hub", "tokenizers", "safetensors", "hf_xet")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *w], check=True)
os.environ["USE_HUB_KERNELS"] = "0"   # 5.27.1 enables hub kernels by default; the RTX image ships an incompatible `kernels`
import torch, torch.nn.functional as F
T0 = time.time()
def log(*a):
    m = f"[{time.time()-T0:7.1f}s] " + " ".join(map(str, a)); print(m, flush=True)
    open(f"{OUT}/run.log", "a").write(m + "\n")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
assert DEV == "cuda" or os.environ.get("B1_ALLOW_CPU") == "1", "NO_GPU"
SEQ, NWIN, NLAYERWIN = (int(x) for x in os.environ.get("B1_SIZES", "2048,128,32").split(","))
G = 128

def qg(x, bits, u):
    mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1; s = ((mx - mn) / qmax).clamp_min(1e-8); z = (x - mn) / s
    if u is None: return torch.round(z).clamp(0, qmax) * s + mn
    return (torch.round(z + u).clamp(0, qmax) - u) * s + mn

def dither(seed, li, side, shape, dev):
    g = torch.Generator(device=dev).manual_seed(1_000_003 * seed + 7919 * li + 104729 * side + 17)
    return torch.rand(shape, generator=g, device=dev) - 0.5

def quant_v(v, bits, seed, li):            # [B,H,T,d]
    B, H, T, d = v.shape; x = v.float().reshape(B, H, T, d // G, G)
    u = None if seed is None else dither(seed, li, 1, x.shape, x.device)
    return qg(x, bits, u).reshape(B, H, T, d).to(v.dtype)

def quant_k(k, bits, seed, li):
    B, H, T, d = k.shape; Tb = T // G * G
    x = k[:, :, :Tb].float().reshape(B, H, Tb // G, G, d).transpose(-1, -2)
    u = None if seed is None else dither(seed, li, 0, x.shape, x.device)
    out = k.clone(); out[:, :, :Tb] = qg(x, bits, u).transpose(-1, -2).reshape(B, H, Tb, d).to(k.dtype)
    return out

CFG = {"kb": None, "vb": None, "seed": None, "layers": None}
def kvq_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    li = module.layer_idx
    if CFG["layers"] is None or li in CFG["layers"]:
        if CFG["kb"]: key = quant_k(key, CFG["kb"], CFG["seed"], li)
        if CFG["vb"]: value = quant_v(value, CFG["vb"], CFG["seed"], li)
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)

def split(name):
    return [json.loads(l)["text"] for l in open(glob.glob(f"{IN}/**/qv1splits/{name}.jsonl", recursive=True)[0])]

@torch.no_grad()
def nll(model, W):
    tot, n = 0.0, 0
    for i in range(0, W.shape[0], 4):
        x = W[i:i + 4].to(DEV)
        lp = F.log_softmax(model(x).logits.float()[:, :-1], -1)
        tot += float(-lp.gather(-1, x[:, 1:, None]).sum()); n += x[:, 1:].numel()
    return tot / n

def run_model(name, dname):
    from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
    AttentionInterface.register("qv1kvq", kvq_attn)
    src = glob.glob(f"{IN}/**/{dname}/config.json", recursive=True)[0].rsplit("/", 1)[0]
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, attn_implementation="qv1kvq", use_kernels=False).to(DEV).eval()
    attn_layers = sorted({m.layer_idx for m in model.modules() if hasattr(m, "layer_idx") and hasattr(m, "k_proj")})
    def win(name, n):
        ids = tok("\n\n".join(split(name)), return_tensors="pt").input_ids[0]
        k = min(n, ids.numel() // SEQ); return ids[: k * SEQ].view(k, SEQ)
    DS = {"wiki": win("wikitext2_test", NWIN), "c4": win("c4_val_eval", NWIN)}
    log("loaded", name, "attn layers", len(attn_layers), {k: v.shape[0] for k, v in DS.items()})
    res = {"model": name, "attn_layers": attn_layers, "configs": {}, "per_layer": {}}
    confs = [("fp", None, None)] + [(f"{tag}", kb, vb) for tag, kb, vb in
             (("K2V2", 2, 2), ("K3V3", 3, 3), ("K16V2", None, 2), ("K2V16", 2, None), ("K4V2", 4, 2))]
    for tag, kb, vb in confs:
        for meth, seed in ([("none", None)] if tag == "fp" else [("rtn", None), ("d0", 0), ("d1", 1), ("d2", 2)]):
            CFG.update(kb=kb, vb=vb, seed=seed, layers=None)
            r = {ds: nll(model, W) for ds, W in DS.items()}
            res["configs"][f"{tag}|{meth}"] = r
            log(name, tag, meth, {k: round(math.exp(v), 4) for k, v in r.items()})
            json.dump(res, open(f"{OUT}/b1_{name}.json", "w"), indent=1)
    Wl = DS["c4"][:NLAYERWIN]
    for li in attn_layers:
        for meth, seed in (("rtn", None), ("d0", 0)):
            CFG.update(kb=None, vb=2, seed=seed, layers={li})
            res["per_layer"][f"{li}|{meth}"] = nll(model, Wl)
        json.dump(res, open(f"{OUT}/b1_{name}.json", "w"), indent=1)
    CFG.update(layers=None)
    log(name, "per-layer done")
    del model; torch.cuda.empty_cache()

for name, dname in json.loads(os.environ["B1_MODELS"]):
    if os.path.exists(f"{OUT}/b1_{name}.json") and "per_layer" in open(f"{OUT}/b1_{name}.json").read() and \
       len(json.load(open(f"{OUT}/b1_{name}.json"))["per_layer"]) > 0:
        continue
    run_model(name, dname)
print("] DONE", flush=True)
