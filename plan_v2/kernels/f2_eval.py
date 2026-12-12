# F2/A2 (GPU, RTX PRO 6000, internet off): byte-exact Pareto. Every staged checkpoint is dequantized to dense bf16
# by plan_v2/f2/dequant.py (embedded below by the builder) and run through ONE shared Llama forward; the BF16 base
# stays resident for token-level KL. Outputs /kaggle/working/f2_results.jsonl (one line per checkpoint).
# Env: F2_CKPTS = JSON [[name, fmt, opts], ...] fmt in gptq|awq|nvfp4|mxfp4|bnb|hqq|aqlm|gguf|plain ; F2_BASE = name
import glob, json, math, os, subprocess, sys, time
T0 = time.time()
OUT = os.environ.get("QV1_OUT", "/kaggle/working")
IN = os.environ.get("QV1_IN", "/kaggle/input")
def log(*a):
    m = f"[{time.time()-T0:7.1f}s] " + " ".join(map(str, a)); print(m, flush=True)
    open(f"{OUT}/run.log", "a").write(m + "\n")
try:
    import gguf  # noqa
except Exception:
    w = glob.glob(f"{IN}/**/wheels/gguf-*.whl", recursive=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", w[0]], check=True)
    import gguf  # noqa
import torch, torch.nn.functional as F
from safetensors import safe_open
assert torch.cuda.is_available() or os.environ.get("F2_ALLOW_CPU") == "1", "NO_GPU"
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(os.cpu_count())
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# ---- plan_v2/f2/dequant.py inlined by the builder (verified on CPU: f2/dequant_check_o_proj.json) ----
#<<DEQUANT>>
import types
D = types.SimpleNamespace(**{k: v for k, v in dict(globals()).items() if k in (
    "gptq", "awq", "nvfp4", "mxfp4_fpquant", "bnb_nf4", "hqq", "aqlm", "gguf_tensor", "gguf_unpermute")})
assert len(vars(D)) == 9, "dequant not inlined"

CKPTS = json.loads(os.environ["F2_CKPTS"]); BASE = os.environ["F2_BASE"]
SEQ, NWIKI, NC4, NKL, BS = (int(x) for x in os.environ.get("F2_SIZES", "2048,1000000000,256,64,8").split(","))

def find(name):
    m = [p for p in glob.glob(f"{IN}/**/{name}/qv1_manifest.json", recursive=True)]
    assert m, f"missing staged {name}"
    return os.path.dirname(m[0])

def split(name):
    return [json.loads(l)["text"] for l in open(glob.glob(f"{IN}/**/qv1splits/{name}.jsonl", recursive=True)[0])]

from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
bdir = find(BASE)
tok = AutoTokenizer.from_pretrained(bdir)
cfg = AutoConfig.from_pretrained(bdir)
ref = AutoModelForCausalLM.from_pretrained(bdir, dtype=torch.bfloat16).to(DEV).eval()
qm = AutoModelForCausalLM.from_pretrained(bdir, dtype=torch.bfloat16).to(DEV).eval()
BASE_SD = {k: v.detach().clone().cpu() for k, v in qm.state_dict().items()}
LIN = [k[:-len(".weight")] for k in BASE_SD if k.endswith("_proj.weight")]
assert len(LIN) == cfg.num_hidden_layers * 7
log("loaded base", bdir, "linears", len(LIN))

wiki = tok("\n\n".join(split("wikitext2_test")), return_tensors="pt").input_ids[0]
c4 = tok("\n\n".join(split("c4_val_eval")), return_tensors="pt").input_ids[0]
def windows(ids, n):
    k = min(n, ids.numel() // SEQ); return ids[: k * SEQ].view(k, SEQ)
WW, CW = windows(wiki, NWIKI), windows(c4, NC4)
log("windows wiki", WW.shape[0], "c4", CW.shape[0])

@torch.no_grad()
def evaluate(model, W, kl_n):
    nll, n, kl, top1, nk = 0.0, 0, 0.0, 0, 0
    for i in range(0, W.shape[0], BS):
        x = W[i:i + BS].to(DEV)
        lq = model(x).logits.float()
        lp = F.log_softmax(lq[:, :-1], -1)
        nll += float(-lp.gather(-1, x[:, 1:, None]).sum()); n += x[:, 1:].numel()
        if model is not ref and i < kl_n:
            lr = F.log_softmax(ref(x).logits.float()[:, :-1], -1)
            kl += float((lr.exp() * (lr - lp)).sum()); nk += x[:, 1:].numel()
            top1 += int((lr.argmax(-1) == lp.argmax(-1)).sum())
        del lq, lp
    return dict(ppl=math.exp(nll / n), kl=kl / nk if nk else None, top1=top1 / nk if nk else None, tokens=n)

def load_hf(d, fmt, opts):
    """Return {state_key: tensor} with every linear dequantized; plus raw non-linear float tensors."""
    groups, plain = {}, {}
    for fn in sorted(glob.glob(f"{d}/*.safetensors")):
        with safe_open(fn, "pt") as f:
            for k in f.keys():
                pre = next((p for p in LIN if k.startswith(p + ".")), None)
                if pre is None:
                    plain[k] = f.get_tensor(k)
                else:
                    groups.setdefault(pre, {})[k[len(pre) + 1:]] = f.get_tensor(k)
    out = {}
    for pre, t in groups.items():
        shape = tuple(BASE_SD[pre + ".weight"].shape)
        if set(t) <= {"weight", "bias"} and t["weight"].is_floating_point():
            W = t["weight"]                                    # layer kept in high precision (e.g. unsloth dynamic)
        elif fmt == "gptq": W = D.gptq(t, bits=opts.get("bits", 4))
        elif fmt == "awq": W = D.awq(t, group=opts.get("group", 128))
        elif fmt == "nvfp4": W = D.nvfp4(t)
        elif fmt == "mxfp4": W = D.mxfp4_fpquant(t, "fwd")
        elif fmt == "bnb": W = D.bnb_nf4(t, shape)
        elif fmt == "hqq": W = D.hqq(t)
        elif fmt == "aqlm": W = D.aqlm(t, 0)
        else: raise ValueError(fmt)
        assert tuple(W.shape) == shape, (pre, W.shape, shape)
        out[pre + ".weight"] = W
        if "bias" in t and t["bias"].abs().sum() > 0: out[pre + ".bias"] = t["bias"]
    for k, v in plain.items():
        if k in BASE_SD and v.is_floating_point() and tuple(v.shape) == tuple(BASE_SD[k].shape): out[k] = v
    return out

GG = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
      "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
      "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}
def load_gguf(d, opts):
    import numpy as np
    rd = gguf.GGUFReader(glob.glob(f"{d}/*.gguf")[0])
    out = {}
    for t in rd.tensors:
        n = t.name
        if n == "token_embd.weight": k = "model.embed_tokens.weight"
        elif n == "output.weight": k = "lm_head.weight"
        elif n == "output_norm.weight": k = "model.norm.weight"
        elif n.startswith("blk."):
            parts = n.split(".")
            i, part = parts[1], parts[2]
            if part not in GG or parts[-1] != "weight": continue
            k = f"model.layers.{i}.{GG[part]}.weight"
        else: continue
        shape = tuple(BASE_SD[k].shape)
        W = D.gguf_tensor(np.asarray(t.data).reshape(-1).view(np.uint8), int(t.tensor_type), shape) if int(t.tensor_type) not in (0, 1) \
            else torch.from_numpy(np.asarray(t.data, dtype=np.float32).copy()).reshape(shape)
        if n.endswith("attn_q.weight"): W = D.gguf_unpermute(W, cfg.num_attention_heads)
        if n.endswith("attn_k.weight"): W = D.gguf_unpermute(W, cfg.num_key_value_heads)
        out[k] = W
    return out

def apply(sd):
    qm.load_state_dict(BASE_SD, strict=True)
    p = dict(qm.named_parameters())
    nlin = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k in p:
                assert tuple(v.shape) == tuple(p[k].shape), k
                p[k].copy_(v.to(torch.bfloat16)); nlin += k[:-len(".weight")] in LIN
    return nlin

done = set()
if os.path.exists(f"{OUT}/f2_results.jsonl"):
    done = {json.loads(l)["name"] for l in open(f"{OUT}/f2_results.jsonl")}
r0 = {"name": BASE, "fmt": "bf16", "wiki": evaluate(ref, WW, 0), "c4": evaluate(ref, CW, 0)}
log(json.dumps(r0))
if BASE not in done: open(f"{OUT}/f2_results.jsonl", "a").write(json.dumps(r0) + "\n")
for name, fmt, opts in CKPTS:
    if name in done: continue
    t1 = time.time()
    try:
        d = find(name)
        sd = load_gguf(d, opts) if fmt == "gguf" else load_hf(d, fmt, opts)
        bad = [k for k, v in sd.items() if not torch.isfinite(v.float()).all()]
        assert not bad, f"non-finite {bad[:3]}"
        nlin = apply(sd); del sd
        assert nlin == len(LIN), f"replaced {nlin}/{len(LIN)} linears"
        r = {"name": name, "fmt": fmt, "replaced_linears": nlin, "dequant_s": round(time.time() - t1, 1),
             "wiki": evaluate(qm, WW, NKL), "c4": evaluate(qm, CW, NKL)}
    except Exception as e:
        r = {"name": name, "fmt": fmt, "error": repr(e)[:400]}
    r["total_s"] = round(time.time() - t1, 1)
    open(f"{OUT}/f2_results.jsonl", "a").write(json.dumps(r) + "\n")
    log(json.dumps(r))
print("] DONE", flush=True)
