import os, tempfile, torch
os.environ["QLAB_OUT"] = tempfile.mkdtemp()
H = "/home/user/Quantization-AI-/experiments/qlab/release"
G = {"__name__": "x"}; exec(compile(open(H+"/qlab.py").read()+"\n"+open(H+"/jobs.py").read(), "q", "exec"), G)
torch.set_num_threads(4)
model, tok = G["load_model"]("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, device="cpu", attn="eager")
win = G["eval_windows_wikitext"](tok, 512)[3].view(1, -1)
cap = {}
def hook_factory(li):
    def h(mod, args, kwargs):
        cap[li] = (kwargs.get("query"), kwargs.get("key"))
    return h
# capture post-RoPE q,k via a wrapped attention function
import transformers
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
orig = ALL_ATTENTION_FUNCTIONS["sdpa"]
def spy(module, query, key, value, attention_mask, **kw):
    cap[module.layer_idx] = (query.detach(), key.detach())
    return orig(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS["spy"] = spy
model.set_attn_implementation("spy")
with torch.no_grad(): model(win)
print("layer | bits | score-err std (tok / sd / sdc) | frac exact-zero channel err (tok / sdc) | max|k| / median|k|")
for li in [0, 7, 14, 21, 27]:
    q, k = cap[li]                      # q [1,Hq,T,d], k [1,Hkv,T,d]
    rep = q.shape[1] // k.shape[1]
    for b in [2, 4]:
        out = []
        for m in ["tok", "sd", "sdc"]:
            kq = G["kv_quant"](k, m, b, 128, 8)[:, :, :384]
            dk = (kq - k[:, :, :384]).repeat_interleave(rep, 1)
            s_err = torch.einsum("bhqd,bhkd->bhqk", q[:, :, 384:], dk) * q.shape[-1] ** -0.5
            out.append(float(s_err.std()))
        z_tok = float(((G["kv_quant"](k, "tok", b, 128, 8) - k)[:, :, :384].abs() < 1e-6).float().mean())
        z_sdc = float(((G["kv_quant"](k, "sdc", b, 128, 8) - k)[:, :, :384].abs() < 1e-6).float().mean())
        ka = k.abs().mean(dim=(0, 2))       # per-channel mean |k|
        print(f"{li:5d} | {b} | {out[0]:.3f} / {out[1]:.3f} / {out[2]:.3f} | {z_tok:.3f} / {z_sdc:.3f} | {float(ka.max() / ka.median()):.1f}")
