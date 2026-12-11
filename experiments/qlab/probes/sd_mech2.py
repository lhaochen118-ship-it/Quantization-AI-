import os, tempfile, torch
os.environ["QLAB_OUT"] = tempfile.mkdtemp()
H = "/home/user/Quantization-AI-/experiments/qlab/release"
G = {"__name__": "x"}; exec(compile(open(H+"/qlab.py").read()+"\n"+open(H+"/jobs.py").read(), "q", "exec"), G)
torch.set_num_threads(4)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
model, tok = G["load_model"]("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, device="cpu", attn="sdpa")
win = G["eval_windows_wikitext"](tok, 512)[3].view(1, -1)
cap = {}
orig = ALL_ATTENTION_FUNCTIONS["sdpa"]
def spy(module, query, key, value, attention_mask, **kw):
    cap[module.layer_idx] = (query.detach(), key.detach(), value.detach()); return orig(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS["spy"] = spy; model.set_attn_implementation("spy")
with torch.no_grad(): model(win)
T = win.shape[1]; Q0 = 384
print("layer bits | max +score err (tok/sdc) | attn-out rel err (tok/sdc) | mass on quantized keys: fp / tok / sdc")
for li in [0, 7, 14, 27]:
    q, k, v = cap[li]; rep = q.shape[1] // k.shape[1]
    K = k.repeat_interleave(rep, 1); V = v.repeat_interleave(rep, 1)
    qq = q[:, :, Q0:]
    causal = torch.arange(T)[None, :] <= torch.arange(Q0, T)[:, None]
    def attn(Kx):
        s = torch.einsum("bhqd,bhkd->bhqk", qq, Kx) * q.shape[-1] ** -0.5
        s = s.masked_fill(~causal, float("-inf")); P = s.softmax(-1)
        return s, P, P @ V
    s0, P0, o0 = attn(K)
    for b in [2, 4]:
        res = []
        for m in ["tok", "sdc"]:
            kq = G["kv_quant"](k, m, b, 128, 8).repeat_interleave(rep, 1)
            Kx = K.clone(); Kx[:, :, :Q0] = kq[:, :, :Q0]     # earlier blocks quantized, own block FP
            s1, P1, o1 = attn(Kx)
            d = (s1 - s0)[..., :Q0]
            res.append((float(d.max()), float((o1 - o0).norm() / o0.norm()), float(P1[..., :Q0].sum(-1).mean())))
        print(f"{li:5d} {b}   | {res[0][0]:7.1f} / {res[1][0]:7.1f} | {res[0][1]:.3f} / {res[1][1]:.3f} | {float(P0[..., :Q0].sum(-1).mean()):.3f} / {res[0][2]:.3f} / {res[1][2]:.3f}")
