"""CPU smoke test of kernels/f2_eval.py: tiny Llama base + (a) GPTQ-packed RTN copy, (b) GGUF Q8_0 copy with llama.cpp
q/k permutation, (c) a plain copy. Checks: all linears replaced, plain copy == base PPL, GPTQ/GGUF PPL close to base.
Usage: python3 smoke_f2_eval.py <workdir> <tokenizer_dir>"""
import json, os, shutil, subprocess, sys
import numpy as np, torch
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
W, TOKD = sys.argv[1], sys.argv[2]
IN, OUTD = f"{W}/in", f"{W}/out"
shutil.rmtree(W, ignore_errors=True); os.makedirs(f"{IN}/s/qv1splits"); os.makedirs(OUTD)
tok = AutoTokenizer.from_pretrained(TOKD)
torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=False)
m = LlamaForCausalLM(cfg).eval()
def stage(name, fn):
    d = f"{IN}/s/{name}"; os.makedirs(d); fn(d); json.dump({"repo": "smoke"}, open(f"{d}/qv1_manifest.json", "w"))
def base(d):
    m.save_pretrained(d); tok.save_pretrained(d)
stage("base", base); stage("plain", lambda d: m.save_pretrained(d))
from safetensors.torch import save_file
def gptq(d):  # RTN 4-bit g32 asym, AutoGPTQ v1 layout (z-1 stored)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    out = {}
    for k, w in sd.items():
        if not k.endswith("_proj.weight"): out[k] = w; continue
        p = k[:-7]; Wt = w.T.contiguous().float(); I, O = Wt.shape; G = 32
        g = Wt.view(I // G, G, O); mn, mx = g.amin(1), g.amax(1); s = ((mx - mn) / 15).clamp_min(1e-8); z = torch.round(-mn / s).clamp(0, 15)
        q = torch.clamp(torch.round(g / s[:, None] + z[:, None]), 0, 15).view(I, O).to(torch.int32)
        sh = torch.arange(0, 32, 4, dtype=torch.int32)
        out[p + ".qweight"] = (q.view(I // 8, 8, O) << sh.view(1, 8, 1)).sum(1).to(torch.int32)
        zz = (z.to(torch.int32) - 1).view(I // G, O // 8, 8)
        out[p + ".qzeros"] = (zz << sh).sum(-1).to(torch.int32)
        out[p + ".scales"] = s.half(); out[p + ".g_idx"] = torch.arange(I, dtype=torch.int32) // G
    save_file(out, f"{d}/model.safetensors")
stage("gptqt", gptq)
def gg(d):
    import gguf
    from gguf import quants
    w = gguf.GGUFWriter(f"{d}/m.gguf", "llama")
    names = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output", "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
    def perm(x, nh):
        o, i = x.shape; return x.reshape(nh, 2, o // nh // 2, i).transpose(1, 2).reshape(o, i)
    for k, v in m.state_dict().items():
        a = v.float()
        if k == "model.embed_tokens.weight": n = "token_embd.weight"
        elif k == "lm_head.weight": n = "output.weight"
        elif k == "model.norm.weight": n = "output_norm.weight"
        else:
            L = k.split(".")[2]; part = k.split(".")[-2]
            if part in names:
                if part == "q_proj": a = perm(a, 4)
                if part == "k_proj": a = perm(a, 2)
                q = quants.quantize(a.numpy(), gguf.GGMLQuantizationType.Q8_0)
                w.add_tensor(f"blk.{L}.{names[part]}.weight", q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0); continue
            n = f"blk.{L}." + {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm"}[part] + ".weight"
        w.add_tensor(n, a.numpy().astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
stage("ggt", gg)
txt = open(__file__).read() * 3
for nm in ("wikitext2_test", "c4_val_eval"):
    open(f"{IN}/s/qv1splits/{nm}.jsonl", "w").write(json.dumps({"text": txt}) + "\n")
here = os.path.dirname(os.path.abspath(__file__))
src = open(f"{here}/../kernels/f2_eval.py").read().replace("#<<DEQUANT>>", open(f"{here}/../f2/dequant.py").read())
open(f"{W}/k.py", "w").write(src)
env = dict(os.environ, QV1_IN=IN, QV1_OUT=OUTD, F2_ALLOW_CPU="1", F2_SIZES="128,8,8,8,4", F2_BASE="base",
           F2_CKPTS=json.dumps([["plain", "gptq", {}], ["gptqt", "gptq", {}], ["ggt", "gguf", {}]]))
r = subprocess.run([sys.executable, f"{W}/k.py"], env=env, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])
R = {j["name"]: j for j in map(json.loads, open(f"{OUTD}/f2_results.jsonl"))}
b = R["base"]["wiki"]["ppl"]
ok = all("error" not in R[n] for n in ("plain", "gptqt", "ggt"))
ok = ok and abs(R["plain"]["wiki"]["ppl"] - b) / b < 1e-3 and R["plain"]["wiki"]["kl"] < 1e-4
ok = ok and abs(R["ggt"]["wiki"]["ppl"] - b) / b < 0.02 and R["ggt"]["wiki"]["top1"] > 0.95
ok = ok and abs(R["gptqt"]["wiki"]["ppl"] - b) / b < 0.10 and R["gptqt"]["wiki"]["kl"] > R["ggt"]["wiki"]["kl"]
print({n: (R[n].get("wiki"), R[n].get("error")) for n in R}); print("SMOKE", "PASS" if ok else "FAIL")
