import sys, time, torch
sys.path.insert(0, "/home/user/Quantization-AI-/research/V17.5_CKVC/code")
from ckvc import e4, solve, quant
torch.set_num_threads(4)
from transformers import AutoModelForCausalLM, Qwen3Config
ATTN = e4.register()
cfg = Qwen3Config(vocab_size=151936, hidden_size=2048, intermediate_size=6144, num_hidden_layers=2, num_attention_heads=16,
                  num_key_value_heads=8, head_dim=128, max_position_embeddings=4096, tie_word_embeddings=True)
m = AutoModelForCausalLM.from_config(cfg, attn_implementation=ATTN).eval()
ids = torch.randint(0, 151936, (2048,))
def tm(f):
    t = time.time(); f(); return time.time() - t
base, head = e4._parts(m)
print("sdpa 2L fwd+head", tm(lambda: e4.teacher_forced(m, ids)))
for meth, b in (("bf16", None), ("rtn", (2,2)), ("ckvc_prefix", (2,2))):
    st = e4.Stream(meth, b, tile=64, vgroup=32, n_prefix=64)
    t = tm(lambda: e4.teacher_forced(m, ids, st))
    print(meth, "2L total", round(t,1), "enc", round(st.enc_s,1), "attn", round(st.attn_s,1))
# head-only cost
hs = torch.randn(2048, 2048)
print("head nll", tm(lambda: e4.head_nll(m, hs, ids)))
# greedy decode step cost (2 layers)
st = e4.Stream("ckvc_prefix", (2,2), tile=64, vgroup=32, n_prefix=64)
t = tm(lambda: e4.greedy(m, ids[:1024], st, 16)); print("greedy prefix1024+16 2L", round(t,1), "enc", round(st.enc_s,1))
