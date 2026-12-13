import sys, os, json, random, torch, pandas as pd
sys.path.insert(0, "/home/user/Quantization-AI-/research/V17.5_CKVC/code"); sys.path.insert(0, "/home/user/Quantization-AI-/research/shared")
import lmio
from ckvc import e4, e5
from transformers import AutoModelForCausalLM, Qwen3Config
D = "/tmp/claude-0/s/334961436035/scratchpad/smoke/assets"; os.makedirs(D, exist_ok=True)
pd.DataFrame({"question": [f"q{i} 1+{i}?" for i in range(20)], "answer": [f"so #### {i+1}" for i in range(20)]}).to_parquet(f"{D}/gsm_tr.parquet")
pd.DataFrame({"question": [f"t{i} 2+{i}?" for i in range(20)], "answer": [f"x #### {i+2}" for i in range(20)]}).to_parquet(f"{D}/gsm_te.parquet")
pd.DataFrame({"text": [" wiki text %d" % i * 40 for i in range(200)]}).to_parquet(f"{D}/wiki.parquet")
lmio.find_asset = lambda rel: {"openai__gsm8k/main/train-00000-of-00001.parquet": f"{D}/gsm_tr.parquet",
                               "openai__gsm8k/main/test-00000-of-00001.parquet": f"{D}/gsm_te.parquet",
                               "Salesforce__wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet": f"{D}/wiki.parquet"}[rel]
class Tok:
    eos_token_id = 0
    def __call__(self, t, add_special_tokens=False): return {"input_ids": [1 + ord(c) % 96 for c in t]}
    def decode(self, ids): return "".join(chr(48 + i % 10) for i in ids)
cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
torch.manual_seed(0)
m = AutoModelForCausalLM.from_config(cfg, attn_implementation=e4.register()).float().eval()
lmio.load_model = lambda *a, **k: (m, Tok(), {"model_id": "tiny"})
lmio.concat_docs = lambda split, n, T, tok, seed, **k: [(f"{split}{seed}-{i}", [random.Random(seed*100+i).randrange(1, 97) for _ in range(T)], []) for i in range(n)]
out = "/tmp/claude-0/s/334961436035/scratchpad/smoke/e5g"
c = dict(e5.DEFAULT); c.update(model="tiny", seed=0, out=out, seqlen=256, niah_lengths=[256, 512], niah_depths=[0.5], niah_keys=1,
                               gsm_n=2, gsm_new=20, wiki_n=2, n_dict_docs=2, dict_len=128, dict_per_doc=8, methods=["rtn","ckvc_mix","ckvc_mixg@0.1","ckvc_mixg"], guard_tau=0.2, tasks=["niah","wiki"], bitpairs=[[2,2]])
e5.run(c)
r = json.load(open(f"{out}/e05_records.json"))
import collections
print(len(r), collections.Counter((x["task"], x["method"], x["bp"]) for x in r))
print([ (x["task"],x["bp"],x.get("dnll_closed"), x.get("correct")) for x in r if x["task"]=="wiki"][:6])
