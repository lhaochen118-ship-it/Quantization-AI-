import sys, os, json, random, torch
sys.path.insert(0, "/home/user/Quantization-AI-/research/V17.6_CellGuard/code")
sys.path.insert(0, "/home/user/Quantization-AI-/research/shared")
S='/tmp/claude-0/s/334961436035/scratchpad/smoke'
import lmio
from cellguard import e2
from transformers import AutoModelForCausalLM, MistralConfig
cfg = MistralConfig(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=512)
torch.manual_seed(0)
m = AutoModelForCausalLM.from_config(cfg).float().eval()
class Tok: eos_token_id = 0
def fake(n, T, seed, tag):
    r = random.Random(seed); return [(f"{tag}{seed}-{i}", [r.randrange(97) for _ in range(T)]) for i in range(n)]
lmio.load_model = lambda *a, **k: (m, Tok(), {"model_id": "tiny"})
lmio.concat_docs = lambda split, n, T, tok, seed, **k: [(h, ids, [h]) for h, ids in fake(n, T, seed, split)]
lmio.gsm8k_windows = lambda n, T, tok, seed, part=None: fake(n, T, seed, f"m{part}")
lmio.code_windows = lambda n, T, tok, seed, part=None: (fake(n, T, seed, f"c{part}"), "fake")
out = S + "/eall_Mistral"
c = dict(e2.DEFAULT); c.update(package="eall", model="tiny", seed=0, out=out, seqlen=128, n_fit_windows=4, fit_per_window=64,
                               n_eval_windows=2, eval_per_window=64, bits=[16, 4], fp_k=1, strong={"steps": 10, "block": 32}, methods=["rot","rot_cg","lrot","flat"])
e2.run(c)
import collections
r = json.load(open(os.path.join(out, "e05_records.json")))
agg = collections.defaultdict(list)
for x in r: agg[(x["method"], x.get("bits"))].append(x["nll"])
for k in sorted(agg, key=str): print(k, round(sum(agg[k]) / len(agg[k]), 5))
