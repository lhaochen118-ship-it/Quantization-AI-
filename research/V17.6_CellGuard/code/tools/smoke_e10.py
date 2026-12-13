import sys, os, json, random, torch
sys.path.insert(0, "/home/user/Quantization-AI-/research/V17.6_CellGuard/code")
sys.path.insert(0, "/home/user/Quantization-AI-/research/shared")
os.environ["QR_EVAL_LOCAL"] = "/tmp/claude-0/s/334961436035/scratchpad/evaltasks"
import lmio
from cellguard import e2
from transformers import AutoModelForCausalLM, Qwen2Config, AutoTokenizer
tok = AutoTokenizer.from_pretrained("/tmp/claude-0/s/334961436035/scratchpad/smoke/tok")
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=4096)
torch.manual_seed(0)
m = AutoModelForCausalLM.from_config(cfg).float().eval()
def fake(n, T, seed, tag):
    r = random.Random(seed); return [(f"{tag}{seed}-{i}", [r.randrange(1000) for _ in range(T)]) for i in range(n)]
lmio.load_model = lambda *a, **k: (m, tok, {"model_id": "tiny"})
lmio.concat_docs = lambda split, n, T, tok, seed, **k: [(h, ids, [h]) for h, ids in fake(n, T, seed, split)]
lmio.gsm8k_windows = lambda n, T, tok, seed, part=None: fake(n, T, seed, f"m{part}")
lmio.code_windows = lambda n, T, tok, seed, part=None: (fake(n, T, seed, f"c{part}"), "fake")
lmio.find_asset = lambda rel: "/tmp/claude-0/s/334961436035/scratchpad/smoke/gsm/" + rel
out = "/tmp/claude-0/s/334961436035/scratchpad/smoke/e10"
c = dict(e2.DEFAULT); c.update(package="e10", model="tiny", seed=0, out=out, seqlen=128, n_fit_windows=2, fit_per_window=64,
        n_eval_windows=1, bits=[6], fp_k=1, methods=["fp", "identity", "rot_cg", "lrot", "flat_cg"], strong={"steps": 5, "block": 32},
        zs_n=6, gsm_n=2, gsm_new=16, item_seed=0)
e2.run(c)
r = json.load(open(os.path.join(out, "e10_records.json")))
import collections; print(len(r), collections.Counter((x["method"], x["task"]) for x in r).most_common(3))
