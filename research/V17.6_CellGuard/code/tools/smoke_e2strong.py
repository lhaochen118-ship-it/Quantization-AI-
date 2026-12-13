import sys, os, json, random, torch
sys.path.insert(0, "/home/user/Quantization-AI-/research/V17.6_CellGuard/code")
sys.path.insert(0, "/home/user/Quantization-AI-/research/shared")
import lmio
from cellguard import e2
from transformers import AutoModelForCausalLM, Qwen3Config
cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
torch.manual_seed(0)
m = AutoModelForCausalLM.from_config(cfg).float().eval()
class Tok: eos_token_id = 0
def fake(n, T, seed, tag):
    r = random.Random(seed); return [(f"{tag}{seed}-{i}", [r.randrange(97) for _ in range(T)]) for i in range(n)]
lmio.load_model = lambda *a, **k: (m, Tok(), {"model_id": "tiny"})
lmio.concat_docs = lambda split, n, T, tok, seed, **k: [(h, ids, [h]) for h, ids in fake(n, T, seed, split)]
lmio.gsm8k_windows = lambda n, T, tok, seed, part=None: fake(n, T, seed, f"m{part}")
lmio.code_windows = lambda n, T, tok, seed, part=None: (fake(n, T, seed, f"c{part}"), "fake")
for pkg in ("e24", "e05"):
    out = f"/tmp/claude-0/s/334961436035/scratchpad/smoke/{pkg}"
    c = dict(e2.DEFAULT); c.update(package=pkg, model="tiny", seed=0, out=out, seqlen=128, n_fit_windows=4, fit_per_window=64,
                                   n_eval_windows=2, eval_per_window=64, n_fit=256, n_layers=2, mm_rounds=3, ste_min_s=1.0,
                                   bits=[4, 3] if pkg == "e24" else [4, 6], fp_k=1, rot=True, strong={"steps": 20, "block": 32})
    e2.run(c)
    f = "e24_records.json" if pkg == "e24" else "e05_records.json"
    r = json.load(open(os.path.join(out, f)))
    print(pkg, len(r), "nan", sum(1 for x in r if x.get("mse", x.get("nll")) != x.get("mse", x.get("nll"))))
    import collections
    if pkg == "e24":
        agg = collections.defaultdict(list)
        for x in r:
            if x["mode"] == "static" and x["bits"] == 4: agg[(x["pkg"], x["method"], x["set"])].append(x["mse"])
        for k in sorted(agg):
            if k[2] in ("fit", "iid", "fit_web"): print(k, round(sum(agg[k]) / len(agg[k]), 5))
    else:
        agg = collections.defaultdict(list)
        for x in r: agg[(x["method"], x["mode"])].append(x["nll"])
        pass
