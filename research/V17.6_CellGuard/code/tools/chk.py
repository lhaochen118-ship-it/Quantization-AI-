import sys, json, collections, torch
sys.path.insert(0, "/home/user/Quantization-AI-/research/V17.6_CellGuard/code")
from cellguard import e2, fold
from transformers import AutoModelForCausalLM, Qwen3Config
cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
torch.manual_seed(0); m = AutoModelForCausalLM.from_config(cfg).float().eval()
wins = [("a", torch.randint(0, 97, (128,)).tolist()) for _ in range(2)]
fp = e2.nll_windows(m, wins)
ref = []
with torch.no_grad():
    for _, ids in wins:
        x = torch.tensor([ids]); lg = m(x).logits[0, :-1]
        ref.append(float(torch.nn.functional.cross_entropy(lg, x[0, 1:])))
print("nll chunked vs ref", max(abs(a - b) for a, b in zip(fp, ref)))
for mode in ("static", "dyn"):
    hs = []
    for l in range(4):
        mod = fold.mlp_of(m, l).down_proj
        d = torch.exp(torch.randn(96) * 0.3)
        hs.append(e2.DownQ(mod, d, 1e-6, torch.full((64, 1), 1e-6), 1 << 22, mode))
    for h in hs: h.install()
    q = e2.nll_windows(m, wins)
    for h in hs: h.remove()
    print(mode, "hi-res DownQ with random d vs fp", max(abs(a - b) for a, b in zip(fp, q)))
print("after remove", max(abs(a - b) for a, b in zip(fp, e2.nll_windows(m, wins))))
r = json.load(open("e24/e24_records.json"))
agg = collections.defaultdict(list); base = {}
for x in r:
    if x["mode"] == "static" and x["bits"] == 4 and x["set"] in ("fit", "fit_web", "iid"):
        agg[(x["pkg"], x["set"], x["method"])].append(x["mse"])
for k in sorted(agg):
    b = agg[(k[0], k[1], "identity")]
    print(k, round(sum(agg[k]) / sum(b), 4))
