# CPU smoke of jobs.job_gate_v14 (both modes) on tiny random Llamas with monkeypatched data loaders. ~1 min.
import os, sys, copy, json, tempfile
os.environ["QLAB_OUT"] = OUT = tempfile.mkdtemp()
HERE = os.path.dirname(os.path.abspath(__file__))
src = "\n".join(open(os.path.join(HERE, f)).read() for f in ("qlab.py", "jobs.py", "tier_slim.py"))
G = {"__name__": "qlab_gate_test"}
exec(compile(src, "qlab_inline", "exec"), G)
sys.path.insert(0, HERE)
import test_offload as T
torch = G["torch"]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(T.TOK)
V = len(tok)
base = T.tiny(torch.bfloat16, L=4, vocab=V)
G["load_model"] = lambda name, **k: (copy.deepcopy(base), tok)
g = torch.Generator().manual_seed(0)
G["calib_c4"] = lambda tok, n, seqlen, seed=0: [torch.randint(0, V, (64,), generator=g) for _ in range(min(n, 4))]
G["eval_windows_wikitext"] = lambda tok, seqlen: [torch.randint(0, V, (64,), generator=g) for _ in range(4)]
G["zs_docs"] = lambda task: [([("The cat sat on", " the mat"), ("A dog", " ran")], 0, ["the mat", "ran"])] * 5
G["CFG"] = {"job": "gate_v14", "mode": "offload_gate", "model": "toy", "n_resident": 2, "slim_layers": 2}
G["job_gate_v14"](G["CFG"])
R = json.load(open(os.path.join(OUT, "gate_summary.json")))
assert R["GATE_OFFLOAD_PASS"], R["equal"]
assert R["GATE_SLIM_FAST_PASS"], R["slim_fast_gate"]
# dry70b: layered loader on the tiny model (reuses test_offload's per-layer writer by running its loader test setup)
def fake_layered(name, dev, **k):
    m = copy.deepcopy(base); G["offload_model"](m, dev, 2); G["PROV"]["offload"]["s"] = 0; return m, tok
G["load_model_layered"] = fake_layered
G["CFG"] = {"job": "gate_v14", "mode": "dry70b", "model": "toy", "awq_group": 32, "nsamples": 4, "fisher_samples": 2, "zs_docs": 5}
G["job_gate_v14"](G["CFG"])
R = json.load(open(os.path.join(OUT, "gate_summary.json")))
assert R["DRY70B_PASS"] and R["fisher_finite"], R
print(json.dumps(R["time"]))
print("GATE V14 SMOKE OK")
