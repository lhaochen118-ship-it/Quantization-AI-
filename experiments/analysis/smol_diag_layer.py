"""CPU layer-level probe (FP inputs, like pass 1 of job_wq): for a few decoder layers, Fisher-weighted output
distortion  D = sum_rows F_row * (w-q) H (w-q)^T  of GPTQ at bits {2,3} x group {128,64,32} x act_order {T,F},
plus RTN. Answers: (a) how much does g128->g64 reduce D per model (granularity gain the allocator never sees,
since E is measured only at g128/act_order), (b) is act_order harmful for SmolLM2 at the layer level.
Calibration here is smaller than the job's (NS x SEQ tokens, C4 train, seed 0): relative comparisons only.
Reads qlab.py (read-only import); writes only to the scratchpad + experiments/analysis."""
import os, sys, json, time, importlib.util
os.environ.setdefault("QLAB_OUT", "/tmp/claude-0/s/157881563250/scratchpad/qlab_out")
os.environ.setdefault("QLAB_LOCAL_ROOT", "/tmp/claude-0/s/157881563250/scratchpad/qlab-assets")
import numpy as np, torch
torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("qlab", os.path.join(HERE, "..", "qlab", "qlab.py"))
Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
sys.path.insert(0, HERE)
from smol_diag_common import load_dr, dr_path

m_key = sys.argv[1]
NAME = {"smol17": "HuggingFaceTB/SmolLM2-1.7B", "q17b": "Qwen/Qwen3-1.7B-Base", "q4b": "Qwen/Qwen3-4B-Base"}[m_key]
LAYERS = [int(x) for x in sys.argv[2].split(",")]
NS, SEQ = int(os.environ.get("NS", 16)), int(os.environ.get("SEQ", 512))
model, tok = Q.load_model(NAME, dtype=torch.float32, device="cpu")
calib = Q.calib_c4(tok, NS, SEQ, seed=0)
_, F = load_dr(dr_path(m_key))
res = {}
t0 = time.time()


def per_group(li, names, mods, H):
    if li not in LAYERS:
        return
    W = torch.cat([m.weight.data.float() for m in mods], 0)
    f = torch.cat([torch.as_tensor(F[f"{li}|{n}"]).float() for n in names])
    for b in (2, 3):
        for g in (128, 64, 32):
            rq = Q.rtn_quantize_weight(W, [b] * W.shape[0], g)
            res[f"{li}|{names[0]}|rtn|b{b}|g{g}"] = float((f * Q.row_output_error(W, rq, H)).sum())
            for ao in (True, False):
                q = Q.gptq_quantize(W, H, torch.full((W.shape[0],), b), group=g, act_order=ao)
                e = Q.row_output_error(W, q, H)
                res[f"{li}|{names[0]}|gptq{'A' if ao else 'N'}|b{b}|g{g}"] = float((f * e).sum())
    print(f"layer {li} {names[0]} done {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(os.path.join(HERE, f"smol_diag_layer_{m_key}.json"), "w"), indent=1)


class _Stop(Exception):
    pass


def wrapped(li, names, mods, H):
    per_group(li, names, mods, H)
    if li >= max(LAYERS) and names == Q.LINEAR_GROUPS[-1]:
        raise _Stop()


try:
    Q.collect_fp_layer_stats(model, calib, "cpu", wrapped)
except _Stop:
    pass
json.dump(res, open(os.path.join(HERE, f"smol_diag_layer_{m_key}.json"), "w"), indent=1)
print("DONE", time.time() - t0)
