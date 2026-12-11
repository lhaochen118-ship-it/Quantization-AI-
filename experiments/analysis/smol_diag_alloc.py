"""Item 3: where the selected tier allocation puts its bits (weight-weighted), per module type and depth."""
import json, glob, os, math
import numpy as np, torch
from smol_diag_common import *

TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
pp = json.load(open("smol_diag_ppl.json"))["cells"]
out = {}
for m in MODELS:
    for b, g in CELLS:
        sel = pp[f"{m}|w{b}g{g}"]["tier_sel"]
        var = sel.split("_at_")[0]
        f = [d for d in job_dirs(m, b, g) if os.path.isfile(os.path.join(d, f"alloc_{var}.pt"))][0]
        A = torch.load(os.path.join(f, f"alloc_{var}.pt"), weights_only=False)
        nL = max(key_split(k)[0] for k in A) + 1
        tot = {}; agg = {}
        for k, v in A.items():
            li, t = key_split(k); c = cols_of(m, k); v = v.numpy().astype(int)
            dep = "first" if li < nL // 3 else ("mid" if li < 2 * nL // 3 else "last")
            for grp in (t, dep, "ALL", "L0", "Llast") if True else ():
                if grp == "L0" and li != 0: continue
                if grp == "Llast" and li != nL - 1: continue
                a = agg.setdefault(grp, {"w": 0, "bits": 0.0, "n0": 0, "n2": 0, "n4p": 0})
                a["w"] += c * len(v); a["bits"] += c * v.clip(max=16).sum()
                a["n0"] += c * (v == 0).sum(); a["n2"] += c * (v == 2).sum(); a["n4p"] += c * (v >= 4).sum()
        rec = {grp: {"mean_bits": a["bits"] / a["w"], "f0": a["n0"] / a["w"], "f2": a["n2"] / a["w"], "f4p": a["n4p"] / a["w"]}
               for grp, a in agg.items()}
        # fraction of the "extra bits above b" that go to each module type
        ex = {t: (rec[t]["mean_bits"] - b) * agg[t]["w"] for t in TYPES}
        rec["variant"] = var
        out[f"{m}|w{b}g{g}"] = rec
        print(f"{MODELS[m]:13s} W{b}g{g:<3d} {var:20s} ALL: mean={rec['ALL']['mean_bits']:.3f} f0={rec['ALL']['f0']:.3f} "
              f"f2={rec['ALL']['f2']:.3f} f4+={rec['ALL']['f4p']:.3f} | "
              + " ".join(f"{t[:-5]}:{rec[t]['mean_bits']:.2f}/{rec[t]['f2']:.2f}" for t in TYPES)
              + f" | depth " + " ".join(f"{d}:{rec[d]['mean_bits']:.2f}" for d in ("first", "mid", "last")))
json.dump(out, open("smol_diag_alloc.json", "w"), indent=1)
