"""Granularity hypothesis, weight side: how much does a finer group (128 -> 64 -> 32) reduce RTN error,
per model? Natural column order (as GPTQ act_order=False / the g64 baselines), asymmetric min-max with fp16
scale (copy of qlab.qparams). Rows subsampled (NROW per matrix, fixed seed); errors also Fisher-weighted
with the per-row output Fisher F from dr_curves (Hessian-free, so a weight-space lower-level view).
Also: intra-group outlier asymmetry r = range(worse 64-half)/range(better 64-half) of each 128-group."""
import json, os, sys, gc
import numpy as np, torch
from safetensors import safe_open
from smol_diag_common import *

torch.set_num_threads(4)
NROW = int(os.environ.get("NROW", 512))
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def qdq_groups(W, b, g):
    r, c = W.shape
    X = W.view(r, c // g, g)
    xmin = X.min(-1, keepdim=True)[0].clamp(max=0); xmax = X.max(-1, keepdim=True)[0].clamp(min=0)
    tie = xmax == xmin
    xmin = torch.where(tie, xmin - 1, xmin); xmax = torch.where(tie, xmax + 1, xmax)
    mq = 2.0 ** b - 1
    s = ((xmax - xmin) / mq).half().float(); s = torch.where(s == 0, torch.full_like(s, 2.0 ** -24), s)
    z = torch.clamp(torch.round(-xmin / s), 0, mq)
    Q = s * (torch.clamp(torch.round(X / s) + z, 0, mq) - z)
    return Q.view(r, c)


def tensors(m):
    d = os.path.join(ASSETS, ASSET_DIR[m])
    idx = os.path.join(d, "model.safetensors.index.json")
    files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
    for f in files:
        with safe_open(os.path.join(d, f), "pt") as h:
            for k in h.keys():
                if ".layers." in k and k.endswith("proj.weight") and "mlp.gate.weight" not in k:
                    yield k, h.get_tensor(k)


out = {}
for m in (sys.argv[1:] or list(MODELS)):
    _, F = load_dr(dr_path(m))
    acc = {}
    gen = torch.Generator().manual_seed(0)
    for k, W in tensors(m):
        li = int(k.split(".layers.")[1].split(".")[0]); t = k.split(".")[-2]
        name = [n for n in F if n.startswith(f"{li}|") and n.endswith(t)][0]
        rows = torch.randperm(W.shape[0], generator=gen)[:NROW]
        Wf = W[rows].float(); f = torch.as_tensor(F[name][rows.numpy()]).float()
        for grp in (t, "ALL"):
            a = acc.setdefault(grp, {})
            a["w2"] = a.get("w2", 0.0) + float((Wf ** 2).sum())
            a["fw2"] = a.get("fw2", 0.0) + float((f[:, None] * Wf ** 2).sum())
            for b in (2, 3, 4):
                for g in (128, 64, 32):
                    e = ((Wf - qdq_groups(Wf, b, g)) ** 2).sum(1)
                    a[f"e{b}g{g}"] = a.get(f"e{b}g{g}", 0.0) + float(e.sum())
                    a[f"fe{b}g{g}"] = a.get(f"fe{b}g{g}", 0.0) + float((f * e).sum())
            X = Wf.view(Wf.shape[0], -1, 2, 64)
            rg = X.max(-1)[0] - X.min(-1)[0]
            r = (rg.max(-1)[0] / rg.min(-1)[0].clamp(min=1e-12)).flatten()
            a["r_sum"] = a.get("r_sum", 0.0) + float(r.sum()); a["r_n"] = a.get("r_n", 0) + r.numel()
            a["r_gt15"] = a.get("r_gt15", 0) + int((r > 1.5).sum()); a["r_gt2"] = a.get("r_gt2", 0) + int((r > 2).sum())
            # row kurtosis (outlier-ness within a row)
            z = (Wf - Wf.mean(1, keepdim=True)) / Wf.std(1, keepdim=True)
            a["kurt_sum"] = a.get("kurt_sum", 0.0) + float((z ** 4).mean(1).sum()); a["kurt_n"] = a.get("kurt_n", 0) + Wf.shape[0]
        del W, Wf
    res = {}
    for grp, a in acc.items():
        r = {"mean_r": a["r_sum"] / a["r_n"], "frac_r_gt1.5": a["r_gt15"] / a["r_n"], "frac_r_gt2": a["r_gt2"] / a["r_n"],
             "mean_row_kurtosis": a["kurt_sum"] / a["kurt_n"]}
        for b in (2, 3, 4):
            for pre, den in (("", "w2"), ("f", "fw2")):
                r[f"{pre}relerr_{b}g128"] = a[f"{pre}e{b}g128"] / a[den]
                r[f"{pre}gain_128to64_b{b}"] = float(np.log(a[f"{pre}e{b}g128"] / a[f"{pre}e{b}g64"]))
                r[f"{pre}gain_64to32_b{b}"] = float(np.log(a[f"{pre}e{b}g64"] / a[f"{pre}e{b}g32"]))
                r[f"{pre}gain_bit_b{b}to{b + 1}_g128"] = float(np.log(a[f"{pre}e{b}g128"] / a[f"{pre}e{b + 1}g128"])) if b < 4 else None
        res[grp] = r
    out[m] = res
    A = res["ALL"]
    print(m, {k: round(v, 4) for k, v in A.items() if v is not None})
    del F; gc.collect()
    json.dump(out, open(f"smol_diag_weights_{'_'.join(sys.argv[1:]) or 'all'}.json", "w"), indent=1)
