"""E07-all (package "eall", D-176-28): quantize EVERY linear of every decoder layer (W/A static per-tensor activation,
per-row weight, symmetric), not only down_proj. Linears that share an input share one transform:
    attn_in = q/k/v_proj   o = o_proj   mlp_in = gate/up_proj   down = down_proj
For each group the transform is fitted on that group's own captured input (web calibration) against the row-concat of
the group's weights. Methods (all on the same quantizer, same FP-layer rule):
    identity, smoothT, cg (gauge alone), rot (shared random rotation per input width), rot_cg,
    and with cfg["strong"]: lrot, lrot_cg, flat, flat_cg, omni   (cellguard/baselines.py)
FP-layer rule (pre-registered k=1, D-176-22): only the down_proj of the fp_k layers with the largest |x| stays FP.
The gauge d on attn_in / mlp_in is foldable into the preceding RMSNorm weight; on o / down it is an online scale
(like rotation, it is applied online here for every method)."""
import json
import os
import time

import torch

from cellguard import baselines as BL
from cellguard import geometry as G
from cellguard.e2 import HI, LO, grid_of, log, nll_windows, smooth_tuned, windows

GROUPS = {"attn_in": ("self_attn", ("q_proj", "k_proj", "v_proj")), "o": ("self_attn", ("o_proj",)),
          "mlp_in": ("mlp", ("gate_proj", "up_proj")), "down": ("mlp", ("down_proj",))}


def mods(model, l, g):
    parent, names = GROUPS[g]
    p = getattr(model.model.layers[l], parent)
    return [getattr(p, n) for n in names]


class QLin:
    """forward replacement: y = Q((x T) d) Q((W T^-T) / d)^T + b, static per-tensor sa or per-token dyn"""

    def __init__(self, mod, d, sa, sw, L, R=None, T=None):
        self.mod, self.orig = mod, mod.forward
        W = mod.weight.detach().float()
        if R is not None:
            W = W @ R
        if T is not None:
            W = T.w(W)
        self.R, self.T, self.d, self.sa, self.L = R, T, d.to(W), sa, L
        self.Wq = G.qsym(W / self.d[None, :], sw.to(W), L)
        self.b = None if mod.bias is None else mod.bias.detach().float()

    def __call__(self, x):
        xf = x.float()
        if self.R is not None:
            xf = xf @ self.R
        if self.T is not None:
            xf = self.T.x(xf)
        y = G.qsym(xf * self.d, self.sa, self.L) @ self.Wq.T
        if self.b is not None:
            y = y + self.b
        return y.to(x.dtype)

    def install(self):
        self.mod.forward = self

    def remove(self):
        self.mod.forward = self.orig


@torch.no_grad()
def capture_all(model, wins, layers, per_window, gen, dev):
    buf = {(l, g): [] for l in layers for g in GROUPS}
    sel, hooks = {}, []
    for l in layers:
        for g in GROUPS:
            def hk(mod, inp, key=(l, g)):
                buf[key].append(inp[0][0][sel["pos"]].detach().to(dtype=torch.float16))
            hooks.append(mods(model, l, g)[0].register_forward_pre_hook(hk))
    try:
        for w in wins:
            ids = w[1]
            sel["pos"] = torch.randperm(len(ids), generator=gen)[:per_window].sort().values.to(dev)
            model(torch.tensor([ids], device=dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v, 0) for k, v in buf.items()}


def run_eall(cfg, model, tok, meta, out, dev, t0):
    w, src = windows(cfg, tok, cfg["seed"])
    meta["data"] = {k: len(v) for k, v in w.items()}
    plan = fit_all(cfg, model, w["web"], meta, out, dev, t0, methods=set(cfg["methods"]) if cfg.get("methods") else None)
    evaluate(cfg, model, w, plan, meta, out, t0)


def install_all(model, per, L):
    hooks = []
    for (l, g), (d, sa, sw, R, T) in per.items():
        rows = 0
        for m in mods(model, l, g):
            n_out = m.weight.shape[0]
            hooks.append(QLin(m, d, sa, sw[rows:rows + n_out], L, R=R, T=T))
            rows += n_out
    for h in hooks:
        h.install()
    return hooks


def fit_all(cfg, model, web, meta, out, dev, t0, methods=None):
    """returns plan[(method, bits)][(layer, group)] = (d, sa, sw, R|None, T|None); methods=None -> all"""
    seed = cfg["seed"]
    gen = torch.Generator().manual_seed(seed)
    layers = list(range(model.config.num_hidden_layers))
    S = capture_all(model, web, layers, cfg["fit_per_window"], gen, dev)
    amax = {l: float(S[(l, "down")].float().abs().max()) for l in layers}
    fp_layers = sorted(sorted(amax, key=lambda q: -amax[q])[:int(cfg.get("fp_k", 1))])
    meta["fp_layers"], meta["amax_down"] = fp_layers, {str(k): v for k, v in amax.items()}
    log("EALL fp_layers (down only)", fp_layers)
    rots = {}

    def rot_for(n):
        if n not in rots:
            g = torch.Generator().manual_seed(seed + 77 + n)
            rots[n] = torch.linalg.qr(torch.randn(n, n, generator=g))[0].to(dev)
        return rots[n]

    plan, fitlog = {}, []          # (method, bits) -> (l, g) -> (d, sa, sw, R|None, T|None)
    sc = cfg.get("strong")
    for bits in cfg["bits"]:
        L = (1 << (bits - 1)) - 1
        for l in layers:
            for g in GROUPS:
                if g == "down" and l in fp_layers:
                    continue
                X = S[(l, g)].float()
                W = torch.cat([m.weight.detach().float() for m in mods(model, l, g)], 0)
                ones = torch.ones(W.shape[1], device=dev)
                sa, sw = G.scales(X, W, L, 1.0, 1.0)
                dT, stT = smooth_tuned(X, W, sa, sw, L)
                dg, _ = G.coord_scan(X, W, sa, sw, L, grid_of(cfg["grid"], dev), sweeps=cfg["sweeps"])
                put = lambda k, *v: plan.setdefault((k, bits), {}).__setitem__((l, g), v)  # noqa: E731
                put("identity", ones, sa, sw, None, None)
                put("smoothT", dT, sa, sw, None, None)
                put("cg", dg, sa, sw, None, None)
                R = rot_for(W.shape[1])
                Xr, Wr = X @ R, W @ R
                sar, swr = G.scales(Xr, Wr, L, 1.0, 1.0)
                dgr, _ = G.coord_scan(Xr, Wr, sar, swr, L, grid_of(cfg["grid"], dev), sweeps=cfg["sweeps"])
                put("rot", ones, sar, swr, R, None)
                put("rot_cg", dgr, sar, swr, R, None)
                del Xr, Wr
                if sc:
                    with torch.enable_grad():
                        Tl, _ = BL.fit_lrot(X, W, L, R, block=sc.get("block", 256), steps=sc["steps"], seed=seed)
                        Tf, _ = BL.fit_flat(X, W, L, steps=sc["steps"], seed=seed)
                        To, _ = BL.fit_omni(X, W, L, dT, steps=sc["steps"], seed=seed)
                    for nm, Tt in (("lrot", Tl), ("flat", Tf), ("omni", To)):
                        st_, sw_ = BL.scales_of(Tt, X, W, L)
                        put(nm, ones, st_, sw_, None, Tt)
                        if nm != "omni":
                            dgt, _ = G.coord_scan(Tt.x(X), Tt.w(W), st_, sw_, L, grid_of(cfg["grid"], dev),
                                                  sweeps=cfg["sweeps"])
                            put(nm + "_cg", dgt, st_, sw_, None, Tt)
                fitlog.append({"layer": l, "group": g, "bits": bits, "alpha": stT["alpha"]})
            if l % 4 == 0:
                log(f"EALL fit W{bits} layer {l} ({time.time() - t0:.0f}s)")
    del S
    json.dump(fitlog, open(os.path.join(out, "eall_fit.json"), "w"))
    if methods is not None:
        plan = {k: v for k, v in plan.items() if k[0] in methods}
    return plan


def evaluate(cfg, model, w, plan, meta, out, t0):
    ev = {k: w[k] for k in ("iid", "math", "code") if w[k]}
    recs = []
    for setn, wins in ev.items():
        for i, v in enumerate(nll_windows(model, wins)):
            recs.append({"method": "fp", "mode": "fp", "set": setn, "win": i, "nll": v})
    for (mname, bits), per in plan.items():
        if time.time() - t0 > cfg["time_budget_s"]:
            meta["truncated"] = f"time budget at {mname} W{bits}"
            break
        hooks = install_all(model, per, (1 << (bits - 1)) - 1)
        try:
            for setn, wins in ev.items():
                for i, v in enumerate(nll_windows(model, wins)):
                    recs.append({"method": mname, "bits": bits, "mode": "static", "set": setn, "win": i, "nll": v})
        finally:
            for h in hooks:
                h.remove()
        log(f"EALL {mname} W{bits}A{bits} done ({time.time() - t0:.0f}s)")
        json.dump(recs, open(os.path.join(out, "e05_records.json"), "w"))
    json.dump(recs, open(os.path.join(out, "e05_records.json"), "w"))
