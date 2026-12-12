"""V17.6 wave-1 E02 + E04 (layer level, package "e24") and E05 (full-model pilot, package "e05").

Quantizer protocol = E01: down_proj input, W{b}A{b} symmetric, activation static per-tensor scale sa (percentile, fit set),
weight per-output-row scale sw; scales fixed during search; dyn = per-token activation absmax (control stratum).
A gauge d is folded as up_proj rows *= d, down_proj cols /= d (function preserving, E00), i.e. Q(x d) Q(W/d)^T.

E02 (I06-I09): does the exact discrete search beat the strongest *matched* control?
  controls: identity, balance, smooth05, smoothT (alpha in 0..1 tuned on the fit loss), wonly257 (exact coordinate search
  on the weight-only objective, AWQ/PiSO-W style), ste / ste_s (STE-Adam on log d, wall time matched to grid257, init
  identity / smoothT); solver: grid17, grid257, grid257_s (init smoothT). Every method also reports the loss with scales
  re-calibrated after folding (recal). Gate: solver >= 5% better than strongest matched control on >= 2 families.
E04 (I16-I19): domain shift. Fit pools web (C4 train), math (GSM8K hash-part 0), code (codeparrot hash-part 0); eval
  iid (C4 validation), math / code hash-part 1 (disjoint). Scales from the equal mixture for every method (matched).
  methods: identity, smoothT_mix (alpha by mean mix loss), smoothT_worst (alpha by worst-domain fit ratio), web257,
  mix257 (mean objective on the mixture), mm257 (minimax: multiplicative weights over domains on the fit ratios, rows
  resampled by weight, warm start). Gate: worst-domain MSE >= 10% lower than strongest control; iid harm <= 2%.
E05 (I21-I23): all down_proj layers W4A4 quantized at once (down-only pilot), NLL per window on iid / math / code (part 1).
  Setting A (calibration = web): identity, smooth05, smoothT, cg_web. Setting B (calibration = web+math+code):
  identity_mix, smoothT_mix, cg_mix, cg_mm. Static and dyn. Gate: >= 0.02 nats/token or >= 10% excess-NLL reduction
  vs matched strongest control on >= 2 families; no > 0.01 loss on primary cells."""
import os, sys, json, time, random, traceback, math
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "..", "shared"))
from cellguard import geometry as G, fold  # noqa: E402
from cellguard import baselines as BL  # noqa: E402
import lmio  # noqa: E402

LO, HI = 0.25, 4.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@torch.no_grad()
def capture(model, windows, layers, per_window, gen, store=torch.float32, to="cpu"):
    buf = {l: [] for l in layers}
    sel, hooks = {}, []
    for l in layers:
        def hk(mod, inp, l=l):
            buf[l].append(inp[0][0][sel["pos"]].detach().to(device=to, dtype=store))
        hooks.append(fold.mlp_of(model, l).down_proj.register_forward_pre_hook(hk))
    dev = next(model.parameters()).device
    try:
        for w in windows:
            ids = w[1]
            sel["pos"] = torch.randperm(len(ids), generator=gen)[:per_window].sort().values.to(dev)
            model(torch.tensor([ids], device=dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {l: torch.cat(v, 0) for l, v in buf.items()}


def grid_of(K, dev):
    return torch.exp(torch.linspace(math.log(LO), math.log(HI), K, device=dev))


def loss_of(X, W, d, sa, sw, L, mode="static"):
    return G.out_loss(X, W, d, sa, sw, L, mode) / X.shape[0]


def recal_loss(X, W, d, L, mode="static"):
    sa2, sw2 = G.scales(X * d[None, :], W / d[None, :], L)
    return G.out_loss(X, W, d, sa2, sw2, L, mode) / X.shape[0]


def smooth_tuned(X, W, sa, sw, L, score=None):
    """alpha in {0, .1, ..., 1} chosen on the fit objective (score(d) -> float; default: loss on X)"""
    score = score or (lambda d: loss_of(X, W, d, sa, sw, L))
    best = None
    for a in [i / 10 for i in range(11)]:
        d = G.smooth_d(X, W, a, LO, HI)
        v = score(d)
        if best is None or v < best[0]:
            best = (v, d, a)
    return best[1], {"alpha": best[2]}


def ste_fit(X, W, sa, sw, L, d0, budget_s, lr=0.02, bs=2048, seed=0):
    """STE-Adam on log d (clip-aware straight-through), minibatch, wall time budget; returns the best full-fit-loss d"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    logd = torch.log(d0.clone()).requires_grad_(True)
    opt = torch.optim.Adam([logd], lr=lr)
    swv = sw

    def q(z, s):
        lim = torch.as_tensor(L * s, dtype=z.dtype, device=z.device)
        zc = torch.maximum(torch.minimum(z, lim), -lim)
        return zc + (torch.round(zc / s) * s - zc).detach()
    t0, steps = time.time(), 0
    best = (loss_of(X, W, d0, sa, sw, L), d0.clone())
    while time.time() - t0 < budget_s:
        idx = torch.randint(0, X.shape[0], (min(bs, X.shape[0]),), generator=g).to(X.device)
        xb = X[idx]
        d = torch.exp(logd)
        out = q(xb * d[None, :], sa) @ q(W / d[None, :], swv).T
        loss = ((xb @ W.T - out) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            logd.clamp_(math.log(LO), math.log(HI))
        steps += 1
        if steps % 50 == 0:
            with torch.no_grad():
                dd = torch.exp(logd.detach())
                v = loss_of(X, W, dd, sa, sw, L)
                if v < best[0]:
                    best = (v, dd.clone())
    with torch.no_grad():
        dd = torch.exp(logd.detach())
        v = loss_of(X, W, dd, sa, sw, L)
        if v < best[0]:
            best = (v, dd.clone())
    return best[1], {"steps": steps, "time_s": round(time.time() - t0, 1)}


def wonly_scan(X, W, sw, L, grid, sweeps):
    """exact coordinate search on the weight-only objective ||XW^T - (Xd) Q(W/d)^T||^2 (activation unquantized)"""
    sa0 = float(X.abs().max()) / (1 << 20)          # |x z|/sa <= 4 * 2^20 < La = 2^26 (exact ints in fp32 up to 2^24)
    return G.coord_scan(X, W, max(sa0, 1e-12), sw, L, grid, sweeps=sweeps, La=1 << 26)


def minimax_scan(pools, W, sa, sw, L, grid, sweeps, n, d0, gen, rounds=4, eta=4.0):
    """multiplicative weights over domains on fit ratios vs identity; each round re-samples n rows by weight and
    warm-starts the exact coordinate search. Returns d with the best worst-domain fit ratio over rounds."""
    names = list(pools)
    ones = torch.ones(W.shape[1], device=W.device)
    base = {k: loss_of(pools[k], W, ones, sa, sw, L) for k in names}
    p = torch.ones(len(names)) / len(names)
    d, best, hist = d0.clone(), None, []
    for r in range(rounds):
        cnt = [max(1, int(round(float(p[i]) * n))) for i in range(len(names))]
        parts = []
        for i, k in enumerate(names):
            P = pools[k]
            idx = torch.randint(0, P.shape[0], (cnt[i],), generator=gen).to(P.device)
            parts.append(P[idx])
        Xm = torch.cat(parts, 0)
        d, _ = G.coord_scan(Xm, W, sa, sw, L, grid, sweeps=sweeps, d0=d)
        rat = torch.tensor([loss_of(pools[k], W, d, sa, sw, L) / base[k] for k in names])
        hist.append({"round": r, "p": [round(float(x), 4) for x in p], "ratios": [round(float(x), 4) for x in rat]})
        if best is None or float(rat.max()) < best[0]:
            best = (float(rat.max()), d.clone())
        p = p * torch.exp(eta * (rat - rat.max()))
        p = p / p.sum()
    return best[1], {"hist": hist}


def mix_of(pools, n, gen):
    k = len(pools)
    parts = []
    for P in pools.values():
        idx = torch.randperm(P.shape[0], generator=gen)[: n // k].to(P.device)
        parts.append(P[idx])
    return torch.cat(parts, 0)


# ------------------------------------------------------------------------------------------------------------ data
def windows(cfg, tok, seed):
    T = cfg["seqlen"]
    nf, ne = cfg["n_fit_windows"], cfg["n_eval_windows"]
    w = {"web": lmio.concat_docs("train", nf, T, tok, seed),
         "iid": lmio.concat_docs("validation", ne, T, tok, seed + 1),
         "math_fit": lmio.gsm8k_windows(nf, T, tok, seed + 2, part=0),
         "math": lmio.gsm8k_windows(ne, T, tok, seed + 3, part=1)}
    cf, src = lmio.code_windows(nf, T, tok, seed + 4, part=0)
    ce, _ = lmio.code_windows(ne, T, tok, seed + 5, part=1)
    w["code_fit"], w["code"] = cf, ce
    assert not ({x[0] for x in w["math_fit"]} & {x[0] for x in w["math"]}), "math fit/eval overlap"
    assert not ({x[0] for x in w["code_fit"]} & {x[0] for x in w["code"]}), "code fit/eval overlap"
    return w, src


# ------------------------------------------------------------------------------------------------------- E02 + E04
def run_e24(cfg, model, tok, meta, out, dev, t0):
    seed = cfg["seed"]
    gen = torch.Generator().manual_seed(seed)
    L_ = model.config.num_hidden_layers
    layers = cfg.get("layers") or sorted(set(int(round(x)) for x in torch.linspace(1, L_ - 1, cfg["n_layers"]).tolist()))
    meta["layers"] = layers
    w, src = windows(cfg, tok, seed)
    meta["data"] = {k: len(v) for k, v in w.items()}; meta["data"]["code_source"] = src
    log("windows", meta["data"])
    fpw, epw = cfg["fit_per_window"], cfg["eval_per_window"]
    S = {k: capture(model, v, layers, fpw if k in ("web", "math_fit", "code_fit") else epw, gen, to=dev)
         for k, v in w.items() if v}
    recs, aux = [], []
    for l in layers:
        W = fold.mlp_of(model, l).down_proj.weight.detach().float().to(dev)
        P = {k: S[k][l].to(dev) for k in S}
        ev = {k: P[k] for k in ("iid", "math", "code") if k in P}
        ones = torch.ones(W.shape[1], device=dev)
        for bits in cfg["bits"]:
            if time.time() - t0 > cfg["time_budget_s"]:
                meta["truncated"] = f"time budget at layer {l} bits {bits}"
                break
            L = (1 << (bits - 1)) - 1
            # ------------------------------------------------ E02: web fit, solver vs matched controls
            X = P["web"][: cfg["n_fit"]].contiguous()
            sa, sw = G.scales(X, W, L)
            ds = {"identity": (ones, {}), "balance": (G.balance_d(X, W), {}), "smooth05": (G.smooth_d(X, W, 0.5), {})}
            ds["smoothT"] = smooth_tuned(X, W, sa, sw, L)
            tg = time.time(); d, st = G.coord_scan(X, W, sa, sw, L, grid_of(257, dev), sweeps=cfg["sweeps"])
            st["time_s"] = round(time.time() - tg, 1); ds["grid257"] = (d, st)
            tb = st["time_s"]
            tg = time.time(); d, st = G.coord_scan(X, W, sa, sw, L, grid_of(17, dev), sweeps=cfg["sweeps"])
            st["time_s"] = round(time.time() - tg, 1); ds["grid17"] = (d, st)
            tg = time.time(); d, st = G.coord_scan(X, W, sa, sw, L, grid_of(257, dev), sweeps=cfg["sweeps"], d0=ds["smoothT"][0])
            st["time_s"] = round(time.time() - tg, 1); ds["grid257_s"] = (d, st)
            tg = time.time(); d, st = wonly_scan(X, W, sw, L, grid_of(257, dev), cfg["sweeps"])
            st["time_s"] = round(time.time() - tg, 1); ds["wonly257"] = (d, st)
            ds["ste"] = ste_fit(X, W, sa, sw, L, ones, max(cfg["ste_min_s"], tb), seed=seed)
            ds["ste_s"] = ste_fit(X, W, sa, sw, L, ds["smoothT"][0], max(cfg["ste_min_s"], tb), seed=seed + 1)
            for mname, (d, st) in ds.items():
                for setn, Xe in [("fit", X)] + list(ev.items()):
                    for mode in ("static", "dyn"):
                        recs.append({"pkg": "E02", "layer": l, "bits": bits, "method": mname, "set": setn, "mode": mode,
                                     "mse": loss_of(Xe, W, d, sa, sw, L, mode),
                                     "mse_recal": recal_loss(Xe, W, d, L, mode) if mode == "static" else None,
                                     "time_s": st.get("time_s", 0), "evals": st.get("evals", st.get("steps", 0)),
                                     "alpha": st.get("alpha")})
            log(f"E02 layer {l} bits {bits} done ({time.time() - t0:.0f}s) grid257 {tb}s")
            # ------------------------------------------------ E04: multi-domain fit
            pools = {"web": P["web"], "math": P["math_fit"], "code": P["code_fit"]}
            Xm = mix_of(pools, cfg["n_fit"], gen)
            sa, sw = G.scales(Xm, W, L)
            base = {k: loss_of(v, W, ones, sa, sw, L) for k, v in pools.items()}
            worst = lambda d: max(loss_of(v, W, d, sa, sw, L) / base[k] for k, v in pools.items())  # noqa: E731
            e4 = {"identity": (ones, {}),
                  "smoothT_mix": smooth_tuned(Xm, W, sa, sw, L),
                  "smoothT_worst": smooth_tuned(Xm, W, sa, sw, L, score=worst)}
            Xw = pools["web"][: cfg["n_fit"]].contiguous()
            e4["web257"] = G.coord_scan(Xw, W, sa, sw, L, grid_of(257, dev), sweeps=cfg["sweeps"])
            e4["mix257"] = G.coord_scan(Xm, W, sa, sw, L, grid_of(257, dev), sweeps=cfg["sweeps"])
            e4["mm257"] = minimax_scan(pools, W, sa, sw, L, grid_of(257, dev), cfg["sweeps"], cfg["n_fit"],
                                       e4["mix257"][0], gen, rounds=cfg["mm_rounds"], eta=cfg["mm_eta"])
            for mname, (d, st) in e4.items():
                for setn, Xe in [("fit_" + k, v) for k, v in pools.items()] + list(ev.items()):
                    for mode in ("static", "dyn"):
                        recs.append({"pkg": "E04", "layer": l, "bits": bits, "method": mname, "set": setn, "mode": mode,
                                     "mse": loss_of(Xe, W, d, sa, sw, L, mode), "alpha": st.get("alpha")})
                if "hist" in st:
                    aux.append({"layer": l, "bits": bits, "method": mname, "hist": st["hist"]})
            log(f"E04 layer {l} bits {bits} done ({time.time() - t0:.0f}s)")
        json.dump(recs, open(os.path.join(out, "e24_records.json"), "w"))
        json.dump(aux, open(os.path.join(out, "e24_aux.json"), "w"))


# ------------------------------------------------------------------------------------------------------------ E05
class DownQ:
    """replaces down_proj forward with Q(x d) Q(W/d)^T (static sa or per-token dyn)"""

    def __init__(self, mod, d, sa, sw, L, mode, R=None, T=None):
        self.mod, self.orig = mod, mod.forward
        W = mod.weight.detach().float()
        self.R, self.T = R, T
        if R is not None:                       # online rotation of the down_proj input (QuaRot/SpinQuant-style)
            W = W @ R
        if T is not None:                       # learned transform (baselines.Transform: lrot / flat / omni)
            W = T.w(W)
        self.d, self.sa, self.L, self.mode = d.to(W), sa, L, mode
        self.Wq = G.qsym(W / self.d[None, :], sw.to(W), L)

    def __call__(self, x):
        xf = x.float() if self.R is None else x.float() @ self.R
        if self.T is not None:
            xf = self.T.x(xf)
        xd = xf * self.d
        if self.mode == "static":
            xq = G.qsym(xd, self.sa, self.L)
        else:
            xq = G.qsym(xd, (xd.abs().amax(-1, keepdim=True) / self.L).clamp_min(1e-8), self.L)
        return (xq @ self.Wq.T).to(x.dtype)

    def install(self):
        self.mod.forward = self

    def remove(self):
        self.mod.forward = self.orig


@torch.no_grad()
def nll_windows(model, wins, chunk=512):
    dev = next(model.parameters()).device
    res = []
    for w in wins:                       # concat_docs -> (h, ids, members); gsm8k/code -> (h, ids)
        ids = w[1]
        x = torch.tensor([ids], device=dev)
        h = model.model(x, use_cache=False).last_hidden_state[0]
        head = model.get_output_embeddings()
        tot = 0.0
        for i in range(0, h.shape[0] - 1, chunk):
            lg = head(h[i:min(i + chunk, h.shape[0] - 1)]).float()
            tot += float(torch.nn.functional.cross_entropy(lg, x[0, i + 1:i + 1 + lg.shape[0]], reduction="sum"))
        res.append(tot / (h.shape[0] - 1))
    return res


def run_e05(cfg, model, tok, meta, out, dev, t0):
    seed = cfg["seed"]
    gen = torch.Generator().manual_seed(seed)
    layers = list(range(model.config.num_hidden_layers))
    meta["layers"] = layers
    w, src = windows(cfg, tok, seed)
    meta["data"] = {k: len(v) for k, v in w.items()}; meta["data"]["code_source"] = src
    log("windows", meta["data"])
    fpw = cfg["fit_per_window"]
    S = {k: capture(model, w[k], layers, fpw, gen, store=torch.float16, to=dev) for k in ("web", "math_fit", "code_fit")
         if w[k]}
    amax_m = {}   # same on the mixture pool: setting B picks its own FP layers (D-176-23)
    amax = {}     # layer -> max |x| of down_proj input (web): massive-activation ranking (D-176-20 pivot)
    plan = {}     # (method, bits) -> layer -> (d, sa, sw)   [bit sweep: W4A4 collapses the model, D-176-14]
    fitlog = []
    Rot = None
    if cfg.get("rot"):
        n_in = fold.mlp_of(model, 0).down_proj.weight.shape[1]
        g = torch.Generator().manual_seed(seed + 77)
        Rot = torch.linalg.qr(torch.randn(n_in, n_in, generator=g))[0].to(dev)     # one shared random rotation
        meta["rot_dim"] = n_in
    for l, bits in [(l, b) for l in layers for b in cfg["bits"]]:
        L = (1 << (bits - 1)) - 1
        W = fold.mlp_of(model, l).down_proj.weight.detach().float().to(dev)
        ones = torch.ones(W.shape[1], device=dev)
        Xw = S["web"][l].to(dev).float()
        pools = {"web": Xw, "math": S["math_fit"][l].to(dev).float(), "code": S["code_fit"][l].to(dev).float()}
        n = Xw.shape[0]
        Xm = mix_of(pools, n, gen)
        amax[l] = max(amax.get(l, 0.0), float(Xw.abs().max()))
        amax_m[l] = float(Xm.abs().max())
        # setting A: calibration = web
        sa, sw = G.scales(Xw, W, L, cfg["pa"], cfg["pw"])
        dT, stT = smooth_tuned(Xw, W, sa, sw, L)
        dg, _ = G.coord_scan(Xw, W, sa, sw, L, grid_of(cfg["grid"], dev), sweeps=cfg["sweeps"])
        for k, d in {"identity": ones, "smooth05": G.smooth_d(Xw, W, 0.5, LO, HI), "smoothT": dT, "cg_web": dg}.items():
            plan.setdefault((k, bits), {})[l] = (d.cpu(), sa, sw.cpu())
        if Rot is not None:                     # E06 strong baseline: random orthogonal rotation, then gauge on top
            Xr, Wr = Xw @ Rot, W @ Rot
            sar, swr = G.scales(Xr, Wr, L, cfg["pa"], cfg["pw"])
            dTr, _ = smooth_tuned(Xr, Wr, sar, swr, L)
            dgr, _ = G.coord_scan(Xr, Wr, sar, swr, L, grid_of(cfg["grid"], dev), sweeps=cfg["sweeps"])
            for k, d in {"rot": ones, "rot_smoothT": dTr, "rot_cg": dgr}.items():
                plan.setdefault((k, bits), {})[l] = (d.cpu(), sar, swr.cpu())
            del Xr, Wr
        if cfg.get("strong"):                   # E06c: learned baselines (+ gauge on top), setting A only
            sc = cfg["strong"]
            with torch.enable_grad():
                Tl, _ = BL.fit_lrot(Xw, W, L, Rot, block=sc.get("block", 256), steps=sc["steps"], seed=seed)
                Tf, _ = BL.fit_flat(Xw, W, L, steps=sc["steps"], seed=seed)
                To, _ = BL.fit_omni(Xw, W, L, dT, steps=sc["steps"], seed=seed)
            for nm, Tt in (("lrot", Tl), ("flat", Tf), ("omni", To)):
                st_, sw_ = BL.scales_of(Tt, Xw, W, L)
                plan.setdefault((nm, bits), {})[l] = (ones.cpu(), st_, sw_.cpu(), Tt)
                if nm != "omni":                # gauge on top of the learned transform, same clipped scales
                    dgt, _ = G.coord_scan(Tt.x(Xw), Tt.w(W), st_, sw_, L, grid_of(cfg["grid"], dev),
                                          sweeps=cfg["sweeps"])
                    plan.setdefault((nm + "_cg", bits), {})[l] = (dgt.cpu(), st_, sw_.cpu(), Tt)
        # setting B: calibration = mixture
        sa, sw = G.scales(Xm, W, L, cfg["pa"], cfg["pw"])
        dT, stTm = smooth_tuned(Xm, W, sa, sw, L)
        dm, _ = G.coord_scan(Xm, W, sa, sw, L, grid_of(cfg["grid"], dev), sweeps=cfg["sweeps"])
        for k, d in {"identity_mix": ones, "smoothT_mix": dT, "cg_mix": dm}.items():      # minimax dropped (E04: no gain)
            plan.setdefault((k, bits), {})[l] = (d.cpu(), sa, sw.cpu())
        fitlog.append({"layer": l, "bits": bits, "alpha_web": stT["alpha"], "alpha_mix": stTm["alpha"],
                       "sa_web": float(G.scales(Xw, W, L, cfg["pa"], cfg["pw"])[0]), "sa_mix": float(sa),
                       "amax_pool": {k: float(v.abs().max()) for k, v in pools.items()},
                       "amax_mix": float(Xm.abs().max()), "n_mix": int(Xm.shape[0])})       # D-176-30 diagnosis
        del pools, Xw, Xm
        if l % 4 == 0:
            log(f"E05 fit layer {l} bits {bits} ({time.time() - t0:.0f}s)")
    fpk = int(cfg.get("fp_k", 0))
    fp_layers = sorted(sorted(amax, key=lambda q: -amax[q])[:fpk])
    meta["fp_layers"] = fp_layers; meta["amax"] = {str(k): v for k, v in amax.items()}
    qlayers = [q for q in layers if q not in fp_layers]
    log("E05 fp_layers", fp_layers)
    fp_m = sorted(sorted(amax_m, key=lambda q: -amax_m[q])[:fpk])
    meta["fp_layers_mix"] = fp_m
    qlayers_m = [q for q in layers if q not in fp_m]
    log("E05 fp_layers_mix", fp_m)
    del S
    torch.cuda.empty_cache() if dev == "cuda" else None
    json.dump(fitlog, open(os.path.join(out, "e05_fit.json"), "w"))
    ev = {k: w[k] for k in ("iid", "math", "code") if w[k]}
    recs = []
    for setn, wins in ev.items():
        for i, v in enumerate(nll_windows(model, wins)):
            recs.append({"method": "fp", "mode": "fp", "set": setn, "win": i, "nll": v})
    for (mname, bits), per in plan.items():
        L = (1 << (bits - 1)) - 1
        for mode in cfg["modes"]:
            if time.time() - t0 > cfg["time_budget_s"]:
                meta["truncated"] = f"time budget at {mname} {mode}"
                break
            hooks = [DownQ(fold.mlp_of(model, l).down_proj, per[l][0].to(dev), per[l][1], per[l][2].to(dev), L, mode,
                           R=Rot if mname.startswith("rot") else None, T=per[l][3] if len(per[l]) > 3 else None)
                     for l in (qlayers_m if mname in ("identity_mix", "smoothT_mix", "cg_mix") else qlayers)]
            for h in hooks:
                h.install()
            try:
                for setn, wins in ev.items():
                    for i, v in enumerate(nll_windows(model, wins)):
                        recs.append({"method": mname, "bits": bits, "mode": mode, "set": setn, "win": i, "nll": v})
            finally:
                for h in hooks:
                    h.remove()
            log(f"E05 {mname} W{bits}A{bits} {mode} done ({time.time() - t0:.0f}s)")
            json.dump(recs, open(os.path.join(out, "e05_records.json"), "w"))
    json.dump(recs, open(os.path.join(out, "e05_records.json"), "w"))


def run(cfg):
    t0 = time.time()
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", os.cpu_count() or 4))
    meta = {"cfg": cfg, "env": lmio.env_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    dev = "cuda" if (cfg.get("device") == "cuda" and torch.cuda.is_available()) else "cpu"
    model, tok, prov = lmio.load_model(cfg["model"], dtype="float32", device=dev)
    meta["model"] = prov
    try:
        if cfg["package"] == "eall":
            from cellguard.eall import run_eall
            run_eall(cfg, model, tok, meta, out, dev, t0)
        elif cfg["package"] == "e10":
            from cellguard.e10 import run_e10
            run_e10(cfg, model, tok, meta, out, dev, t0)
        else:
            {"e24": run_e24, "e05": run_e05}[cfg["package"]](cfg, model, tok, meta, out, dev, t0)
    finally:
        meta["elapsed_s"] = round(time.time() - t0, 1)
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)
    log("DONE", meta["elapsed_s"])


DEFAULT = {"package": "e24", "seqlen": 2048, "n_layers": 8, "n_fit_windows": 16, "fit_per_window": 512,
           "n_eval_windows": 8, "eval_per_window": 512, "bits": [4, 3], "n_fit": 8192, "sweeps": 2, "grid": 257,
           "mm_rounds": 4, "mm_eta": 4.0, "ste_min_s": 5.0, "pa": 0.985, "pw": 0.98, "modes": ["static", "dyn"], "time_budget_s": 9 * 3600}

if __name__ == "__main__":
    cfg = dict(DEFAULT)
    cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        print("CELLGUARD_JOB_FAILED", flush=True)
        sys.exit(2)
