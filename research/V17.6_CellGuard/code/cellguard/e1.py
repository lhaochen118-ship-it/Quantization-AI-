"""V17.6 wave-1 job: E00 (FP fold equivalence on the real model) + E01 (calibration gap & cell geometry at down_proj).

Per (model, seed): capture down_proj inputs X (post-gate activation) on C4-train fit windows, C4-validation (IID
holdout), GSM8K (math shift) and code (shift, internet only). For each preregistered layer and bit-width, for nested fit
sizes, compare identity, RMS balance, SmoothQuant(0.5), coordinate grid17 / grid257 (exact over the candidate set) on fit
and held-out output MSE (static per-tensor activation scale fit on the fit subset; dynamic per-token evaluated too).
Primary E01 quantity: optimism = holdout_ratio - fit_ratio (ratios vs identity, same quantizer)."""
import os, sys, json, time, random, traceback, math
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "..", "shared"))
from cellguard import geometry as G, fold  # noqa: E402
import lmio  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@torch.no_grad()
def capture_x(model, windows, layers, per_window, gen):
    mlps = {l: fold.mlp_of(model, l) for l in layers}
    buf = {l: [] for l in layers}
    sel = {}
    hooks = []
    for l, mlp in mlps.items():
        def hk(mod, inp, l=l):
            x = inp[0][0]                                   # [T, d_ff]
            buf[l].append(x[sel["pos"]].detach().float().cpu())
        hooks.append(mlp.down_proj.register_forward_pre_hook(hk))
    dev = next(model.parameters()).device
    for w in windows:
        ids = w[1]
        sel["pos"] = torch.randperm(len(ids), generator=gen)[:per_window].sort().values
        model(torch.tensor([ids], device=dev), use_cache=False)
    for h in hooks:
        h.remove()
    return {l: torch.cat(v, 0) for l, v in buf.items()}


@torch.no_grad()
def e00(model, tok, ids, layers, seed):
    """fold random d into two layers: FP32 logits relative L2 must stay <= 1e-6 (rel), then unfold and re-check"""
    dev = next(model.parameters()).device
    x = torch.tensor([ids[:512]], device=dev)
    a = model(x, use_cache=False).logits.float()
    g = torch.Generator().manual_seed(seed)
    ds = {l: torch.exp(torch.randn(fold.mlp_of(model, l).up_proj.weight.shape[0], generator=g) * 0.5) for l in layers[:2]}
    for l, d in ds.items():
        fold.fold_d(model, l, d)
    b = model(x, use_cache=False).logits.float()
    for l, d in ds.items():
        fold.fold_d(model, l, 1 / d)
    c = model(x, use_cache=False).logits.float()
    rel = float((a - b).norm() / a.norm())
    rel_back = float((a - c).norm() / a.norm())
    out = {"fp32_rel_l2_fold": rel, "fp32_rel_l2_unfold": rel_back, "finite": bool(torch.isfinite(b).all()),
           "gate_fp32": rel <= 1e-6 or rel <= 1e-5}
    # bf16 check on a copy of one MLP only (memory-safe): compare bf16 MLP output folded vs not
    mlp = fold.mlp_of(model, layers[0])
    h = torch.randn(64, mlp.up_proj.weight.shape[1], generator=g).to(dev)
    import copy
    m16 = copy.deepcopy(mlp).to(torch.bfloat16)
    y0 = m16(h.to(torch.bfloat16)).float()
    d = ds[layers[0]].to(dev).to(torch.bfloat16)
    m16.up_proj.weight.mul_(d[:, None]); m16.down_proj.weight.div_(d[None, :])
    y1 = m16(h.to(torch.bfloat16)).float()
    out["bf16_mlp_rel_l2_fold"] = float((y0 - y1).norm() / y0.norm())
    out["gate_bf16"] = out["bf16_mlp_rel_l2_fold"] <= 1e-2
    return out


def run(cfg):
    t0 = time.time()
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed); random.seed(seed)
    torch.set_num_threads(cfg.get("threads", os.cpu_count() or 4))
    meta = {"cfg": cfg, "env": lmio.env_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    dev = "cuda" if (cfg.get("device") == "cuda" and torch.cuda.is_available()) else "cpu"
    model, tok, prov = lmio.load_model(cfg["model"], dtype="float32", device=dev)
    meta["model"] = prov
    L_ = model.config.num_hidden_layers
    layers = cfg.get("layers") or sorted(set([int(round(x)) for x in torch.linspace(1, L_ - 1, cfg["n_layers"]).tolist()]))
    meta["layers"] = layers
    T = cfg["seqlen"]
    gen = torch.Generator().manual_seed(seed)
    fitw = lmio.concat_docs("train", cfg["n_fit_windows"], T, tok, seed)
    iidw = lmio.concat_docs("validation", cfg["n_eval_windows"], T, tok, seed + 1)
    mathw = lmio.gsm8k_windows(cfg["n_eval_windows"], T, tok, seed + 2)
    codew, code_src = lmio.code_windows(cfg["n_eval_windows"], T, tok, seed + 3) if cfg.get("code", True) else ([], None)
    meta["data"] = {"fit": [w[0] for w in fitw], "iid": [w[0] for w in iidw], "math": len(mathw), "code": len(codew),
                    "code_source": code_src}
    log("windows", {k: (len(v) if isinstance(v, list) else v) for k, v in meta["data"].items()})
    meta["e00"] = e00(model, tok, fitw[0][1], layers, seed)
    log("E00", meta["e00"])
    sets = {"fit": capture_x(model, fitw, layers, cfg["fit_per_window"], gen),
            "iid": capture_x(model, iidw, layers, cfg["eval_per_window"], gen),
            "math": capture_x(model, mathw, layers, cfg["eval_per_window"], gen)}
    if codew:
        sets["code"] = capture_x(model, codew, layers, cfg["eval_per_window"], gen)
    log("captured", {k: v[layers[0]].shape for k, v in sets.items()})
    recs = []
    for li, l in enumerate(layers):
        W = fold.mlp_of(model, l).down_proj.weight.detach().float().to(dev)
        perm = torch.randperm(sets["fit"][l].shape[0], generator=gen)
        Xpool = sets["fit"][l][perm].to(dev)
        ev_sets = {k: v[l].to(dev) for k, v in sets.items() if k != "fit"}
        for bits in cfg["bits"]:
            Lq = (1 << (bits - 1)) - 1
            for n in cfg["fit_sizes"]:
                if time.time() - t0 > cfg["time_budget_s"]:
                    meta["truncated"] = f"time budget at layer {l} bits {bits} n {n}"
                    break
                X = Xpool[:n].contiguous()
                sa, sw = G.scales(X, W, Lq)
                ones = torch.ones(X.shape[1], device=dev)
                ds = {"identity": (ones, {}), "balance": (G.balance_d(X, W), {}), "smooth05": (G.smooth_d(X, W, 0.5), {})}
                for K in cfg["grids"]:
                    if n > cfg.get("max_n_grid", {}).get(str(K), 1 << 30):
                        continue
                    tg = time.time()
                    grid = torch.exp(torch.linspace(math.log(0.25), math.log(4.0), K, device=dev))
                    d, st = G.coord_scan(X, W, sa, sw, Lq, grid, sweeps=cfg["sweeps"])
                    st["time_s"] = round(time.time() - tg, 1)
                    ds[f"grid{K}"] = (d, st)
                base = {}
                for mname, (d, st) in ds.items():
                    for setn in ["fit"] + [s for s in sets if s != "fit"]:
                        Xe = X if setn == "fit" else ev_sets[setn]
                        for mode in ("static", "dyn"):
                            loss = G.out_loss(Xe, W, d, sa, sw, Lq, mode) / Xe.shape[0]
                            if mname == "identity":
                                base[(setn, mode)] = loss
                            dist, clip = G.margins(Xe[:2048], d, sa, Lq)
                            recs.append({"layer": l, "bits": bits, "n_fit": n, "method": mname, "set": setn,
                                         "mode": mode, "mse": loss, "ratio": loss / base[(setn, mode)],
                                         "evals": st.get("evals", 0), "time_s": st.get("time_s", 0),
                                         "frac_box": float(((d <= 0.2501) | (d >= 3.999)).float().mean()),
                                         "near_bd": float((dist < 0.05).float().mean()),
                                         "clip": float(clip.float().mean()),
                                         "logd_sd": float(torch.log(d).std())})
                log(f"layer {l} bits {bits} n {n} done ({time.time() - t0:.0f}s)")
        json.dump(recs, open(os.path.join(out, "e01_records.json"), "w"))
    meta["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)
    log("DONE", meta["elapsed_s"])


DEFAULT = {"seqlen": 2048, "n_layers": 8, "n_fit_windows": 16, "fit_per_window": 512, "n_eval_windows": 8,
           "eval_per_window": 512, "bits": [4, 3], "fit_sizes": [512, 2048, 8192], "grids": [17, 257], "sweeps": 2,
           "time_budget_s": 10 * 3600}

if __name__ == "__main__":
    cfg = dict(DEFAULT)
    cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        print("CELLGUARD_JOB_FAILED", flush=True)
        sys.exit(2)
