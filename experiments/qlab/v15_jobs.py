# v15_jobs.py — V15 job types (Master Plan V10.0). Inlined after jobs.py by build_jobs.py: uses qlab + jobs globals.
#   kdiag (E04): Kronecker/log-additive structure of the element Fisher s_rc = sum_t g_tr^2 x_tc^2, K-FAC plug-in error,
#                token-0 (attention sink) share of the k/v gradient energy, on sampled layers of a GPU-sized model.
#   kvq   (E11): K-only / V-only cache quantizers x {2,3} bit; dNLL by position plus the candidate predictors
#                (key MSE, score-error sd / p99.9 / emax, attention TV and KL, output error) for the ranking test H-C1.
import itertools


# ------------------------------------------------------------------------------------------------------------
# kdiag (E04)
# ------------------------------------------------------------------------------------------------------------
def _kd_rtn(w, b, gsz=128):
    m, n = w.shape
    gsz = gsz if n % gsz == 0 else n
    wg = w.reshape(m, n // gsz, gsz)
    mx = wg.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    q = 2 ** (b - 1) - 1
    sc = mx / q
    return ((wg / sc).round().clamp(-q - 1, q) * sc).reshape(m, n)


def job_kdiag(cfg):
    """cfg["runs"] = [[seqlen, nseq, seed], ...] run sequentially on ONE loaded model (V15: no concurrent copies)"""
    model, tok = load_model(cfg["model"], dtype={"fp32": torch.float32, "bf16": torch.bfloat16}.get(cfg.get("dtype")))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    runs = cfg.get("runs") or [[int(cfg.get("seqlen", 512)), int(cfg.get("nseq", 16)), int(cfg.get("seed", 0))]]
    for L, nseq, seed in runs:
        _kdiag_run(cfg, model, tok, int(L), int(nseq), int(seed))
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    finish({"job": "kdiag", "cfg": cfg})


def _kdiag_run(cfg, model, tok, L, nseq, seed):
    dev = DEV
    set_seed(seed)
    src = cfg.get("data", "c4")
    seqs = calib_c4(tok, nseq, L, seed=seed) if src == "c4" else eval_windows_wikitext(tok, L)[:nseq]
    layers = decoder_layers(model)
    nl = len(layers)
    sel = cfg.get("layers") or sorted({0, nl // 4, nl // 2, (3 * nl) // 4, nl - 1})
    lins = {}
    for li in sel:
        for n, m in layers[li].named_modules():
            if isinstance(m, torch.nn.Linear):
                lins[f"{li}|{n}"] = m
    acc, X, tokst, hooks = {}, {}, {k: [] for k in lins}, []

    def fwd(name):
        def h(m, inp, out):
            X[name] = inp[0].detach()
            out.register_hook(lambda gr, name=name: bwd(name, gr))
        return h

    def bwd(name, gr):
        x = X.pop(name).float()
        x = x.reshape(-1, x.shape[-1]); gg = gr.float().reshape(-1, gr.shape[-1])
        s = (gg ** 2).T @ (x ** 2)
        f, a, T = (gg ** 2).sum(0), (x ** 2).sum(0), x.shape[0]
        if name not in acc:
            acc[name] = [s, f, a, T]
        else:
            acc[name][0] += s; acc[name][1] += f; acc[name][2] += a; acc[name][3] += T
        ge, xe = (gg ** 2).sum(-1), (x ** 2).sum(-1)
        tokst[name].append((float(torch.corrcoef(torch.stack([ge.clamp_min(1e-30).log(), xe.clamp_min(1e-30).log()]))[0, 1]),
                            float((ge.sum() * xe.sum() / len(ge)) / (ge * xe).sum()),
                            float(xe[0] / xe.sum()), float(ge[0] / ge.sum())))

    for k, m in lins.items():
        hooks.append(m.register_forward_hook(fwd(k)))
    emb = model.get_input_embeddings()
    t0 = time.time()
    for i, s in enumerate(seqs):
        x = s.view(1, -1).to(dev)
        e = emb(x).detach().requires_grad_(True)
        out = model(inputs_embeds=e, labels=x)
        out.loss.backward()
        if i % 4 == 0:
            log(f"kdiag seq {i}/{len(seqs)} loss {out.loss.item():.3f} t={time.time() - t0:.0f}s")
    for h in hooks:
        h.remove()
    res = {}
    for name, (s, f, a, T) in acc.items():
        sep = torch.outer(f, a) / T
        ls, lsep = torch.log(s + 1e-30), torch.log(sep + 1e-30)
        mu = ls.mean(); al = ls.mean(1, keepdim=True) - mu; be = ls.mean(0, keepdim=True) - mu
        den = ((ls - mu) ** 2).sum()
        r2_add = 1 - ((ls - (mu + al + be)) ** 2).sum() / den
        r2_kfac = 1 - ((ls - lsep - (ls - lsep).mean()) ** 2).sum() / den
        W = lins[name].weight.detach().float()
        E = (_kd_rtn(W, 3) - W) ** 2
        d_exact, d_sep = float((s * E).sum()), float((sep * E).sum())
        k = max(1, int(0.12 * s.numel()))
        top_e = torch.topk(s.flatten(), k).indices
        top_s = torch.topk(sep.flatten(), k).indices
        inter = torch.isin(top_e, top_s).sum().item()
        ts = tokst[name]
        res[name] = {"type": name.split(".")[-1], "layer": int(name.split("|")[0]),
                     "r2_additive_log": float(r2_add), "r2_kfac_log": float(r2_kfac),
                     "var_log_row": float(al.var()), "var_log_col": float(be.var()), "var_log_total": float(ls.var()),
                     "damage_ratio_sep_over_exact": d_sep / max(d_exact, 1e-30),
                     "top12_jaccard": inter / (2 * k - inter),
                     "tok_corr_log_g_x": float(np.median([t[0] for t in ts])),
                     "plugin_over_exact": float(np.median([t[1] for t in ts])),
                     "share_x_tok0": float(np.median([t[2] for t in ts])),
                     "share_g_tok0": float(np.median([t[3] for t in ts]))}
        del s, sep, ls, lsep
    acc.clear()
    by_type = {}
    for v in res.values():
        by_type.setdefault(v["type"], []).append(v)
    summ = {t: {key: float(np.median([v[key] for v in vs])) for key in vs[0] if key not in ("type", "layer")}
            for t, vs in by_type.items()}
    dump_json(f"kdiag_L{L}_s{seed}.json", {"seed": seed, "model": cfg["model"], "seqlen": L, "nseq": len(seqs), "data": src, "layers": sel,
                             "per_matrix": res, "by_type": summ, "secs": time.time() - t0})
    for t, v in summ.items():
        log(f"RESULT kdiag L{L} s{seed} {t}: r2_add={v['r2_additive_log']:.3f} r2_kfac={v['r2_kfac_log']:.3f} "
            f"dmg={v['damage_ratio_sep_over_exact']:.2f} var_row={v['var_log_row']:.2f} var_col={v['var_log_col']:.2f} "
            f"g_tok0={v['share_g_tok0']:.3f}")


# ------------------------------------------------------------------------------------------------------------
# kvq (E11)
# ------------------------------------------------------------------------------------------------------------
KVQ = {"k": "fp", "v": "fp", "bits": 2, "B": 128, "alpha": 0.0, "stats": None, "collect": False, "HQ": {},
       "stat_layers": (), "seed": 0}
_HAD = {}


def _kvq_had(d, dev, signed, seed):
    key = (d, str(dev), signed, seed)
    if key not in _HAD:
        H = torch.ones(1, 1, dtype=torch.float64)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        assert H.shape[0] == d, "Hadamard needs a power-of-two head dim"
        H = H / math.sqrt(d)
        if signed:
            g = torch.Generator().manual_seed(1234 + seed)
            H = H * (torch.randint(0, 2, (d,), generator=g).double() * 2 - 1)[None, :]
        _HAD[key] = H.float().to(dev)
    return _HAD[key]


def _kvq_rows(x, bits, shrink=1.0):
    mx, mn = x.amax(-1, keepdim=True), x.amin(-1, keepdim=True)
    c, r = (mx + mn) / 2, (mx - mn) / 2 * shrink
    mx, mn = c + r, c - r
    mq = 2 ** bits - 1
    s = ((mx - mn) / mq).clamp_min(1e-8)
    z = torch.round(-mn / s)
    return (torch.clamp(torch.round(x / s) + z, 0, mq) - z) * s, s, z, mq


def _kvq_chanqm(kb, layer, bits):
    """per-channel grid + GPTQ-style error feedback across channels in the query metric H = E[q q^T]"""
    kt = kb.transpose(-1, -2)
    _, s, z, mq = _kvq_rows(kt, bits)
    q = torch.empty_like(kb)
    Hm = KVQ["HQ"][layer]
    Hn = kb.shape[1]; d = kb.shape[-1]
    for h in range(Hn):
        Hh = Hm[h].double()
        Hh = Hh + 0.01 * Hh.diag().mean() * torch.eye(d, dtype=torch.float64, device=Hh.device)
        Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hh)), upper=True).float()
        W = kb[:, h].clone()
        sh, zh = s[:, h].transpose(-1, -2), z[:, h].transpose(-1, -2)
        for c in range(d):
            w = W[..., c]
            qc = (torch.clamp(torch.round(w / sh[..., c]) + zh[..., c], 0, mq) - zh[..., c]) * sh[..., c]
            err = (w - qc) / Hinv[c, c]
            W[..., c + 1:] -= err.unsqueeze(-1) * Hinv[c, c + 1:]
            q[:, h, :, :, c] = qc
    return q


def _kvq_vns(v, bits, alpha, B):
    """V10-PROPOSAL TV-NS writer: z_t = v_t + alpha u_{t-1}, per-token grid on z_t, u reset at block boundaries"""
    out = torch.empty_like(v)
    u = torch.zeros_like(v[:, :, 0])
    for t in range(v.shape[2]):
        if t % B == 0:
            u = torch.zeros_like(u)
        zt = v[:, :, t] + alpha * u
        q = _kvq_rows(zt, bits)[0]
        u = zt - q
        out[:, :, t] = q
    return out


def kvq_quant(x, method, bits, layer):
    """x: [b, H, T, d] float (post-RoPE keys or values). Blocks of B tokens; a trailing partial block stays FP."""
    if method == "fp":
        return x
    B = KVQ["B"]
    b, H, T, d = x.shape
    if method.startswith("vns"):
        return _kvq_vns(x, bits, float(method[3:]), B)
    nb = T // B
    if nb == 0:
        return x
    out = x.clone()
    xb = x[:, :, :nb * B].reshape(b, H, nb, B, d)
    if method == "tok":
        q = _kvq_rows(xb, bits)[0]
    elif method in ("chan", "chanclip0.9", "chanclip0.8"):
        sh = 1.0 if method == "chan" else float(method[8:])
        q = _kvq_rows(xb.transpose(-1, -2), bits, sh)[0].transpose(-1, -2)
    elif method == "chanqm":
        q = _kvq_chanqm(xb, layer, bits)
    elif method in ("had_tok", "turbo"):
        Hd = _kvq_had(d, x.device, method == "turbo", KVQ["seed"])
        r = xb @ Hd
        if method == "turbo":                    # rotation + scalar grid with the MSE-best clip of {1, .9, .8}
            best = None
            for sh in (1.0, 0.9, 0.8):
                qq = _kvq_rows(r, bits, sh)[0]
                e = (qq - r).pow(2).sum(-1, keepdim=True)
                best = (qq, e) if best is None else (torch.where(e < best[1], qq, best[0]), torch.minimum(e, best[1]))
            qr = best[0]
        else:
            qr = _kvq_rows(r, bits)[0]
        q = qr @ Hd.T
    elif method in ("sd", "sdc"):
        q = kv_quant(xb.reshape(b, H, nb * B, d), method, bits, B, 0).reshape(b, H, nb, B, d)
    else:
        raise ValueError(method)
    out[:, :, :nb * B] = q.reshape(b, H, nb * B, d)
    return out


def kvq_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li = module.layer_idx
    bq, Hq, T, d = query.shape
    Hkv = key.shape[1]
    rep = Hq // Hkv
    scaling = scaling or d ** -0.5
    q = query.float()
    if KVQ["collect"]:
        qf = q.reshape(bq, Hkv, rep, T, d)
        KVQ["HQ"][li] = KVQ["HQ"].get(li, 0) + torch.einsum("bhrtd,bhrte->hde", qf, qf)
    kq = kvq_quant(key.float(), KVQ["k"], KVQ["bits"], li)
    vq = kvq_quant(value.float(), KVQ["v"], KVQ["bits"], li)
    K, V = kq.repeat_interleave(rep, 1), vq.repeat_interleave(rep, 1)
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    sc = torch.matmul(q, K.transpose(-1, -2)) * scaling
    P = torch.softmax(sc.masked_fill(~causal, float("-inf")), -1)
    o = torch.matmul(P, V)
    if KVQ["stats"] is not None and li in KVQ["stat_layers"]:
        Kf, Vf = key.float().repeat_interleave(rep, 1), value.float().repeat_interleave(rep, 1)
        sf = torch.matmul(q, Kf.transpose(-1, -2)) * scaling
        Pf = torch.softmax(sf.masked_fill(~causal, float("-inf")), -1)
        of = torch.matmul(Pf, Vf)
        rel = (o - of).norm(dim=-1) / of.norm(dim=-1).clamp_min(1e-6)
        kl = (Pf * (torch.log(Pf.clamp_min(1e-30)) - torch.log(P.clamp_min(1e-30)))).sum(-1)
        tv = 0.5 * (Pf - P).abs().sum(-1)
        rec = {"layer": li, "k_mse": float((kq - key.float()).pow(2).mean() / key.float().pow(2).mean()),
               "v_mse": float((vq - value.float()).pow(2).mean() / value.float().pow(2).mean())}
        if KVQ["k"] != "fp":
            E = (sc - sf).masked_fill(~causal, float("nan"))
            Ev = E[~torch.isnan(E)]
            if Ev.numel() > 8_000_000:
                Ev = Ev[torch.randint(0, Ev.numel(), (8_000_000,), device=Ev.device)]
            rec.update(sd=float(Ev.std()), p999=float(Ev.quantile(0.999)), emax_all=float(Ev.max()))
        for a, bb in ((0, 128), (128, 512), (512, 1024), (1024, T)):
            if a >= T:
                continue
            rec[f"rel_{a}"] = float(rel[..., a:bb].median()); rec[f"tv_{a}"] = float(tv[..., a:bb].mean())
            rec[f"kl_{a}"] = float(kl[..., a:bb].mean())
            if KVQ["k"] != "fp":
                rec[f"emax_{a}"] = float(E[..., a:bb, :].nan_to_num(-1e9).amax(-1).median())
        rec["tv"] = float(tv.mean()); rec["kl"] = float(kl.mean()); rec["rel"] = float(rel.median())
        KVQ["stats"].append(rec)
    return o.transpose(1, 2).contiguous().to(query.dtype), None


def job_kvq(cfg):
    from transformers import AttentionInterface
    try:
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import sdpa_mask
        AttentionMaskInterface.register("v15kv", sdpa_mask)
    except Exception as e:                       # older transformers: the mask interface is not needed
        log(f"mask interface not registered: {e!r}")
    AttentionInterface.register("v15kv", kvq_attention)
    dev = DEV
    KVQ["seed"] = int(cfg.get("seed", 0))
    set_seed(KVQ["seed"])
    model, tok = load_model(cfg["model"], attn="v15kv")
    model.eval()
    L = int(cfg.get("seqlen", 2048))
    ev = eval_windows_wikitext(tok, L)[: int(cfg.get("n_eval", 24))]
    cal = calib_c4(tok, int(cfg.get("n_cal", 4)), L, seed=KVQ["seed"])
    nl = len(decoder_layers(model))
    KVQ["stat_layers"] = tuple(sorted({0, nl // 4, nl // 2, (3 * nl) // 4, nl - 1}))
    KVQ["B"] = int(cfg.get("B", 128))
    bins = ((0, 128), (128, 512), (512, 1024), (1024, L - 1))

    @torch.no_grad()
    def nll(seqs, stats=False):
        per = []
        for i, s in enumerate(seqs):
            KVQ["stats"] = [] if (stats and i < int(cfg.get("n_stat", 4))) else None
            x = s.view(1, -1).to(dev)
            hs = model.model(x).last_hidden_state
            per.append(token_nll(model.lm_head, hs[0, :-1], x[0, 1:]).float().cpu())
            if KVQ["stats"] is not None:
                stats_acc.extend(KVQ["stats"])
        KVQ["stats"] = None
        return torch.stack(per)

    t0 = time.time()
    KVQ.update(k="fp", v="fp", collect=True)
    nll(cal)
    KVQ["collect"] = False
    stats_acc = []
    Pfp = nll(ev)
    base = float(Pfp.mean())
    log(f"kvq fp NLL {base:.4f} ({len(ev)} windows, t={time.time() - t0:.0f}s)")
    torch.save(Pfp, os.path.join(OUT, "nll_fp.pt"))
    out = {"model": cfg["model"], "seqlen": L, "n_eval": len(ev), "fp": base, "B": KVQ["B"], "runs": []}
    for side, bits, meth in itertools.product(cfg.get("sides", ["k", "v"]), cfg.get("bits", [2, 3]),
                                              cfg.get("methods")):
        if meth.startswith("vns") and side == "k":
            continue
        if meth == "chanqm" and side == "v":
            continue
        KVQ.update(k=meth if side == "k" else "fp", v=meth if side == "v" else "fp", bits=bits)
        stats_acc = []
        t = time.time()
        P = nll(ev, stats=True)
        d = P - Pfp
        agg = {}
        for key in (stats_acc[0] if stats_acc else {}):
            if key != "layer":
                agg[key] = float(np.mean([r[key] for r in stats_acc if key in r]))
        row = {"side": side, "bits": bits, "method": meth, "dnll": float(d.mean()),
               "dnll_bins": {f"{a}": float(d[:, a:b].mean()) for a, b in bins},
               "dnll_per_window": d.mean(1).tolist(), "frac_dnll_gt1": float((d > 1).float().mean()),
               "boot": paired_bootstrap(Pfp.mean(1).numpy(), P.mean(1).numpy()),
               "stats": agg, "secs": time.time() - t}
        out["runs"].append(row)
        append_jsonl("results.jsonl", row)
        log(f"RESULT kvq {side}{bits} {meth}: dNLL {row['dnll']:+.4f} tv={agg.get('tv', float('nan')):.4f} "
            f"kl={agg.get('kl', float('nan')):.5f} t={row['secs']:.0f}s")
        dump_json("kvq.json", out)
    finish({"job": "kvq", "cfg": cfg})


# ------------------------------------------------------------------------------------------------------------
# margin (E09, part of E08): decision-margin view of weight quantization.
#   FP pass stores per-token log-probs (bf16, CPU) and the FP top-1 logit margin; every quantized config is compared
#   token by token: KL(fp||q), TV, top-1 flip, NLL, and flip counts per FP-margin bin (cliff law ln P_flip ~ -4^b).
#   Fractional bit widths = random rows at floor/ceil(b) per matrix (same histogram in every matrix).
# ------------------------------------------------------------------------------------------------------------
MARGIN_BINS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 1e9]


def _margin_bits(R, b, rng):
    lo = int(math.floor(b)); hi = int(math.ceil(b))
    if lo == hi:
        return [lo] * R
    n_hi = int(round((b - lo) * R))
    v = np.array([hi] * n_hi + [lo] * (R - n_hi))
    return [int(x) for x in rng.permutation(v)]


def job_margin(cfg):
    dev = DEV
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    model, tok = load_model(cfg["model"], dtype={"fp16": torch.float16, "bf16": torch.bfloat16}.get(cfg.get("dtype")))
    model.eval()
    L = int(cfg.get("seqlen", 2048))
    wins = eval_windows_wikitext(tok, L)[: int(cfg.get("n_eval", 8))]
    layers = decoder_layers(model)
    snap = snapshot_weights(model, from_source=True)
    nb = len(MARGIN_BINS) - 1
    edges = torch.tensor(MARGIN_BINS[1:-1])

    @torch.no_grad()
    def logp_of(x):
        hs = model.model(x.view(1, -1).to(dev)).last_hidden_state[0, :-1]
        out = []
        for a in range(0, hs.shape[0], 512):
            out.append(F.log_softmax(model.lm_head(hs[a:a + 512]).float(), -1))
        return torch.cat(out)

    t0 = time.time()
    FP = []
    for w in wins:
        lp = logp_of(w)
        top2 = lp.topk(2, -1)
        # logit margin = log-prob margin (softmax shift-invariant)
        FP.append({"lp": lp.to(torch.bfloat16).cpu(), "top1": top2.indices[:, 0].cpu(),
                   "margin": (top2.values[:, 0] - top2.values[:, 1]).cpu(),
                   "nll": (-lp.gather(-1, w[1:].view(-1, 1).to(dev)).squeeze(-1)).cpu()})
    mbin = [torch.bucketize(f["margin"], edges) for f in FP]
    tot_bin = torch.zeros(nb, dtype=torch.long)
    for b_ in mbin:
        tot_bin += torch.bincount(b_, minlength=nb)
    log(f"margin: FP pass {len(wins)} windows in {time.time() - t0:.0f}s; FP NLL {float(torch.cat([f['nll'] for f in FP]).mean()):.4f}")
    calib = None
    res = {"model": cfg["model"], "n_eval": len(wins), "bins": MARGIN_BINS, "tokens_per_bin": tot_bin.tolist(),
           "fp_nll": float(torch.cat([f["nll"] for f in FP]).mean()), "runs": []}
    for c in cfg["configs"]:
        name, q, b, g = c["name"], c["q"], float(c["bits"]), int(c.get("group", 128))
        rng = np.random.default_rng(seed + 17)
        t = time.time()
        bits = {}
        for li, l in enumerate(layers):
            for n in LINEAR_NAMES:
                m = get_sub(l, n)
                bits[(li, n)] = _margin_bits(m.out_features, b, rng)
        if q == "rtn":
            for li, l in enumerate(layers):
                with resident(l):
                    for n in LINEAR_NAMES:
                        m = get_sub(l, n)
                        m.weight.data.copy_(rtn_quantize_weight(m.weight.data, bits[(li, n)], g).to(m.weight.dtype))
        elif q == "gptq":
            if calib is None:
                calib = calib_c4(tok, int(cfg.get("nsamples", 128)), L, seed=seed)
            sequential_quantize(model, calib, lambda li, names, mods, H: gptq_group(
                mods, H, [bits[(li, n)] for n in names], group=g, act_order=True), dev)
        else:
            raise ValueError(q)
        kl = tv = flips = nll = 0.0
        ntok = 0
        flip_bin = torch.zeros(nb, dtype=torch.long)
        kl_bin = torch.zeros(nb, dtype=torch.float64)
        per_win = []
        for w, f, mb in zip(wins, FP, mbin):
            lq = logp_of(w)
            lf = f["lp"].to(dev).float()
            pf = lf.exp()
            k_tok = (pf * (lf - lq)).sum(-1)
            tv_tok = 0.5 * (pf - lq.exp()).abs().sum(-1)
            fl = (lq.argmax(-1).cpu() != f["top1"])
            nl = (-lq.gather(-1, w[1:].view(-1, 1).to(dev)).squeeze(-1)).cpu()
            kl += float(k_tok.sum()); tv += float(tv_tok.sum()); flips += float(fl.sum()); nll += float(nl.sum())
            ntok += fl.numel()
            flip_bin += torch.bincount(mb[fl], minlength=nb)
            kl_bin += torch.zeros(nb, dtype=torch.float64).index_add_(0, mb, k_tok.double().cpu())
            per_win.append(float((nl - f["nll"]).mean()))
            del lf, pf, lq
        row = {"name": name, "q": q, "bits": b, "group": g, "kl": kl / ntok, "tv": tv / ntok, "flip": flips / ntok,
               "dnll": nll / ntok - res["fp_nll"], "dnll_per_window": per_win,
               "flip_by_bin": flip_bin.tolist(), "kl_by_bin": (kl_bin / tot_bin.clamp_min(1).double()).tolist(),
               "secs": time.time() - t}
        res["runs"].append(row)
        append_jsonl("results.jsonl", row)
        dump_json("margin.json", res)
        log(f"RESULT margin {name}: kl={row['kl']:.4f} tv={row['tv']:.4f} flip={row['flip']:.4f} dnll={row['dnll']:+.4f}")
        restore_weights(model, snap)
    finish({"job": "margin", "cfg": cfg})
