# jobs.py — Step-5 pilot jobs (V10). Inlined after qlab.py by build_jobs.py; CFG is injected.
#   wq    : SA-01 Tiered Waterfilling  x  M04-02 PGRE (global granularity control)  + RTN/GPTQ baselines
#   forq  : M04-03 SEA-lite / X-FORQ / X-B  (calibration objective for reasoning; flip + divergence audit)
#   kv    : SA-02 sigma-delta KV, SA-03 causal block-DCT KV (STaMP-style), KIVI-style, X-I2 context law
#   cnrg  : M04-01 CNRG  (pairwise block interactions; additive vs pairwise allocation)  — CPU job


# ==============================================================================================
# Allocation (Lagrangian + exact greedy budget fill)
# ==============================================================================================
def lagrangian_alloc(D, C, budget):
    """D, C: [N, K] float64 numpy (distortion, cost) per item/option; choose one option per item,
    minimise sum D subject to sum C <= budget. Returns chosen option index per item (int array)."""
    N, K = D.shape
    cmin = C.min(1).sum()
    if cmin > budget:
        raise ValueError(f"infeasible budget {budget} < min cost {cmin}")

    def choose(lam):
        return np.argmin(D + lam * C, axis=1)

    def cost(ch):
        return C[np.arange(N), ch].sum()

    lo, hi = 0.0, 1.0
    while cost(choose(hi)) > budget:
        hi *= 4.0
        if hi > 1e30:
            raise RuntimeError("lambda search diverged")
    if cost(choose(lo)) <= budget:
        return choose(lo)
    for _ in range(200):
        mid = math.sqrt(lo * hi) if lo > 0 else hi / 1e6
        if cost(choose(mid)) > budget:
            lo = mid
        else:
            hi = mid
        if hi / max(lo, 1e-300) < 1 + 1e-12:
            break
    ch = choose(hi)                      # feasible
    # greedy fill of the remaining slack with the most efficient single-item upgrades
    slack = budget - cost(ch)
    cur_d = D[np.arange(N), ch]; cur_c = C[np.arange(N), ch]
    dD = cur_d[:, None] - D                 # distortion reduction
    dC = C - cur_c[:, None]                 # extra cost
    ok = (dC > 0) & (dD > 0)
    eff = np.where(ok, dD / np.where(dC > 0, dC, 1), -np.inf)
    best = eff.argmax(1)
    order = np.argsort(-eff[np.arange(N), best])
    for i in order:
        k = best[i]
        if not np.isfinite(eff[i, k]):
            break
        if dC[i, k] <= slack:
            ch[i] = k; slack -= dC[i, k]
    assert cost(ch) <= budget + 1e-6
    return ch


# ==============================================================================================
# Zero-shot multiple-choice / LAMBADA scorer (V12). Faithful to lm-evaluation-harness v0.4 defaults:
#   prompts, choices, target delimiter " ", no BOS (add_special_tokens=False), context/continuation split on the
#   joint encoding, acc = argmax summed loglik, acc_norm = argmax loglik / len(choice chars), winogrande = partial
#   scoring, lambada_openai = greedy exact match of the last word (+ perplexity of the target).
# ==============================================================================================
ZS_FILES = {"arc_easy": ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"),
            "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
            "hellaswag": ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"),
            "piqa": ("baber/piqa", "piqa_validation.parquet"),
            "winogrande": ("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet"),
            "lambada_openai": ("EleutherAI/lambada_openai", "default/test/default.parquet")}


def _hs_pre(text):
    import re
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def zs_docs(task):
    """-> list of (requests [(context, continuation)], gold index, choice strings) ; lambada: one request each."""
    import pandas as pd
    df = pd.read_parquet(hf_file(*ZS_FILES[task]))
    out = []
    for d in df.to_dict("records"):
        if task in ("arc_easy", "arc_challenge"):
            labels = list(d["choices"]["label"]); texts = list(d["choices"]["text"])
            ctx = f"Question: {d['question']}\nAnswer:"
            out.append(([(ctx, " " + t) for t in texts], labels.index(d["answerKey"]), texts))
        elif task == "hellaswag":
            ctx = _hs_pre(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize())
            ch = [_hs_pre(e) for e in d["endings"]]
            out.append(([(ctx, " " + c) for c in ch], int(d["label"]), ch))
        elif task == "piqa":
            ch = [d["sol1"], d["sol2"]]
            out.append(([(f"Question: {d['goal']}\nAnswer:", " " + c) for c in ch], int(d["label"]), ch))
        elif task == "winogrande":
            i = d["sentence"].index("_")
            cont = " " + d["sentence"][i + 1:].strip()
            ctxs = [d["sentence"][:i] + o for o in (d["option1"], d["option2"])]
            out.append(([(c, cont) for c in ctxs], int(d["answer"]) - 1, ctxs))
        elif task == "lambada_openai":
            ctx, last = d["text"].rsplit(" ", 1)
            out.append(([(ctx, " " + last)], 0, [last]))
    return out


def _zs_encode(tok, ctx, cont):
    # lm-eval: trailing spaces of the context move to the continuation; split the JOINT encoding
    n = len(ctx) - len(ctx.rstrip())
    if n:
        cont = ctx[-n:] + cont; ctx = ctx[:-n]
    whole = tok(ctx + cont, add_special_tokens=False).input_ids
    c = tok(ctx, add_special_tokens=False).input_ids
    return whole[:len(c)], whole[len(c):]


@torch.no_grad()
def zs_loglik(model, tok, reqs, dev, max_len=2048, tok_budget=32768):
    """reqs: [(ctx, cont)] -> [(sum loglik of cont, greedy exact)] ; batched by length, logits only at cont positions."""
    enc = []
    for ctx, cont in reqs:
        c, t = _zs_encode(tok, ctx, cont)
        ids = (c + t)[-(max_len + 1):]
        enc.append((ids, len(t)))
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i][0]))
    res = [None] * len(enc)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    i = 0
    while i < len(order):
        L = len(enc[order[i]][0]) - 1
        bs = max(1, tok_budget // max(L, 1))
        idx = order[i:i + bs]; i += bs
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        for r, k in enumerate(idx):
            ids = enc[k][0][:-1]; x[r, :len(ids)] = torch.tensor(ids)
        hs = model.model(x.to(dev)).last_hidden_state            # right padding + causal mask: prefix unaffected
        for r, k in enumerate(idx):
            ids, nt = enc[k]
            n_in = len(ids) - 1
            pos = torch.arange(n_in - nt, n_in, device=dev)
            lp = F.log_softmax(model.lm_head(hs[r, pos]).float(), -1)
            tgt = torch.tensor(ids[-nt:], device=dev)
            res[k] = (float(lp.gather(-1, tgt[:, None]).sum()), bool((lp.argmax(-1) == tgt).all()))
        del hs
    return res


def zeroshot_eval(model, tok, dev, tasks=None):
    """-> {task: {"acc", "acc_norm"?, "n", "correct": [0/1 per doc], "correct_norm": [...]}} (lambada: + ppl)."""
    out = {}
    for task in tasks or list(ZS_FILES):
        t0 = time.time()
        docs = zs_docs(task)
        flat = [rq for d in docs for rq in d[0]]
        ll = zs_loglik(model, tok, flat, dev)
        o, cor, corn, nll = 0, [], [], []
        for reqs, gold, choices in docs:
            r = ll[o:o + len(reqs)]; o += len(reqs)
            if task == "lambada_openai":
                cor.append(int(r[0][1])); nll.append(-r[0][0]); continue
            s = np.array([x[0] for x in r])
            cor.append(int(s.argmax() == gold))
            if task != "winogrande":
                corn.append(int((s / np.array([len(c) for c in choices], dtype=np.float64)).argmax() == gold))
        rec = {"acc": float(np.mean(cor)), "n": len(cor), "correct": cor, "s": time.time() - t0}
        if corn:
            rec["acc_norm"] = float(np.mean(corn)); rec["correct_norm"] = corn
        if nll:
            rec["ppl"] = float(math.exp(np.mean(nll)))
        out[task] = rec
        log(f"  zeroshot {task}: acc={rec['acc']:.4f}" + (f" acc_norm={rec['acc_norm']:.4f}" if corn else "")
            + (f" ppl={rec['ppl']:.3f}" if nll else "") + f" n={len(cor)} ({rec['s']:.0f}s)")
    return out


# ==============================================================================================
# JOB wq — weight quantization suite
# ==============================================================================================
TIERS_FULL = [0, 2, 3, 4, 8, 16]
GPTQ_TIERS = [2, 3, 4, 8]
KAPPA_TIERS = [2, 3, 4]


def job_wq(cfg):
    dev = DEV
    seed = int(cfg.get("seed", 0))             # calibration-sample seed (V11: >=3 seeds per main cell)
    TG = int(cfg.get("tier_group", 128))       # group size of the TIER variants (PGRE design: 128; secondary arm: target g)
    set_seed(seed)
    TAO = bool(cfg.get("tier_act_order", True))   # GPTQ act_order inside the tier path (E curves + final quantize)
    PROV["calib_seed"] = seed; PROV["tier_group"] = TG; PROV["tier_act_order"] = TAO
    model, tok = load_model(cfg["model"], dtype={"fp32": torch.float32, "fp16": torch.float16,
                                                 "bf16": torch.bfloat16}.get(cfg.get("dtype")))
    seqlen, nsamp = cfg.get("seqlen", 2048), cfg.get("nsamples", 128)
    wt = eval_windows_wikitext(tok, seqlen)[: cfg.get("max_eval_windows")]
    c4 = eval_windows_c4(tok, seqlen)[: cfg.get("max_eval_windows")]
    calib = (calib_wikitext2 if cfg.get("calib") == "wikitext2" else calib_c4)(tok, nsamp, seqlen, seed=seed)
    PROV["calib_source"] = cfg.get("calib", "c4")
    FISHER_DET["on"] = bool(cfg.get("fisher_det", False)); PROV["fisher_det"] = FISHER_DET["on"]
    SFX = cfg.get("tag_suffix", "")
    PROV["calib_sha256"] = sha256_tensor(torch.stack(calib))
    PROV["eval_sha256"] = {"wikitext2": sha256_tensor(torch.stack(wt)), "c4": sha256_tensor(torch.stack(c4))}
    log(f"model={cfg['model']} wt={len(wt)} c4={len(c4)} calib={len(calib)}")
    snap = snapshot_weights(model)
    layers = decoder_layers(model)
    shapes = {(li, n): tuple(get_sub(l, n).weight.shape) for li, l in enumerate(layers) for n in LINEAR_NAMES}
    total_w = sum(r * c for r, c in shapes.values())

    def bpw_uniform(b, g):
        return sum(matrix_bits([b] * r, c, g, True) for (r, c) in shapes.values()) / total_w

    def bpw_uniform_rtn(b, g):                  # V13: RTN/AWQ storage (no act-order permutation index)
        return sum(matrix_bits([b] * r, c, g, False) for (r, c) in shapes.values()) / total_w

    def evaluate(tag, extra):
        t = time.time()
        p_wt, n_wt = eval_ppl(model, wt, dev)
        p_c4, n_c4 = eval_ppl(model, c4, dev)
        row = {"tag": tag, "model": cfg["model"], "ppl_wikitext2": p_wt, "ppl_c4": p_c4,
               "eval_s": time.time() - t, **extra}
        if cfg.get("zeroshot") and not tag.startswith("rtn"):      # V12: downstream zero-shot (lm-eval conventions)
            t = time.time()
            zs = zeroshot_eval(model, tok, dev, cfg.get("zeroshot_tasks"))
            row["zeroshot"] = {k: {m: v[m] for m in ("acc", "acc_norm", "ppl", "n") if m in v} for k, v in zs.items()}
            row["zeroshot_s"] = time.time() - t
            torch.save({k: {m: v[m] for m in ("correct", "correct_norm") if m in v} for k, v in zs.items()},
                       os.path.join(OUT, f"zs_{tag}.pt"))
        if torch.cuda.is_available():
            row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30   # since the last reset (quantization)
            torch.cuda.reset_peak_memory_stats()
        append_jsonl("results.jsonl", row)
        torch.save({"wikitext2": n_wt, "c4": n_c4}, os.path.join(OUT, f"nll_{tag}.pt"))
        log(f"RESULT {tag}: wt2={p_wt:.4f} c4={p_c4:.4f} {json.dumps({k: v for k, v in extra.items() if k in ('bpw', 'method')})}")
        return n_wt, n_c4

    ref = {}
    ref["bf16"] = evaluate("bf16", {"method": "bf16", "bpw": 16.0})
    base = cfg.get("base")                      # V13: tier on top of another quantizer's reparametrisation
    PROV["base"] = base
    if base == "awq":
        t = time.time()
        awq_transform(model, calib, cfg["target"][0], cfg["target"][1], dev)
        PROV["awq_s"] = time.time() - t
        log(f"awq transform done in {PROV['awq_s']:.0f}s")
        snap = snapshot_weights(model)          # quantizers start from the AWQ-transformed FP weights
    elif base == "rot":
        ROT["on"] = True; ROT["seed"] = seed
    elif base is not None:
        raise ValueError(f"unknown base {base}")
    if cfg.get("fisher_probe"):                 # V13: is the output Fisher bit-reproducible on this GPU?
        f1 = output_fisher(model, calib[: cfg["fisher_probe"]], dev)
        f2 = output_fisher(model, calib[: cfg["fisher_probe"]], dev)
        PROV["fisher_probe"] = {"n": cfg["fisher_probe"], "max_rel_diff": max(
            float(((f1[k] - f2[k]).abs().max() / f1[k].abs().max().clamp_min(1e-30))) for k in f1),
            "identical": all(torch.equal(f1[k], f2[k]) for k in f1)}
        log(f"fisher probe: {PROV['fisher_probe']}")
        del f1, f2
    want = cfg.get("variants", ["rtn", "gptq", "tier_row_fisher", "tier_row_mse", "tier_layer_fisher", "tier_row_fisher_234"])

    b0, g0 = cfg["target"]                      # uniform config that defines this shard's byte budget
    budget_bpw = bpw_uniform(b0, g0)
    if cfg.get("budget_bpw") is not None:       # V13 deviation 1: explicit byte budget (e.g. SliM's measured bpw)
        assert float(cfg["budget_bpw"]) >= budget_bpw - 1e-9, "budget override may only add bytes"
        budget_bpw = float(cfg["budget_bpw"]); PROV["budget_bpw_override"] = budget_bpw
    budget_bits = budget_bpw * total_w
    log(f"target W{b0}g{g0}: bpw={budget_bpw:.6f}")

    # ---------------- uniform RTN and GPTQ at the target ------------------------------------
    if "rtn" in want:
        for li, l in enumerate(layers):
            for n in LINEAR_NAMES:
                m = get_sub(l, n)
                m.weight.data.copy_(rtn_quantize_weight(m.weight.data, [b0] * m.out_features, g0).to(m.weight.dtype))
        ref["rtn"] = evaluate(f"rtn_w{b0}g{g0}" + SFX, {"method": "rtn", "bits": b0, "group": g0, "bpw": bpw_uniform(b0, g0)})
        restore_weights(model, snap)
    if "awq_rtn" in want:                       # official AWQ quantizer on the AWQ-transformed weights
        for li, l in enumerate(layers):
            for n in LINEAR_NAMES:
                m = get_sub(l, n)
                m.weight.data.copy_(awq_pseudo_quantize(m.weight.data, b0, g0))
        ref["awq_rtn"] = evaluate(f"awq_rtn_w{b0}g{g0}" + SFX, {"method": "awq_rtn", "bits": b0, "group": g0,
                                                               "bpw": bpw_uniform_rtn(b0, g0)})
        restore_weights(model, snap)
    if "slim" in want:                          # SliM-LLM (GPTQ-based), same calibration set and driver
        t = time.time()
        alloc_s, bpw_s = slim_sequential(model, calib, b0, g0, dev)
        qt = time.time() - t
        ref["slim"] = evaluate(f"slim_w{b0}g{g0}" + SFX, {"method": "slim", "bits": b0, "group": g0, "bpw": bpw_s,
                                                          "budget_bpw": budget_bpw,
                                                          "quant_s": qt})
        torch.save({f"{k[0]}|{k[1]}": torch.tensor(v, dtype=torch.int8) for k, v in alloc_s.items()},
                   os.path.join(OUT, "alloc_slim.pt"))
        restore_weights(model, snap)
    if "gptq" in want:
        t = time.time()
        ao, pd = cfg.get("act_order", True), cfg.get("percdamp", 0.01)
        sequential_quantize(model, calib, lambda li, names, mods, H: gptq_group(
            mods, H, [[b0] * m.out_features for m in mods], group=g0, act_order=ao, percdamp=pd), dev)
        qt = time.time() - t
        ref["gptq"] = evaluate(f"gptq_w{b0}g{g0}" + SFX,
                               {"method": "gptq", "bits": b0, "group": g0, "bpw": bpw_uniform(b0, g0), "quant_s": qt,
                                "act_order": ao, "percdamp": pd, "dtype": PROV["model"]["dtype"]})
        restore_weights(model, snap)
    if "gptq_noact" in want:                   # second GPTQ setting in the SAME job (same calib/seed): best-GPTQ pool
        t = time.time()
        sequential_quantize(model, calib, lambda li, names, mods, H: gptq_group(
            mods, H, [[b0] * m.out_features for m in mods], group=g0, act_order=False), dev)
        qt = time.time() - t
        ref["gptq_noact"] = evaluate(f"gptq_w{b0}g{g0}_noact" + SFX, {"method": "gptq", "bits": b0, "group": g0,
                                                                "bpw": bpw_uniform(b0, g0), "quant_s": qt, "act_order": False,
                                                                "percdamp": 0.01, "dtype": PROV["model"]["dtype"]})
        restore_weights(model, snap)
    if not any(v.startswith("tier") for v in want):
        finish({"job": "wq", "cfg": cfg})
        return

    # ---------------- pass 1: operational distortion-rate curves (FP inputs) --------------------
    t = time.time()
    E = {}      # (li, name) -> [rows, len(TIERS_FULL)] float64 per-row output error (per token)
    E_rq = {}   # V13: AWQ-quantizer per-row output error for tiers [2,3,4]
    E_rtn = {}  # (li, name) -> [rows, len(KAPPA_TIERS)] RTN per-row output error (for kappa calibration)

    def per_group(li, names, mods, H):
        W = torch.cat([m.weight.data.float() for m in mods], 0)
        R = W.shape[0]
        Wrep = W.repeat(len(GPTQ_TIERS), 1)
        bits = torch.cat([torch.full((R,), b, device=W.device) for b in GPTQ_TIERS])
        Q = gptq_quantize(Wrep, H, bits, group=TG, act_order=TAO)
        errs = {0: row_output_error(W, torch.zeros_like(W), H), 16: torch.zeros(R, device=W.device)}
        for k, b in enumerate(GPTQ_TIERS):
            errs[b] = row_output_error(W, Q[k * R:(k + 1) * R], H)
        M = torch.stack([errs[b] for b in TIERS_FULL], 1).double().cpu()
        Mr = torch.stack([row_output_error(W, rtn_quantize_weight(W, [b] * R, TG), H) for b in KAPPA_TIERS], 1).double().cpu()
        if "tier_row_fisher_234_rtnq" in want:   # V13: curves for the AWQ (zero-point, no zero-in-range) RTN quantizer
            Mq = torch.stack([row_output_error(W, awq_rtn_rows(W, [b] * R, TG), H) for b in KAPPA_TIERS], 1).double().cpu()
        o = 0
        for n, m in zip(names, mods):
            E[(li, n)] = M[o:o + m.out_features]; E_rtn[(li, n)] = Mr[o:o + m.out_features]
            if "tier_row_fisher_234_rtnq" in want: E_rq[(li, n)] = Mq[o:o + m.out_features]
            o += m.out_features
        del Q, Wrep

    collect_fp_layer_stats(model, calib, dev, per_group)
    t_pass1 = time.time() - t
    log(f"pass1 done in {t_pass1:.1f}s")
    t = time.time()
    fis = output_fisher(model, calib[: cfg.get("fisher_samples", 128)], dev)
    t_fisher = time.time() - t
    log(f"fisher done in {t_fisher:.1f}s")
    torch.save({"E": {f"{k[0]}|{k[1]}": v for k, v in E.items()},
                "F": {f"{k[0]}|{k[1]}": v.cpu() for k, v in fis.items()}, "tiers": TIERS_FULL},
               os.path.join(OUT, "dr_curves.pt"))

    keys = sorted(E.keys())
    kappa, kraw, kpool = {}, {}, {}

    @torch.no_grad()
    def mean_nll(probe):
        tot = 0.0
        for s in probe:
            x = s.view(1, -1).to(dev)
            hs = model.model(x).last_hidden_state
            tot += float(token_nll(model.lm_head, hs[0, :-1], x[0, 1:]).mean())
        return tot / len(probe)

    def measure_kappa():
        """kappa_m(b) = measured dNLL(RTN-b on matrix m only) / Fisher-proxy prediction for that RTN-b."""
        probe = calib[: cfg.get("kappa_samples", 8)]
        base_nll = mean_nll(probe)
        for k in keys:
            m = get_sub(layers[k[0]], k[1]); W0 = m.weight.data.clone()
            f = fis[k].double().cpu()
            kap, dls, preds = [], [], []
            try:
                for j_, b in enumerate(KAPPA_TIERS):
                    m.weight.data.copy_(rtn_quantize_weight(W0, [b] * W0.shape[0], TG).to(W0.dtype))
                    dl = mean_nll(probe) - base_nll
                    pred = float((f * E_rtn[k][:, j_]).sum())
                    kap.append((max(dl, 0.0) + 1e-7) / (pred + 1e-7))
                    dls.append(dl); preds.append(pred)
            finally:
                m.weight.data.copy_(W0)
            kappa[k] = kap
            kraw[k] = (dls, preds)
        # robust pooled kappa (used by *_kcal): one scalar per matrix = sum_b dL+ / sum_b pred (dominated by the
        # high-SNR 2-bit probe), shrunk by clipping to [1/4, 4] x the median over layers of the same matrix type.
        # Per-tier ratios (*_calib) are kept as an ablation: at 4 bit the measured dL is often <= 0 (noise), which
        # makes kappa = 0 and lets the allocator prune whole matrices for free.
        raw = {k: max(sum(max(d, 0.0) for d in kraw[k][0]), 0.0) / max(sum(kraw[k][1]), 1e-12) for k in keys}
        allpos = [v for v in raw.values() if v > 0]
        gmed = float(np.median(allpos)) if allpos else 1.0
        for k in keys:
            typ = [raw[q] for q in keys if q[1] == k[1] and raw[q] > 0]
            med = float(np.median(typ)) if typ else gmed
            kpool[k] = float(min(max(raw[k], med / 4), med * 4))

    if any(v.endswith("_calib") or v.endswith("_kcal") for v in want):
        t = time.time()
        try:
            measure_kappa()
            log(f"kappa calibration done in {time.time() - t:.1f}s ({len(keys)} matrices x {len(KAPPA_TIERS)} tiers)")
            torch.save({"kappa_per_tier": {f"{k[0]}|{k[1]}": v for k, v in kappa.items()},
                        "kappa_pool": {f"{k[0]}|{k[1]}": v for k, v in kpool.items()},
                        "dl_pred": {f"{k[0]}|{k[1]}": v for k, v in kraw.items()}, "tiers": KAPPA_TIERS},
                       os.path.join(OUT, "kappa.pt"))
        except Exception:
            import traceback
            log("kappa calibration FAILED -> dropping *_calib/*_kcal variants:\n" + traceback.format_exc())
            kappa, kpool = {}, {}
            want = [v for v in want if not (v.endswith("_calib") or v.endswith("_kcal"))]
            PROV["kappa_failed"] = True
        t_kappa = time.time() - t

    def kfac(k, tiers, mode="tier"):
        if mode == "pool":
            return np.full((1, len(tiers)), kpool[k])
        # tier -> kappa tier: 0,2 -> 2 ; 3 -> 3 ; 4,8,16 -> 4
        mp = {0: 2, 2: 2, 3: 3, 4: 4, 8: 4, 16: 4}
        return np.array([kappa[k][KAPPA_TIERS.index(mp[b])] for b in tiers])[None, :]

    def build_rows(weighted, tiers, calib_k=False):
        cols_idx = [TIERS_FULL.index(b) for b in tiers]
        Ds, Cs, idx = [], [], []
        for k in keys:
            r, c = shapes[k]
            e = E[k][:, cols_idx].numpy()
            f = fis[k].double().cpu().numpy()[:, None] if weighted else 1.0
            Ds.append(e * f * (kfac(k, tiers, calib_k) if calib_k else 1.0))
            Cs.append(np.tile(np.array([row_bits_cost(b, c, TG) for b in tiers], dtype=np.float64), (r, 1)))
            idx.append((k, r))
        return np.concatenate(Ds), np.concatenate(Cs), idx

    fixed_tier_overhead = sum(32 * c + 20 * r for (r, c) in shapes.values())

    def alloc_rows(weighted, tiers, calib_k=False):
        D, C, idx = build_rows(weighted, tiers, calib_k)
        ch = lagrangian_alloc(D, C, budget_bits - fixed_tier_overhead)
        bits = {}
        o = 0
        for k, r in idx:
            bits[k] = [tiers[j] for j in ch[o:o + r]]; o += r
        pred = float(D[np.arange(len(ch)), ch].sum())
        return bits, pred

    def alloc_layers(weighted, tiers, calib_k=False):
        cols_idx = [TIERS_FULL.index(b) for b in tiers]
        D = np.zeros((len(keys), len(tiers))); C = np.zeros_like(D)
        for i, k in enumerate(keys):
            r, c = shapes[k]
            e = E[k][:, cols_idx].numpy()
            f = fis[k].double().cpu().numpy()[:, None] if weighted else 1.0
            D[i] = (e * f * (kfac(k, tiers, calib_k) if calib_k else 1.0)).sum(0)
            C[i] = [matrix_bits([b] * r, c, TG, True) for b in tiers]
        ch = lagrangian_alloc(D, C, budget_bits)
        bits = {k: [tiers[ch[i]]] * shapes[k][0] for i, k in enumerate(keys)}
        return bits, float(D[np.arange(len(keys)), ch].sum())

    def alloc_rows_rtnq(tiers=(2, 3, 4)):
        """V13: tier allocation for an RTN quantizer (AWQ base): distortion curves = RTN per-row output error."""
        Ds, Cs, idx = [], [], []
        for k in keys:
            r, c = shapes[k]
            e = E_rq[k][:, [KAPPA_TIERS.index(b) for b in tiers]].numpy()
            Ds.append(e * fis[k].double().cpu().numpy()[:, None])
            Cs.append(np.tile(np.array([row_bits_cost(b, c, TG) for b in tiers], dtype=np.float64), (r, 1)))
            idx.append((k, r))
        D, C = np.concatenate(Ds), np.concatenate(Cs)
        ch = lagrangian_alloc(D, C, bpw_uniform_rtn(b0, g0) * total_w - sum(20 * r for (r, c) in shapes.values()))   # AWQ-RTN's bytes; no g_idx
        bits, o = {}, 0
        for k, r in idx:
            bits[k] = [tiers[j] for j in ch[o:o + r]]; o += r
        return bits, float(D[np.arange(len(ch)), ch].sum())

    def exact_bpw(bits, act_order=True):
        tot = 0.0
        for k in keys:
            r, c = shapes[k]
            tot += matrix_bits(bits[k], c, TG, act_order)
        return tot / total_w

    def pred_uniform(weighted):
        j = TIERS_FULL.index(b0) if b0 in TIERS_FULL else None
        if j is None or g0 != TG:
            return None
        s = 0.0
        for k in keys:
            f = fis[k].double().cpu().numpy() if weighted else 1.0
            s += float((E[k][:, j].numpy() * f).sum())
        return s

    variants = [v for v in [
        ("tier_row_fisher", lambda: alloc_rows(True, TIERS_FULL)),
        ("tier_row_mse", lambda: alloc_rows(False, TIERS_FULL)),
        ("tier_layer_fisher", lambda: alloc_layers(True, TIERS_FULL)),
        ("tier_row_fisher_234", lambda: alloc_rows(True, [2, 3, 4])),
        ("tier_row_fisher_234_rtnq", lambda: alloc_rows_rtnq()),
        ("tier_row_calib", lambda: alloc_rows(True, TIERS_FULL, "tier")),
        ("tier_layer_calib", lambda: alloc_layers(True, TIERS_FULL, "tier")),
        ("tier_row_kcal", lambda: alloc_rows(True, TIERS_FULL, "pool")),
        ("tier_layer_kcal", lambda: alloc_layers(True, TIERS_FULL, "pool")),
    ] if v[0] in want]
    summary = {"target": [b0, g0], "budget_bpw": budget_bpw, "t_pass1": t_pass1, "t_fisher": t_fisher,
               "pred_uniform_fisher": pred_uniform(True), "pred_uniform_mse": pred_uniform(False), "variants": {}}
    for name, fn in variants:
        try:
            bits, pred = fn()
        except Exception as e:  # infeasible budget or any allocator failure: skip this variant, keep the others
            import traceback
            log(f"skip {name}: {e!r}\n{traceback.format_exc()}")
            summary["variants"][name] = {"skipped": repr(e)}
            continue
        bpw = exact_bpw(bits, act_order=not name.endswith("_rtnq"))   # RTN tier stores no act-order index
        assert bpw <= (bpw_uniform_rtn(b0, g0) if name.endswith("_rtnq") else budget_bpw) + 1e-9, (name, bpw, budget_bpw)
        hist = {}
        for k in keys:
            for b in bits[k]:
                hist[b] = hist.get(b, 0) + shapes[k][1]
        frac = {str(b): v / total_w for b, v in sorted(hist.items())}
        per_mod = {}
        for k in keys:
            per_mod.setdefault(k[1], []).append(float(np.mean(bits[k])))
        t = time.time()

        if name.endswith("_rtnq"):              # RTN quantizer: no calibration pass needed
            for li, l in enumerate(layers):
                for n in LINEAR_NAMES:
                    m = get_sub(l, n)
                    m.weight.data.copy_(awq_rtn_rows(m.weight.data, bits[(li, n)], TG).to(m.weight.dtype))
        else:
            def qfn(li, names, mods, H, bits=bits):
                return gptq_group(mods, H, [bits[(li, n)] for n in names], group=TG, act_order=TAO)
            sequential_quantize(model, calib, qfn, dev)
        qt = time.time() - t
        nwt, nc4 = evaluate(f"{name}_at_w{b0}g{g0}" + SFX, {"method": name, "bpw": bpw, "budget_bpw": budget_bpw,
                                                      "pred_distortion": pred, "weight_frac_by_tier": frac,
                                                      "mean_bits_by_module": {m: float(np.mean(v)) for m, v in per_mod.items()},
                                                      "quant_s": qt})
        restore_weights(model, snap)
        summary["variants"][name] = {"bpw": bpw, "pred": pred, "frac": frac}
        if "gptq" in ref:
            summary["variants"][name].update({"vs_gptq_wt2": paired_bootstrap(ref["gptq"][0], nwt),
                                              "vs_gptq_c4": paired_bootstrap(ref["gptq"][1], nc4)})
        torch.save({f"{k[0]}|{k[1]}": torch.tensor(v, dtype=torch.int8) for k, v in bits.items()},
                   os.path.join(OUT, f"alloc_{name}.pt"))
        dump_json("summary.json", summary)
    # theory: predicted frontier (row-tier vs uniform-per-tier) on a dense rate grid, Fisher-weighted
    grid = []
    D, C, _ = build_rows(True, TIERS_FULL, "pool" if kpool else False)
    for R in np.linspace(2.0, 4.5, 26):
        bb = R * total_w - fixed_tier_overhead
        try:
            ch = lagrangian_alloc(D, C, bb)
            grid.append({"bpw": float(R), "pred_tier": float(D[np.arange(len(ch)), ch].sum())})
        except ValueError:
            grid.append({"bpw": float(R), "pred_tier": None})
    summary["theory_grid"] = grid
    summary["uniform_pred_points"] = {}
    for b in [2, 3, 4, 8]:
        j = TIERS_FULL.index(b)
        summary["uniform_pred_points"][str(b)] = {
            "bpw": bpw_uniform(b, TG),
            "pred": float(sum((E[k][:, j].numpy() * fis[k].double().cpu().numpy()).sum()
                              * (float(kfac(k, [b], "pool")[0, 0]) if kpool else 1.0) for k in keys))}
    dump_json("summary.json", summary)
    finish({"job": "wq", "cfg": cfg})


# ==============================================================================================
# JOB forq — calibration objective for reasoning (SEA-lite flip audit, X-FORQ, X-B divergence)
# ==============================================================================================
GSM_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def gsm_prompt(tok, q):
    msgs = [{"role": "user", "content": q + GSM_SUFFIX}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _num(s):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = s.replace("\\!", "").replace("{", "").replace("}", "").replace("\\text", "").strip()
    try:
        return float(s)
    except ValueError:
        import re
        m = re.findall(r"-?\d+(?:\.\d+)?", s)
        return float(m[-1]) if m else None


def extract_answer(text):
    import re
    i = text.rfind("\\boxed{")
    if i >= 0:
        j, depth = i + 7, 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0); j += 1
        v = _num(text[i + 7:j - 1])
        if v is not None:
            return v
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return _num(m[-1]) if m else None


def gold_answer(ans):
    return _num(ans.split("####")[-1])


def eos_ids(tok):
    e = {tok.eos_token_id}
    if "<|im_end|>" in tok.get_vocab():
        e.add(tok.convert_tokens_to_ids("<|im_end|>"))
    return e


@torch.no_grad()
def generate_batched(model, tok, prompts, dev, max_new, sample=False, seed=0, bs=None):
    tok.padding_side = "left"
    enc = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    if bs is None:
        # KV-cache bytes per sequence at full length, against half of the memory not held by weights
        c = model.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        esz = next(model.parameters()).element_size()
        per_seq = 2 * c.num_hidden_layers * c.num_key_value_heads * hd * (max(map(len, enc)) + max_new) * esz
        if torch.cuda.is_available():
            free = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
        else:
            free = 8 * 2**30
        bs = int(max(1, min(192, 0.45 * free // per_seq)))
        log(f"generate: bs={bs} (kv/seq={per_seq / 2**20:.0f} MiB)")
    order = sorted(range(len(prompts)), key=lambda i: -len(enc[i]))
    out = [None] * len(prompts)
    eos = eos_ids(tok)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]):] = torch.tensor(enc[i]); att[r, L - len(enc[i]):] = 1
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=list(eos), use_cache=True)
        if sample:
            set_seed(seed + s)
            kw.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), **kw)[:, L:].cpu()
        for r, i in enumerate(idx):
            toks = g[r].tolist()
            cut = len(toks)
            for t_i, t in enumerate(toks):
                if t in eos:
                    cut = t_i + 1; break
            out[i] = toks[:cut]
    return enc, out


@torch.no_grad()
def token_stats(model, seqs, dev):
    """For each token sequence: per-position next-token entropy, fisher (1-sum p^2), margin (p1-p2)."""
    res = []
    for s in seqs:
        x = torch.tensor(s, device=dev).view(1, -1)
        hs = model.model(x).last_hidden_state[0]
        ent, fis, mar = [], [], []
        for a in range(0, hs.shape[0], 512):              # chunked fp32 softmax over the vocabulary
            lp = F.log_softmax(model.lm_head(hs[a:a + 512]).float(), -1)
            p = lp.exp()
            ent.append(-(p * lp).sum(-1)); fis.append(1 - (p * p).sum(-1))
            top2 = p.topk(2, -1).values; mar.append(top2[:, 0] - top2[:, 1])
            del lp, p
        res.append({"entropy": torch.cat(ent).cpu(), "fisher": torch.cat(fis).cpu(), "margin": torch.cat(mar).cpu()})
        del hs
    return res


def job_forq(cfg):
    dev = DEV
    set_seed(0)
    model, tok = load_model(cfg["model"])
    snap = snapshot_weights(model)
    test = load_gsm8k("test")
    train = load_gsm8k("train")
    if cfg.get("n_test"):
        test = test[: cfg["n_test"]]
    prompts = [gsm_prompt(tok, r["question"]) for r in test]
    golds = [gold_answer(r["answer"]) for r in test]
    max_new = cfg.get("max_new", 1024)
    wt = eval_windows_wikitext(tok, 2048)[: cfg.get("max_eval_windows")]

    def eval_model(tag, extra):
        t = time.time()
        enc, outs = generate_batched(model, tok, prompts, dev, max_new)
        texts = [tok.decode(o, skip_special_tokens=True) for o in outs]
        preds = [extract_answer(x) for x in texts]
        corr = [p is not None and g is not None and abs(p - g) < 1e-6 for p, g in zip(preds, golds)]
        ntoks = [len(o) for o in outs]
        eos = eos_ids(tok)
        trunc = [len(o) >= max_new and o[-1] not in eos for o in outs]
        p_wt, n_wt = eval_ppl(model, wt, dev)
        row = {"tag": tag, "acc": float(np.mean(corr)), "n": len(corr), "mean_tokens": float(np.mean(ntoks)),
               "tokens_per_correct": float(sum(ntoks) / max(1, sum(corr))), "trunc_rate": float(np.mean(trunc)),
               "ppl_wikitext2": p_wt, "gen_s": time.time() - t, **extra}
        append_jsonl("results.jsonl", row)
        torch.save({"outs": outs, "correct": corr, "preds": preds, "nll_wt": n_wt}, os.path.join(OUT, f"gen_{tag}.pt"))
        log(f"RESULT {tag}: acc={row['acc']:.4f} tok={row['mean_tokens']:.1f} wt2={p_wt:.3f}")
        return enc, outs, corr

    enc, fp_outs, fp_corr = eval_model("bf16", {"method": "bf16"})
    fp_stats = token_stats(model, [enc[i] + fp_outs[i] for i in range(len(enc))], dev)

    # ---- on-policy calibration traces (sampled at deployment temperature) ----
    rng = random.Random(0)
    tr_idx = rng.sample(range(len(train)), cfg.get("n_traces", 1200))
    tr_prompts = [gsm_prompt(tok, train[i]["question"]) for i in tr_idx]
    tenc, touts = generate_batched(model, tok, tr_prompts, dev, cfg.get("trace_max_new", 768), sample=True, seed=1234)
    budget = cfg.get("nsamples", 128) * cfg.get("seqlen", 2048)
    seqs, tot = [], 0
    for e, o in zip(tenc, touts):
        s = e + o
        if tot + len(s) > budget:
            s = s[: budget - tot]
        if len(s) < 16:
            break
        seqs.append(s); tot += len(s)
        if tot >= budget:
            break
    log(f"on-policy calibration: {len(seqs)} sequences, {tot} tokens")
    st = token_stats(model, seqs, dev)
    allw = {k: torch.cat([x[k] for x in st]) for k in ("fisher", "margin")}

    def norm_w(w):
        w = w.double() / w.double().mean()
        w = w.clamp_min(0.01)
        return (w / w.mean()).float()

    wf = norm_w(allw["fisher"])
    wm = norm_w(1 - allw["margin"])
    g = torch.Generator().manual_seed(1)
    wr = wf[torch.randperm(wf.numel(), generator=g)]

    def split(w):
        out, o = [], 0
        for s in seqs:
            out.append(w[o:o + len(s)]); o += len(s)
        return out

    onp = [torch.tensor(s) for s in seqs]
    c4cal = calib_c4(tok, cfg.get("nsamples", 128), cfg.get("seqlen", 2048), seed=0)
    calib_variants = {"c4": (c4cal, None), "onpolicy": (onp, None), "forq_fisher": (onp, split(wf)),
                      "random_perm": (onp, split(wr)), "margin_c08": (onp, split(wm))}
    PROV["calib"] = {"onpolicy_tokens": tot, "onpolicy_seqs": len(seqs),
                     "fisher_w_stats": [float(wf.min()), float(wf.median()), float(wf.max())],
                     "margin_w_stats": [float(wm.min()), float(wm.median()), float(wm.max())],
                     "onpolicy_sha256": hashlib.sha256(json.dumps(seqs).encode()).hexdigest()}
    dump_json("calib_info.json", PROV["calib"])
    for bits, name in cfg["runs"]:
        samples, tw = calib_variants[name]
        if True:
            t = time.time()
            sequential_quantize(model, samples, lambda li, names, mods, H: gptq_group(
                mods, H, [[bits] * m.out_features for m in mods], group=128), dev, token_weights=tw)
            qt = time.time() - t
            tag = f"gptq_w{bits}g128_{name}"
            _, q_outs, q_corr = eval_model(tag, {"method": "gptq", "bits": bits, "calib": name, "quant_s": qt})
            # flip audit (SEA-lite) and first-divergence audit (X-B / FORQ-H1)
            harmful = sum(1 for a, b in zip(fp_corr, q_corr) if a and not b)
            helpful = sum(1 for a, b in zip(fp_corr, q_corr) if b and not a)
            pct, ent_at = [], []
            for i in range(len(fp_outs)):
                a, b = fp_outs[i], q_outs[i]
                d = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
                if d is None:
                    if len(a) == len(b):
                        continue
                    d = min(len(a), len(b))
                    if d >= len(a):
                        continue
                e = fp_stats[i]["entropy"][len(enc[i]) - 1:len(enc[i]) - 1 + len(a)]  # entropy of dist. predicting a[j]
                pct.append(float((e < e[d]).float().mean()))
                ent_at.append(float(e[d]))
            div = {"n_diverged": len(pct), "frac_top20_entropy": float(np.mean([p >= 0.8 for p in pct])) if pct else None,
                   "mean_entropy_percentile": float(np.mean(pct)) if pct else None,
                   "median_entropy_at_div": float(np.median(ent_at)) if ent_at else None}
            append_jsonl("audit.jsonl", {"tag": tag, "harmful_flips": harmful, "helpful_flips": helpful,
                                         "net": helpful - harmful, **div})
            log(f"AUDIT {tag}: harmful={harmful} helpful={helpful} {div}")
            restore_weights(model, snap)
    finish({"job": "forq", "cfg": cfg})


# ==============================================================================================
# JOB kv — KV-cache quantization through a custom attention function (exact causal emulation)
#   Tokens of the query's own block (B tokens) stay FP (KIVI-style residual window); tokens of
#   completed earlier blocks are read from the quantized cache. Identical policy for all methods.
# ==============================================================================================
KVCFG = {"k": "fp", "v": "fp", "bits": 4, "B": 128, "k_hi": 8}


def _q_tok(x, bits):
    """per-token (last dim group) asym quant, fp16 scale. x [..., d]"""
    sh = x.shape
    x2 = x.reshape(-1, sh[-1]).float()
    maxq = torch.full((x2.shape[0], 1), 2.0 ** bits - 1, device=x.device)
    s, z = qparams(x2, maxq)
    return qdq(x2, s, z, maxq).reshape(sh)


def _q_tok_bits(x, bits_vec):
    """per-token quant with per-token bit width; x [N, d], bits_vec [N]"""
    maxq = (2.0 ** bits_vec.float().view(-1, 1)) - 1
    s, z = qparams(x.float(), maxq)
    return qdq(x.float(), s, z, maxq)


def _blocks(T, B):
    return T // B  # number of complete blocks


def kv_quant(x, method, bits, B, k_hi):
    """x [b, h, T, d] -> quantized copy (only complete blocks matter; tail returned unchanged)."""
    if method == "fp":
        return x
    b, h, T, d = x.shape
    nb = _blocks(T, B)
    out = x.float().clone()
    if nb == 0:
        return out.to(x.dtype)
    xb = x[:, :, : nb * B].float().reshape(b, h, nb, B, d)
    if method == "tok":
        q = _q_tok(xb, bits)
    elif method == "chan":       # per-channel over the B tokens of each completed block (KIVI keys)
        q = _q_tok(xb.transpose(-1, -2), bits).transpose(-1, -2)
    elif method in ("sd", "sdc"):  # first-order sigma-delta (error feedback) along the token axis
        # sd : plain error feedback.  sdc: feedback clipped per element to half the current token's plain step.
        # Both explode on K (not on V): heavy-tailed attention-score errors hijack the softmax
        # (see experiments/KV_SD_MECHANISM.md); sdc was the test of the (rejected) sink-propagation hypothesis.
        flat = x[:, :, : nb * B].float()
        e = torch.zeros_like(flat[:, :, 0])
        qs = torch.empty_like(flat)
        maxq = 2.0 ** bits - 1
        for t in range(flat.shape[2]):
            xt = flat[:, :, t]
            if method == "sdc":
                hs = (xt.amax(-1, keepdim=True).clamp_min(0) - xt.amin(-1, keepdim=True).clamp_max(0)) / (2 * maxq)
                e = torch.maximum(torch.minimum(e, hs), -hs)
            u = xt + e
            qt = _q_tok(u, bits)
            e = u - qt
            qs[:, :, t] = qt
        q = qs.reshape(b, h, nb, B, d)
    elif method == "dct":        # orthonormal DCT-II along tokens per block; k_hi low-freq rows at 8 bit
        D = _dct_matrix(B, x.device)
        c = torch.einsum("ij,bhnjd->bhnid", D, xb)
        bitsv = torch.full((B,), float(bits), device=x.device); bitsv[:k_hi] = 8
        cq = _q_tok_bits(c.permute(0, 1, 2, 3, 4).reshape(-1, d), bitsv.repeat(b * h * nb)).reshape(c.shape)
        q = torch.einsum("ji,bhnjd->bhnid", D, cq)
    elif method == "topk":       # control: keep k_hi largest-norm tokens of each block at 8 bit
        nrm = xb.norm(dim=-1)                                   # [b,h,nb,B]
        top = nrm.topk(k_hi, dim=-1).indices
        bitsv = torch.full_like(nrm, float(bits)).scatter_(-1, top, 8.0)
        q = _q_tok_bits(xb.reshape(-1, d), bitsv.reshape(-1)).reshape(xb.shape)
    else:
        raise ValueError(method)
    out[:, :, : nb * B] = q.reshape(b, h, nb * B, d)
    return out


_DCT = {}


def _dct_matrix(B, dev):
    key = (B, str(dev))
    if key not in _DCT:
        n = torch.arange(B, dtype=torch.float64)
        k = n.view(-1, 1)
        M = torch.cos(math.pi * (n + 0.5) * k / B) * math.sqrt(2.0 / B)
        M[0] /= math.sqrt(2.0)
        _DCT[key] = M.float().to(dev)
    return _DCT[key]


def kv_avg_bits(method, bits, B, k_hi, d):
    over = 32.0 / (d if method != "chan" else B)
    if method == "fp":
        return 16.0
    if method in ("tok", "chan", "sd", "sdc"):
        return bits + over
    if method == "dct":
        return (k_hi * 8 + (B - k_hi) * bits) / B + over
    if method == "topk":
        return (k_hi * 8 + (B - k_hi) * bits) / B + over + k_hi * math.ceil(math.log2(B)) / (B * d)
    raise ValueError(method)


def qkv_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    c = KVCFG
    B = c["B"]
    bq, H, T, d = query.shape
    Hkv = key.shape[1]
    rep = H // Hkv
    if scaling is None:
        scaling = d ** -0.5
    kq = kv_quant(key, c["k"], c["bits"], B, c["k_hi"]).to(query.dtype)
    vq = kv_quant(value, c["v"], c["bits"], B, c["k_hi"]).to(query.dtype)
    K, V = key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1)
    Kq, Vq = kq.repeat_interleave(rep, 1), vq.repeat_interleave(rep, 1)
    pos = torch.arange(T, device=query.device)
    blk = pos // B
    out = torch.empty((bq, H, T, d), device=query.device, dtype=query.dtype)
    CH = c.get("qchunk", 512)
    for s in range(0, T, CH):
        e = min(T, s + CH)
        qc = query[:, :, s:e].float()
        sq = torch.matmul(qc, Kq.float().transpose(-1, -2)) * scaling
        sf = torch.matmul(qc, K.float().transpose(-1, -2)) * scaling
        old = (blk[None, :] < blk[s:e, None])                  # [q, k] use quantized cache
        causal = (pos[None, :] <= pos[s:e, None])
        sc = torch.where(old, sq, sf).masked_fill(~causal, float("-inf"))
        P = torch.softmax(sc, -1)
        Pq = P * old
        o = torch.matmul(Pq, Vq.float()) + torch.matmul(P - Pq, V.float())
        out[:, :, s:e] = o.to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_qkv():
    from transformers import AttentionInterface
    AttentionInterface.register("qkv", qkv_attention)
    try:
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import sdpa_mask
        AttentionMaskInterface.register("qkv", sdpa_mask)
    except Exception:
        pass


def token_nll(lm, hs, tgt, chunk=1024):
    """per-token NLL of tgt given hidden states hs [T, d] (memory-safe: logits computed in chunks, fp32 softmax)."""
    out = []
    for a in range(0, hs.shape[0], chunk):
        lp = F.log_softmax(lm(hs[a:a + chunk]).float(), -1)
        out.append(-lp.gather(-1, tgt[a:a + chunk].unsqueeze(-1)).squeeze(-1))
        del lp
    return torch.cat(out)


@torch.no_grad()
def eval_nll_positions(model, windows, dev, bs):
    """Per-window mean NLL and per-position NLL sum (for context-length analysis)."""
    nll_w, pos_sum = [], None
    lm = model.lm_head
    for i in range(0, len(windows), bs):
        x = torch.stack(windows[i:i + bs]).to(dev)
        hs = model.model(x).last_hidden_state
        for r in range(x.shape[0]):
            nll = token_nll(lm, hs[r, :-1], x[r, 1:]).double()
            nll_w.append(float(nll.mean()))
            pos_sum = nll.cpu() if pos_sum is None else pos_sum + nll.cpu()
    return nll_w, (pos_sum / len(windows)).tolist()


def job_kv(cfg):
    dev = DEV
    set_seed(0)
    register_qkv()
    model, tok = load_model(cfg["model"], attn="qkv")
    seqlen = cfg.get("seqlen", 2048)
    wins = eval_windows_wikitext(tok, seqlen)
    if cfg.get("max_windows"):
        wins = wins[: cfg["max_windows"]]
    d = model.config.head_dim if getattr(model.config, "head_dim", None) else model.config.hidden_size // model.config.num_attention_heads
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 8
    bs = cfg.get("bs") or max(1, int((16 if mem > 80 else 4 if mem > 20 else 2) * 2048 / seqlen))
    log(f"kv job: {len(wins)} windows x {seqlen}, bs={bs}, head_dim={d}")
    ref = None
    confs = [("fp", "fp", 16)] + [tuple(c) for c in cfg["configs"] if not (c[0] == "fp" and c[1] == "fp")]
    for (km, vm, bits) in confs:
        # sigma-delta runs a T-step recurrence per layer; its cost is kernel-launch bound and independent of the
        # batch, so SD configs use a 4x batch with 4x smaller query chunks (same attention memory, ~4x faster).
        sd = bool({"sd", "sdc"} & {km, vm})
        bs_c = bs * 4 if sd else bs
        KVCFG.update({"k": km, "v": vm, "bits": bits, "B": cfg.get("B", 128), "k_hi": cfg.get("k_hi", 8),
                      "qchunk": 128 if sd else 512})
        t = time.time()
        nll_w, pos = eval_nll_positions(model, wins, dev, bs_c)
        ppl = math.exp(float(np.mean(nll_w)))
        tag = f"K{km}_V{vm}_b{bits}"
        row = {"tag": tag, "k": km, "v": vm, "bits": bits, "B": KVCFG["B"], "k_hi": KVCFG["k_hi"],
               "seqlen": seqlen, "ppl": ppl, "k_avg_bits": kv_avg_bits(km, bits, KVCFG["B"], KVCFG["k_hi"], d),
               "v_avg_bits": kv_avg_bits(vm, bits, KVCFG["B"], KVCFG["k_hi"], d), "s": time.time() - t}
        if ref is None and km == "fp" and vm == "fp":
            ref = nll_w
        elif ref is not None:
            row["vs_fp"] = paired_bootstrap(ref, nll_w)
        append_jsonl("results.jsonl", row)
        torch.save({"nll_w": nll_w, "pos_mean_nll": pos}, os.path.join(OUT, f"kv_{tag}.pt"))
        log(f"RESULT {tag}: ppl={ppl:.4f} ({row['s']:.0f}s)")
    # sanity: custom attention with fp/fp must match sdpa
    if cfg.get("sdpa_check", True):
        model.set_attn_implementation("sdpa")
        p_sdpa = eval_ppl(model, wins[: min(8, len(wins))], dev, return_per_window=False)
        model.set_attn_implementation("qkv")
        KVCFG.update({"k": "fp", "v": "fp"})
        nl, _ = eval_nll_positions(model, wins[: min(8, len(wins))], dev, 1)
        append_jsonl("results.jsonl", {"tag": "sanity_sdpa_vs_qkv_fp", "ppl_sdpa": p_sdpa,
                                       "ppl_qkv_fp": math.exp(float(np.mean(nl)))})
    finish({"job": "kv", "cfg": cfg})


# ==============================================================================================
# JOB cnrg — pairwise interactions between quantized blocks (CPU). Prefix-cached exact evaluation.
# ==============================================================================================
def job_cnrg(cfg):
    dev = "cpu"
    torch.set_num_threads(os.cpu_count())
    set_seed(0)
    model, tok = load_model(cfg["model"], dtype=torch.float32, device="cpu", attn="sdpa")
    L = len(decoder_layers(model))
    seqlen, nw = cfg.get("seqlen", 512), cfg.get("n_windows", 16)
    sets = {"A_c4": eval_windows_c4(tok, seqlen, nsamples=nw)[:nw], "B_wt2": eval_windows_wikitext(tok, seqlen)[:nw]}
    layers = decoder_layers(model)
    fpw = {(li, n): get_sub(l, n).weight.data.clone() for li, l in enumerate(layers) for n in LINEAR_NAMES}
    qw = {k: rtn_quantize_weight(w, [cfg.get("bits", 3)] * w.shape[0], 128).to(w.dtype) for k, w in fpw.items()}
    caches = {}
    with torch.no_grad():
        for sname, wins in sets.items():
            x = torch.stack(wins)
            st = capture_layer0_inputs(model, [x], dev)        # batch of all windows as one sample
            hs, kw = st[0][0], st[0][1]
            per = [hs]
            for l in layers:
                hs = run_layer(l, hs, kw)
                per.append(hs)
            caches[sname] = (per, kw, x)

    def set_q(blocks, on):
        for li in blocks:
            for n in LINEAR_NAMES:
                get_sub(layers[li], n).weight.data.copy_(qw[(li, n)] if on else fpw[(li, n)])

    @torch.no_grad()
    def nll_of(blocks):
        res = {}
        start = min(blocks) if blocks else L
        set_q(blocks, True)
        for sname, (per, kw, x) in caches.items():
            hs = per[start]
            for li in range(start, L):
                hs = run_layer(layers[li], hs, kw)
            hs = model.model.norm(hs)
            tot = 0.0
            for r in range(x.shape[0]):
                tot += float(token_nll(model.lm_head, hs[r, :-1], x[r, 1:]).mean())
            res[sname] = tot / x.shape[0]
        set_q(blocks, False)
        return res

    for item in cfg["items"]:
        t = time.time()
        r = nll_of(list(item))
        append_jsonl("results.jsonl", {"blocks": list(item), **r, "s": time.time() - t})
        log(f"RESULT {list(item)}: {r} ({time.time() - t:.0f}s)")
    finish({"job": "cnrg", "cfg": {k: v for k, v in cfg.items() if k != "items"}, "n_items": len(cfg["items"])})


SPLIT_KEY = {"wq": "variants", "forq": "runs", "kv": "configs"}


def main():
    PROV["start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log("device:", json.dumps(device_info()))
    key = SPLIT_KEY.get(CFG["job"])
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    wid = os.environ.get("QLAB_WORKER")
    big = ngpu == 1 and torch.cuda.get_device_properties(0).total_memory / 2**30 > 80
    if key and wid is None and (ngpu > 1 or big) and len(CFG[key]) > 1 and "_SELF_SRC" in globals():
        per_gpu = CFG.get("big_gpu_workers", 1) if big else 1
        nw = min(ngpu * per_gpu, len(CFG[key]))
        if nw <= 1:
            nw = 0
    else:
        nw = 0
    if nw:
        path = "/tmp/qlab_job_self.py"
        with open(path, "w") as fh:
            fh.write(globals()["_SELF_SRC"])
        procs = []
        for i in range(nw):
            env = dict(os.environ, QLAB_WORKER=str(i), QLAB_NWORKERS=str(nw), CUDA_VISIBLE_DEVICES=str(i % ngpu),
                       QLAB_OUT=os.path.join(OUT, f"w{i}"))
            procs.append(subprocess.Popen([sys.executable, path], env=env))
            log(f"spawned worker {i}/{nw} for {CFG[key][i::nw]}")
        rcs = [p.wait() for p in procs]
        log(f"workers finished rc={rcs}")
        finish({"job": CFG["job"], "cfg": CFG, "workers": nw, "worker_rc": rcs})
        if any(rcs):
            raise SystemExit(f"worker failure rc={rcs}")
        return
    if wid is not None:
        i, n = int(wid), int(os.environ["QLAB_NWORKERS"])
        CFG[key] = CFG[key][i::n]
        PROV["worker"] = [i, n]
    {"wq": job_wq, "forq": job_forq, "kv": job_kv, "cnrg": job_cnrg,
     "speed": lambda c: globals()["job_speed"](c)}[CFG["job"]](CFG)
