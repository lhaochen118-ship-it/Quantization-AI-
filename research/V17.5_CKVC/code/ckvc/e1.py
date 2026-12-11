"""V17.5 wave-1 mechanism job (packages E00 + E01 + E02 + E03 share one trace pass; deviation D-175-02).

Per (model, seed): real LLM forward on C4 validation documents, capture post-RoPE Q/K/V, then for every layer, KV head
and a fixed set of tiles (B tokens, KIVI-style fixed grids) measure:
  E00  capture/SDPA parity, finite values, pack/unpack roundtrip, causal suffix invariance of the encoder, byte ledger
  E01  exact signed factorial of the RTN read error (Kq, Vq, interaction, cross-term), projection ceiling rho and the
       transfer of continuous (infinite-precision) compensation to future queries
  E02  CKVC-G (legal +-1 code search, target R) vs RTN, V-only, shuffled-R, wrong-sign, ridge-round (exact-grid
       attention-matching adaptation), ridge-round+CD, oracle (diagnostic)
  E03  proxy sources prefix / dictionary / key-probe / mix, guard statistics (fit/val split of proxies)
Future queries are NEVER used to encode (except the variant labelled `oracle`, DIAGNOSTIC)."""
import os, sys, json, time, math, random, traceback
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "..", "shared"))
from ckvc import quant, solve, capture  # noqa: E402
import lmio  # noqa: E402

VARIANTS = ["rtn", "ck_prefix", "ck_dict", "ck_key", "ck_mix", "vonly_mix", "shuf_mix", "wsign_mix", "am_mix",
            "amcd_mix", "ck_gfit", "oracle", "kq_mix", "kq_ck_mix"]
KQ_VARIANTS = {"kq_mix", "kq_ck_mix"}   # zero-byte KEY-side baseline (O2): query-aware K codes; evaluated on their own K
EVSETS = ["near", "far", "sharp", "oev"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_rows(q, k, heads, pos, lim_mode, t):
    """rows ordered head-major. lim: 'cf' -> counterfactual full cache up to t; 'causal' -> position p reads 0..p"""
    rows = torch.cat([q[h, pos] for h in heads], 0)
    if lim_mode == "cf":
        lim = torch.full((rows.shape[0],), t, dtype=torch.long)
    else:
        lim = (pos + 1).repeat(len(heads))
    hid = torch.arange(len(heads)).repeat_interleave(len(pos))
    return rows, lim, hid


def run(cfg):
    t_start = time.time()
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(cfg.get("threads", os.cpu_count() or 4))
    dev = "cuda" if (cfg.get("device") == "cuda" and torch.cuda.is_available()) else "cpu"
    meta = {"cfg": cfg, "env": lmio.env_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    attn = capture.register()
    model, tok, prov = lmio.load_model(cfg["model"], dtype=cfg.get("dtype", "float32"), device=dev, attn=attn)
    meta["model"] = prov
    log("model", prov)
    T, Bt = cfg["seqlen"], cfg["tile"]
    docs = lmio.c4_docs("validation", cfg["n_docs"], T, tok, seed, max_scan=cfg.get("max_scan", 46000))
    meta["doc_source"] = "c4-validation single documents >= seqlen"
    if len(docs) < cfg["n_docs"]:
        extra = lmio.concat_docs("validation", cfg["n_docs"] - len(docs), T, tok, seed + 1000,
                                 max_scan=cfg.get("max_scan", 46000), exclude=[d[0] for d in docs])
        docs += [(h, ids) for h, ids, _ in extra]
        meta["doc_source"] += f"; {len(extra)} concatenated windows (not enough long docs)"
    meta["doc_hashes"] = [d[0] for d in docs]
    dict_docs = lmio.concat_docs("train", cfg["n_dict_docs"], cfg.get("dict_len", 1024), tok, seed + 7)
    meta["dict_hashes"] = [d[0] for d in dict_docs]
    log("docs", len(docs), "dict", len(dict_docs))

    L = model.config.num_hidden_layers
    layers = cfg.get("layers") or list(range(L))
    # --- query dictionary from train documents (frozen before any eval doc is seen)
    bank = {l: [] for l in layers}
    gen = torch.Generator().manual_seed(seed + 11)
    for h, ids, _ in dict_docs:
        cap, scaling, _ = capture.run(model, ids)
        for l in layers:
            qq = cap[l]["q"]
            pos = torch.randperm(qq.shape[1] - 16, generator=gen)[: cfg["dict_per_doc"]] + 16
            bank[l].append(qq[:, pos])
        del cap
    bank = {l: torch.cat(v, 1) for l, v in bank.items()}   # [hq, Nd, d]
    # W_O Gram per head for post-projection error
    attn_mods = [m for m in model.modules() if hasattr(m, "o_proj") and hasattr(m, "layer_idx")]
    WO = {m.layer_idx: m.o_proj.weight.detach().float().cpu() for m in attn_mods}

    recs, feats, checks = [], [], {"parity": [], "nan": 0, "roundtrip": None, "suffix_invariance": None}
    tiles = [s for s in cfg["tiles"] if s + Bt + cfg["far_off"] + cfg["n_far"] <= T]
    meta["tiles"] = tiles
    bitpairs = [tuple(b) for b in cfg["bitpairs"]]
    W = cfg.get("window", 1)
    nll_rec = []
    for di, (dh, ids) in enumerate(docs):
        td = time.time()
        cap, scaling, nll = capture.run(model, ids, keep_o=(di == 0))
        nll_rec.append({"doc": dh, "nll_fp": float(nll.mean())})
        for l in layers:
            c = cap[l]
            if not all(torch.isfinite(c[x]).all() for x in ("q", "k", "v")):
                checks["nan"] += 1
            if di == 0:
                checks["parity"].append(capture.attn_parity(c, scaling))
            q, k, v = c["q"].to(dev), c["k"].to(dev), c["v"].to(dev)
            hq, _, d = q.shape
            hkv = k.shape[0]
            g = hq // hkv
            Wo = WO[l].to(dev)
            M = torch.stack([Wo[:, h * d:(h + 1) * d].T @ Wo[:, h * d:(h + 1) * d] for h in range(hq)])  # [hq,d,d]
            probs = []   # one per (kvh, tile)
            for kvh in range(hkv):
                heads = list(range(kvh * g, (kvh + 1) * g))
                for s in tiles:
                    e = s + Bt
                    pre_pos = torch.arange(max(0, e - cfg["n_prefix"]), e)
                    if len(pre_pos) < cfg["n_prefix"]:
                        pre_pos = torch.cat([pre_pos, pre_pos[-1:].repeat(cfg["n_prefix"] - len(pre_pos))])
                    near_pos = torch.arange(e, e + cfg["n_near"])
                    far_pos = torch.linspace(e + cfg["far_off"], T - 1, cfg["n_far"]).round().long()
                    pr, pl, ph = build_rows(q, k, heads, pre_pos.to(dev), "cf", e)
                    gsel = torch.randint(0, bank[l].shape[1], (cfg["n_dict"],), generator=gen)
                    dr = torch.cat([bank[l][h, gsel].to(dev) for h in heads], 0)
                    dl = torch.full((dr.shape[0],), e, dtype=torch.long, device=dev)
                    kt = k[kvh, s:e]
                    rn = torch.stack([q[h, pre_pos].norm(dim=-1).median() for h in heads])
                    kr = torch.cat([kt / kt.norm(dim=-1, keepdim=True).clamp_min(1e-6) * rn[i] for i in range(g)], 0)
                    kl = torch.full((kr.shape[0],), e, dtype=torch.long, device=dev)
                    nr, nl, nh = build_rows(q, k, heads, near_pos.to(dev), "causal", e)
                    fr, fl, fh = build_rows(q, k, heads, far_pos.to(dev), "causal", e)
                    mk = lambda rr, ll: solve.TileReadout(rr, k[kvh], v[kvh], ll.to(dev), scaling, s, e)
                    probs.append({"kvh": kvh, "s": s, "heads": heads, "prefix": mk(pr, pl), "dict": mk(dr, dl),
                                  "key": mk(kr, kl), "near": mk(nr, nl), "far": mk(fr, fl), "nh": nh, "fh": fh})
            P = len(probs)
            for (bk, bv) in bitpairs:
                qmax = (1 << bv) - 1
                Kh, step, zero, Vt, crtn = [], [], [], [], []
                kcs, kss, kzs, kts = [], [], [], []
                for p in probs:
                    kt_ = k[p["kvh"], p["s"]:p["s"] + Bt]
                    kc, ks, kz = quant.quant_k_tile(kt_, bk)
                    Kh.append(quant.dequant(kc, ks, kz))
                    kcs.append(kc); kss.append(ks.expand_as(kc)); kzs.append(kz.expand_as(kc)); kts.append(kt_)
                    vt = v[p["kvh"], p["s"]:p["s"] + Bt]
                    vc, vs, vz = quant.quant_v_tile(vt, bv, cfg["vgroup"])
                    step.append(vs); zero.append(vz); Vt.append(vt); crtn.append(vc)
                step, zero, Vt, crtn = map(torch.stack, (step, zero, Vt, crtn))
                S = {}
                for nm in ("prefix", "dict", "key", "near", "far"):
                    bt, r = zip(*[p[nm].quantized(Kh[i]) for i, p in enumerate(probs)])
                    S[nm] = (torch.stack(bt), torch.stack(r))
                # KEY-side zero-byte baseline: H = sum q q^T over the causal proxy rows (prefix, dict, key-probe)
                Hk = torch.stack([sum(p[nm].q.T @ p[nm].q for nm in ("prefix", "dict", "key")) for p in probs])
                kcs, kss, kzs, kts = map(torch.stack, (kcs, kss, kzs, kts))
                kc2 = solve.kswap_codes(Hk * scaling ** 2, kts, kcs, kss, kzs, (1 << bk) - 1, W)
                Kh2 = kc2 * kss + kzs
                S2 = {}
                for nm in ("prefix", "dict", "key", "near", "far"):
                    bt, r = zip(*[p[nm].quantized(Kh2[i]) for i, p in enumerate(probs)])
                    S2[nm] = (torch.stack(bt), torch.stack(r))
                massA = {nm: torch.stack([p[nm].massA for p in probs]) for nm in ("near", "far")}
                # H175-5: dispersion of the rest-context mean ybar(q) vs spread of tile values
                ydisp, vvar = {}, {}
                for nm in ("near", "far"):
                    yb = torch.stack([p[nm].ArestV / (1 - p[nm].massA[:, None]).clamp_min(1e-6) for p in probs])
                    ydisp[nm] = ((yb - yb.mean(1, keepdim=True)) ** 2).sum(-1).mean(1)
                    vvar[nm] = ((Vt - Vt.mean(1, keepdim=True)) ** 2).sum(-1).mean(1)
                AT = {nm: torch.stack([p[nm].AT for p in probs]) for nm in ("near", "far")}
                mix = (torch.cat([S[x][0] for x in ("prefix", "dict", "key")], 1),
                       torch.cat([S[x][1] for x in ("prefix", "dict", "key")], 1))
                nmix = mix[0].shape[1]
                perm = torch.randperm(nmix, generator=gen).to(dev)
                nfit = (2 * nmix) // 3
                gfit = (mix[0][:, perm[:nfit]], mix[1][:, perm[:nfit]])
                gval = (mix[0][:, perm[nfit:]], mix[1][:, perm[nfit:]])
                nn_ = S["near"][0].shape[1]
                ev_idx = torch.arange(nn_, device=dev) % 2 == 0         # near rows alternate positions (per head block)
                ofit = (S["near"][0][:, ev_idx], S["near"][1][:, ev_idx])
                cd = lambda fit, tgt: solve.cd_search(fit[0], tgt, crtn, step, zero, Vt, qmax, W, crtn,
                                                      sweeps=cfg["sweeps"])
                codes, moves = {"rtn": crtn}, {"rtn": torch.zeros(P, device=dev)}
                for nm, fit in (("ck_prefix", S["prefix"]), ("ck_dict", S["dict"]), ("ck_key", S["key"]),
                                ("ck_mix", mix), ("ck_gfit", gfit), ("oracle", ofit)):
                    codes[nm], _, moves[nm] = cd(fit, fit[1])
                codes["vonly_mix"], _, moves["vonly_mix"] = cd(mix, torch.zeros_like(mix[1]))
                codes["kq_mix"], moves["kq_mix"] = crtn, (kc2 != kcs).float().sum((1, 2))
                mix2 = (torch.cat([S2[x][0] for x in ("prefix", "dict", "key")], 1),
                        torch.cat([S2[x][1] for x in ("prefix", "dict", "key")], 1))
                codes["kq_ck_mix"], _, mv3 = cd(mix2, mix2[1])
                moves["kq_ck_mix"] = moves["kq_mix"] + mv3
                sh = torch.stack([torch.randperm(nmix, generator=gen) for _ in range(P)]).to(dev)
                codes["shuf_mix"], _, moves["shuf_mix"] = cd(mix, torch.gather(mix[1], 1, sh[:, :, None].expand_as(mix[1])))
                codes["wsign_mix"], _, moves["wsign_mix"] = cd(mix, -mix[1])
                dvr = solve.ridge_dv(mix[0], mix[1], cfg["ridge_rel"])
                codes["am_mix"] = solve.round_legal(Vt, dvr, step, zero, qmax, W, crtn)
                moves["am_mix"] = (codes["am_mix"] != crtn).float().sum((1, 2))
                codes["amcd_mix"], _, mv2 = solve.cd_search(mix[0], mix[1], codes["am_mix"], step, zero, Vt, qmax, W,
                                                            crtn, sweeps=cfg["sweeps"])
                moves["amcd_mix"] = moves["am_mix"] + mv2
                # guard statistics on the held-out proxy part (causal: proxies only)
                dvg = codes["ck_gfit"] * step + zero - Vt
                dv0 = crtn * step + zero - Vt
                gv_new = ((torch.bmm(gval[0], dvg) - gval[1]) ** 2).sum((1, 2))
                gv_rtn = ((torch.bmm(gval[0], dv0) - gval[1]) ** 2).sum((1, 2))
                # continuous compensation (infinite precision): projection ceiling and transfer
                dvc = solve.ridge_dv(mix[0], mix[1], 1e-6)
                fitres = ((torch.bmm(mix[0], dvc) - mix[1]) ** 2).sum((1, 2))
                Rmix = (mix[1] ** 2).sum((1, 2)).clamp_min(1e-30)
                # evaluation
                Mp = torch.stack([M[p["kvh"] * g:(p["kvh"] + 1) * g] for p in probs])     # [P, g, d, d]
                sharp_n = massA["near"] >= cfg["sharp_mass"]
                sharp_f = massA["far"] >= cfg["sharp_mass"]

                def ev(dv, S=S):
                    en = torch.bmm(S["near"][0], dv) - S["near"][1]
                    ef = torch.bmm(S["far"][0], dv) - S["far"][1]
                    sn, sf = (en ** 2).sum(-1), (ef ** 2).sum(-1)
                    en4, ef4 = en.view(P, g, -1, d), ef.view(P, g, -1, d)
                    wn = torch.einsum("pgnd,pgde,pgne->pgn", en4, Mp, en4).reshape(P, -1)
                    wf = torch.einsum("pgnd,pgde,pgne->pgn", ef4, Mp, ef4).reshape(P, -1)
                    oe = ~ev_idx
                    return {"near": (sn.sum(1), wn.sum(1)), "far": (sf.sum(1), wf.sum(1)),
                            "sharp": ((sn * sharp_n).sum(1) + (sf * sharp_f).sum(1),
                                      (wn * sharp_n).sum(1) + (wf * sharp_f).sum(1)),
                            "oev": (sn[:, oe].sum(1), wn[:, oe].sum(1))}
                nsharp = (sharp_n.sum(1) + sharp_f.sum(1)).tolist()
                for vn in VARIANTS:
                    dv = codes[vn] * step + zero - Vt
                    r = ev(dv, S2 if vn in KQ_VARIANTS else S)
                    for es in EVSETS:
                        a, b = r[es]
                        for i, p in enumerate(probs):
                            recs.append((dh, l, p["kvh"], p["s"], f"K{bk}V{bv}", vn, es, float(a[i]), float(b[i]),
                                         float(moves[vn][i])))
                # factorial (RTN) and continuous-transfer features
                for es in ("near", "far"):
                    bt, R = S[es]
                    bdv = torch.bmm(bt, dv0)
                    adv = torch.bmm(AT[es], dv0)
                    ec = torch.bmm(bt, dvc) - R
                    SK = (R ** 2).sum((1, 2)); SV = (adv ** 2).sum((1, 2)); SB = (bdv ** 2).sum((1, 2))
                    SKV = ((bdv - R) ** 2).sum((1, 2)); X = -2 * (bdv * R).sum((1, 2))
                    SC = (ec ** 2).sum((1, 2))
                    SI = ((bdv - adv) ** 2).sum((1, 2))
                    for i, p in enumerate(probs):
                        feats.append({"doc": dh, "layer": l, "kvh": p["kvh"], "s": p["s"], "bp": f"K{bk}V{bv}",
                                      "set": es, "SK": float(SK[i]), "SV": float(SV[i]), "SBdV": float(SB[i]),
                                      "SKV": float(SKV[i]), "cross": float(X[i]), "SI": float(SI[i]),
                                      "S_cont": float(SC[i]), "massA": float(massA[es][i].mean()),
                                      "rho_fit": float(1 - fitres[i] / Rmix[i]), "gv_new": float(gv_new[i]),
                                      "gv_rtn": float(gv_rtn[i]), "nsharp": nsharp[i],
                                      "ybar_disp": float(ydisp[es][i]), "vt_var": float(vvar[es][i])})
            del probs
        del cap
        log(f"doc {di + 1}/{len(docs)} {time.time() - td:.0f}s recs={len(recs)}")
        if time.time() - t_start > cfg.get("time_budget_s", 1e9):
            meta["truncated"] = f"time budget hit after {di + 1} docs"
            break
    # E00 encoder checks (codes of a tile never depend on suffix rows: proxies are built from positions < e only)
    kc, _, _ = quant.quant_k_tile(torch.randn(Bt, 16), 3)
    checks["roundtrip"] = quant.unpack(quant.pack(kc.long(), 3), 3, kc.numel()) == kc.long().reshape(-1).tolist()
    checks["suffix_invariance"] = "by construction: proxy rows use positions < tile end and train-dictionary only; " \
                                  "unit test test_ckvc.test_suffix_invariance"
    checks["parity_max"] = max([x for x in checks["parity"] if x is not None] or [float("nan")])
    meta["checks"] = checks
    meta["bytes_per_tile_head"] = {f"K{a}V{b}": quant.tile_bytes(Bt, d, a, b, cfg["vgroup"]) for a, b in bitpairs}
    meta["nll_fp"] = nll_rec
    meta["elapsed_s"] = round(time.time() - t_start, 1)
    import pandas as pd
    cols = ["doc", "layer", "kvh", "s", "bp", "variant", "set", "sse", "sse_wo", "moves"]
    pd.DataFrame(recs, columns=cols).to_parquet(os.path.join(out, "e02_records.parquet"))
    pd.DataFrame(feats).to_parquet(os.path.join(out, "e01_features.parquet"))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)
    log("DONE", meta["elapsed_s"], "s")
    return meta


DEFAULT = {"seqlen": 2048, "tile": 64, "tiles": [0, 256, 640, 1024, 1408], "n_prefix": 64, "n_dict": 64,
           "n_near": 256, "n_far": 64, "far_off": 512, "bitpairs": [[2, 2], [2, 3], [3, 3]], "vgroup": 32,
           "window": 1, "sweeps": 3, "ridge_rel": 1e-3, "sharp_mass": 0.2, "n_docs": 8, "n_dict_docs": 4,
           "dict_len": 1024, "dict_per_doc": 64}

if __name__ == "__main__":
    cfg = dict(DEFAULT)
    cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        print("CKVC_JOB_FAILED", flush=True)
        sys.exit(2)
