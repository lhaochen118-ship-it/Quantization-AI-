"""V17.5 package E04: real streaming end-to-end evaluation of a quantized KV cache (append-only, KIVI semantics).

Cache semantics (exact, per layer and KV head; B = tile):
  tile t = [s, e), s = tB, e = s + B. The tile is OPEN while it holds < B tokens and is kept in full precision.
  It CLOSES at the moment the token at position e-1 is appended: its K and V are encoded on fixed grids (quant.py),
  the FP copy is no longer read, and every query at position p >= e reads the dequantized tile. Queries at positions
  p in [s, e) read the FP keys/values s..p of their own (open) tile. Equivalently: query p reads key j quantized iff
  j < B*floor(p/B), FP iff B*floor(p/B) <= j <= p.
  The encoder of tile t sees only positions < e (proxy queries, keys and values of the cache at close time), so the
  result is identical whether the document is fed in one pass, in chunks of B, or token by token (validated in
  test_e4). The default teacher-forced path feeds the whole document in one pass (fast) and closes tiles in order
  inside each layer before computing that layer's attention; free-running decode feeds one token at a time.

Encoders for closed tiles (cfg["methods"]):
  bf16          no quantization (FP reference; the model itself runs in cfg["dtype"], default float32)
  rtn           KIVI RTN: K per-channel affine over the tile, V per-token affine in channel groups, fp16 scale/zero
  ckvc_prefix   K = RTN; V codes by solve.cd_search (legal +-1 around RTN, `window`, `sweeps`) with target R from
                causal proxy rows = queries of the last n_prefix positions <= e-1, all query heads of the GQA group,
                read counterfactually against the cache at close time (keys < e; earlier tiles already quantized;
                this tile's K quantized)
  vonly_prefix  same proxies, target 0 (Value-only error minimisation; control)
  ckvc_mix      as ckvc_prefix, proxy rows = prefix + dictionary + key-probe (= E02 ck_mix): n_dict query rows per head
                from a bank of queries captured on C4-train documents before any eval document (deterministic draw
                per (layer, tile)), and the tile's own FP keys rescaled to the median prefix-query norm per head;
                all rows read keys < e. MI-175-4: e2e NLL follows the far-query error, which prefix alone overfits.
Metrics: per document and method NLL (all positions; positions >= B, i.e. queries that read >= 1 closed tile),
dNLL vs bf16, exact byte ledger (quant.tile_bytes for closed tiles + FP open tile at 2 bytes/elt), encoder stats.
Greedy check: on greedy_docs documents, prefix greedy_prefix tokens, greedy_new tokens decoded with the streaming
cache (one token per forward, cache state kept), agreement with bf16 greedy and NLL of the bf16 continuation."""
import os, sys, json, time, math, random, traceback
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "..", "shared"))
from ckvc import quant, solve  # noqa: E402
import lmio  # noqa: E402

METHODS = ("bf16", "rtn", "ckvc_prefix", "vonly_prefix", "ckvc_mix", "ckvc_mixg")
ATTN_NAME = "ckvc_stream"
_RUN = {"stream": None, "mode": "stream"}     # mode 'sdpa' -> plain SDPA (parity reference)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------- streaming cache
class _Layer:
    def __init__(self):
        self.n, self.nc = 0, 0                      # tokens appended, closed tiles
        self.q = self.kf = self.vf = self.km = self.vm = None
        self.kcodes, self.vcodes = [], []           # per closed tile [hkv, B, d] uint8 (keep_codes only)


class Stream:
    """Per-document streaming KV state for every layer. kf/vf: FP K/V as appended; km/vm: what a later query reads
    (dequantized for closed tiles, FP for the open tile). FP of a closed tile is read only by queries of that same
    tile, which in true streaming were processed before it closed (one-pass mode computes them in the same call)."""

    def __init__(self, method, bits=None, tile=64, vgroup=32, n_prefix=64, window=1, sweeps=3, keep_codes=False,
                 bank=None, n_dict=64, dict_seed=0, capture_q=False, guard_tau=None):
        assert method in METHODS, method
        assert method == "bf16" or bits is not None
        self.method, self.B, self.vgroup = method, tile, vgroup
        self.bk, self.bv = (bits if bits is not None else (None, None))
        self.n_prefix, self.window, self.sweeps, self.keep_codes = n_prefix, window, sweeps, keep_codes
        self.bank, self.n_dict, self.dict_seed, self.capture_q = bank, n_dict, dict_seed, capture_q
        self.guard_tau = guard_tau      # ckvc_mixg: freeze tokens whose max proxy attention prob > tau (D-175-19)
        assert not method.startswith("ckvc_mix") or bank is not None, "ckvc_mix needs a query bank"
        self.n = 0
        self.L = {}
        self.tile_log = []      # per (layer, tile): obj_rtn/obj_new/moves per KV head (proxy objective)
        self.enc_s = 0.0
        self.attn_s = 0.0

    @property
    def needs_q(self):
        return self.capture_q or self.method in ("ckvc_prefix", "vonly_prefix", "ckvc_mix", "ckvc_mixg")

    def truncate(self, n):
        """Roll back to the first n tokens. Exact: a tile closed at e <= n depends only on positions < e."""
        B = self.B
        for st in self.L.values():
            for a in ("q", "kf", "vf", "km", "vm"):
                x = getattr(st, a)
                if x is not None:
                    setattr(st, a, x[:, :n].contiguous())
            st.n, st.nc = n, min(st.nc, n // B)
            # a tile that closed at e > n is reopened: restore FP for it in the read copy
            if st.km is not None and st.nc * B < n:
                st.km[:, st.nc * B:n] = st.kf[:, st.nc * B:n]
                st.vm[:, st.nc * B:n] = st.vf[:, st.nc * B:n]
            st.kcodes, st.vcodes = st.kcodes[:st.nc], st.vcodes[:st.nc]
        self.tile_log = [r for r in self.tile_log if r["e"] <= n]
        self.n = n

    # --- encoder -------------------------------------------------------------------------------------------
    def _close(self, l, st, t0, t1, scaling):
        if self.method == "bf16":
            return
        tt = time.time()
        B = self.B
        s0, e1 = t0 * B, t1 * B
        hkv, _, d = st.kf.shape
        nt = t1 - t0
        g = min(self.vgroup, d)
        assert d % g == 0
        kt = st.kf[:, s0:e1].reshape(hkv, nt, B, d)
        kc, ks, kz = quant._affine(kt, self.bk, 2)              # == quant.quant_k_tile per (head, tile)
        khat = kc * ks + kz
        vt = st.vf[:, s0:e1].reshape(hkv, nt, B, d // g, g)
        vc, vs, vz = quant._affine(vt, self.bv, 4)              # == quant.quant_v_tile per (head, tile)
        vs = vs.expand_as(vt).reshape(hkv, nt, B, d)
        vz = vz.expand_as(vt).reshape(hkv, nt, B, d)
        vc = vc.reshape(hkv, nt, B, d)
        if self.method == "rtn":
            st.km[:, s0:e1] = khat.reshape(hkv, nt * B, d)
            st.vm[:, s0:e1] = (vc * vs + vz).reshape(hkv, nt * B, d)
            if self.keep_codes:
                for i in range(nt):
                    st.kcodes.append(kc[:, i].to(torch.uint8)); st.vcodes.append(vc[:, i].to(torch.uint8))
            self.enc_s += time.time() - tt
            return
        hq = st.q.shape[0]
        gq = hq // hkv
        qmax = (1 << self.bv) - 1
        for i in range(nt):                                     # sequential: tile t's cache contains tiles < t
            s = s0 + i * B
            e = s + B
            pre = torch.arange(max(0, e - self.n_prefix), e, device=st.q.device)
            BT, R = [], []
            if self.method in ("ckvc_mix", "ckvc_mixg"):
                g = torch.Generator().manual_seed(self.dict_seed * 1_000_003 + l * 100_003 + s)
                bk = self.bank[l]
                gsel = torch.randint(0, bk.shape[1], (self.n_dict,), generator=g).to(bk.device)
            for h in range(hkv):
                qh = st.q[h * gq:(h + 1) * gq]
                rows = qh[:, pre].reshape(-1, d)
                if self.method in ("ckvc_mix", "ckvc_mixg"):
                    kt = st.kf[h, s:e]
                    rn = qh[:, pre].norm(dim=-1).median(dim=1).values                         # [gq]
                    kr = (kt / kt.norm(dim=-1, keepdim=True).clamp_min(1e-6))[None] * rn[:, None, None]
                    dr = self.bank[l][h * gq:(h + 1) * gq][:, gsel].to(rows)
                    rows = torch.cat([rows, dr.reshape(-1, d), kr.reshape(-1, d)], 0)
                Kc = torch.cat([st.km[h, :s], st.kf[h, s:e]], 0)
                Vc = torch.cat([st.vm[h, :s], st.vf[h, s:e]], 0)
                lim = torch.full((rows.shape[0],), e, dtype=torch.long, device=rows.device)
                tr = solve.TileReadout(rows, Kc, Vc, lim, scaling, s, e)
                bt, r = tr.quantized(khat[h, i])
                BT.append(bt); R.append(r)
            BT, R = torch.stack(BT), torch.stack(R)
            target = torch.zeros_like(R) if self.method == "vonly_prefix" else R
            step, zero, Vt, crtn = vs[:, i], vz[:, i], st.vf[:, s:e], vc[:, i]
            frozen = (BT.amax(1) > self.guard_tau) if self.method == "ckvc_mixg" else None    # [hkv, B]
            codes, _, moves = solve.cd_search(BT, target, crtn, step, zero, Vt, qmax, self.window, crtn,
                                              sweeps=self.sweeps, frozen=frozen)
            o0 = ((torch.bmm(BT, crtn * step + zero - Vt) - target) ** 2).sum((1, 2))
            o1 = ((torch.bmm(BT, codes * step + zero - Vt) - target) ** 2).sum((1, 2))
            self.tile_log.append({"layer": l, "s": s, "e": e, "obj_rtn": o0.cpu(), "obj_new": o1.cpu(),
                                  "moves": moves.cpu(),
                                  "frozen": None if frozen is None else frozen.float().mean(1).cpu()})
            st.km[:, s:e] = khat[:, i]
            st.vm[:, s:e] = codes * step + zero
            if self.keep_codes:
                st.kcodes.append(kc[:, i].to(torch.uint8)); st.vcodes.append(codes.to(torch.uint8))
        self.enc_s += time.time() - tt

    # --- attention -----------------------------------------------------------------------------------------
    def attend(self, l, q, k, v, scaling):
        """q [hq, nq, d], k/v [hkv, nq, d] for positions n..n+nq-1 of this layer. Returns [nq, hq, dv]."""
        st = self.L.setdefault(l, _Layer())
        cdt = torch.float64 if q.dtype == torch.float64 else torch.float32
        q, k, v = q.to(cdt), k.to(cdt), v.to(cdt)
        p0, nq = st.n, q.shape[1]
        cat = lambda a, b: b.clone() if a is None else torch.cat([a, b], 1)
        st.kf, st.vf = cat(st.kf, k), cat(st.vf, v)
        st.km, st.vm = cat(st.km, k), cat(st.vm, v)
        if self.needs_q:
            st.q = cat(st.q, q)
        st.n += nq
        nc_new = st.n // self.B
        if nc_new > st.nc:
            self._close(l, st, st.nc, nc_new, scaling)
            st.nc = nc_new
        ta = time.time()
        out = self._attn(st, q, p0, scaling)
        self.attn_s += time.time() - ta
        return out

    def _attn(self, st, q, p0, scaling):
        B = self.B
        hq, nq, d = q.shape
        hkv, nk, dv = st.vf.shape
        gq = hq // hkv
        t0, t1 = p0 // B, (nk - 1) // B
        nt, base = t1 - t0 + 1, t0 * B
        nkp, nqp = (t1 + 1) * B, nt * B
        off = p0 - base
        pad = lambda x: F.pad(x, (0, 0, 0, nkp - nk))
        Km, Vm = pad(st.km), pad(st.vm)
        Qp = q.new_zeros(hq, nqp, d)
        Qp[:, off:off + nq] = q
        Qp = Qp.view(hkv, gq, nqp, d)
        pq = base + torch.arange(nqp, device=q.device)
        causal = torch.arange(nkp, device=q.device)[None, :] > pq[:, None]
        patch = self.method != "bf16"
        if patch:
            Kf, Vf = pad(st.kf), pad(st.vf)
            at = torch.arange(nt, device=q.device)
        out = q.new_empty(hkv, gq, nqp, dv)
        for h in range(hkv):
            L = torch.matmul(Qp[h], Km[h].T) * scaling                        # [gq, nqp, nkp]
            if patch:   # own tile read in FP: replace the diagonal tile blocks of the logits
                Ld = torch.einsum("gtbd,tcd->gtbc", Qp[h].view(gq, nt, B, d), Kf[h, base:nkp].view(nt, B, d))
                L5 = L.view(gq, nt, B, nkp // B, B)
                L5[:, at, :, t0 + at, :] = (Ld * scaling).permute(1, 0, 2, 3)
            L.masked_fill_(causal, float("-inf"))
            P = torch.softmax(L, -1)
            O = torch.matmul(P, Vm[h])
            if patch:
                Pd = P.view(gq, nt, B, nkp // B, B)[:, at, :, t0 + at, :]       # [nt, gq, B, B]
                dV = (Vf[h, base:nkp] - Vm[h, base:nkp]).view(nt, B, dv)
                O = O + torch.einsum("tgbc,tcd->gtbd", Pd, dV).reshape(gq, nqp, dv)
            out[h] = O
        return out.view(hq, nqp, dv)[:, off:off + nq].transpose(0, 1)


def _attn_fn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    if _RUN["mode"] == "sdpa":
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
    stream = _RUN["stream"]
    if stream is None:
        raise RuntimeError("ckvc_stream attention called without an active Stream")
    assert query.shape[0] == 1, "batch size 1 only"
    assert kw.get("sliding_window") is None and kw.get("softcap") is None, "sliding window / softcap unsupported"
    sc = float(scaling if scaling is not None else module.scaling)
    out = stream.attend(module.layer_idx, query[0], key[0], value[0], sc)
    return out.to(query.dtype).unsqueeze(0), None


def register():
    from transformers import AttentionInterface
    AttentionInterface.register(ATTN_NAME, _attn_fn)
    return ATTN_NAME


# ----------------------------------------------------------------------------------------------- model driving
def _parts(model):
    assert getattr(model.config, "final_logit_softcapping", None) is None
    return getattr(model, model.base_model_prefix), model.get_output_embeddings()


@torch.no_grad()
def hidden(model, ids, stream=None):
    """Append ids to the stream (positions stream.n...) and return the final hidden states [len(ids), H].
    stream=None -> plain SDPA forward from position 0 (parity reference)."""
    base, _ = _parts(model)
    dev = next(model.parameters()).device
    p0 = 0 if stream is None else stream.n
    x = torch.as_tensor(ids, device=dev).reshape(1, -1)
    pos = torch.arange(p0, p0 + x.shape[1], device=dev)[None]
    _RUN.update(stream=stream, mode="sdpa" if stream is None else "stream")
    try:
        hs = base(input_ids=x, position_ids=pos, use_cache=False).last_hidden_state[0]
    finally:
        _RUN.update(stream=None, mode="stream")
    if stream is not None:
        stream.n += x.shape[1]
        assert all(st.n == stream.n for st in stream.L.values())
    return hs


@torch.no_grad()
def head_nll(model, hs, targets, rows=512):
    """per-row NLL of targets under lm_head(hs); logits materialised rows at a time (vocab can be 150k)"""
    _, head = _parts(model)
    out = []
    for i in range(0, hs.shape[0], rows):
        lg = head(hs[i:i + rows]).float()
        t = targets[i:i + rows].to(lg.device)
        out.append(torch.logsumexp(lg, -1) - lg.gather(1, t[:, None])[:, 0])
    return torch.cat(out).cpu() if out else torch.zeros(0)


@torch.no_grad()
def logits_last(model, hs):
    return _parts(model)[1](hs[-1:]).float()[0]


@torch.no_grad()
def teacher_forced(model, ids, stream=None, chunk=0):
    """NLL of ids[1:] given prefixes, feeding the stream in chunks (0 -> one pass). Returns nll [len(ids)-1]."""
    ids = torch.as_tensor(ids)
    n = len(ids)
    if stream is None:
        return head_nll(model, hidden(model, ids)[:-1], ids[1:])
    chunk = chunk or n
    nll = []
    for c0 in range(0, n, chunk):
        hs = hidden(model, ids[c0:c0 + chunk], stream)
        m = min(hs.shape[0], n - 1 - c0)
        if m > 0:
            nll.append(head_nll(model, hs[:m], ids[c0 + 1:c0 + 1 + m]))
    return torch.cat(nll)


@torch.no_grad()
def greedy(model, prefix, stream, n_new):
    """greedy decode n_new tokens after prefix; returns (tokens, logits at the last prefix position)"""
    hs = hidden(model, prefix, stream)
    lg0 = logits_last(model, hs)
    tok = int(lg0.argmax())
    gen = [tok]
    for _ in range(n_new - 1):
        hs = hidden(model, [tok], stream)
        tok = int(logits_last(model, hs).argmax())
        gen.append(tok)
    return gen, lg0


def cache_bytes(n, cfgm, method, bits, B, vgroup):
    """Exact bytes of the cache holding n tokens: closed tiles packed codes + fp16 metadata, open tile 2 B/elt."""
    L, hkv, d = cfgm
    fp_tok = 2 * 2 * d
    if method == "bf16":
        return L * hkv * n * fp_tok
    nc = n // B
    tb = quant.tile_bytes(B, d, bits[0], bits[1], vgroup)["total"]
    return L * hkv * (nc * tb + (n - nc * B) * fp_tok)


def _model_dims(model):
    c = model.config
    d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return c.num_hidden_layers, c.num_key_value_heads, d


_BANK = {}


def _mk(cfg, method, bits, keep_codes=False):
    tau = None
    if "@" in method:                       # "ckvc_mixg@0.1": guard threshold in the method name (dev sweep)
        method, tau = method.split("@")[0], float(method.split("@")[1])
    elif method == "ckvc_mixg":
        tau = cfg["guard_tau"]
    return Stream(method, bits, guard_tau=tau, tile=cfg["tile"], vgroup=cfg["vgroup"], n_prefix=cfg["n_prefix"],
                  window=cfg["window"], sweeps=cfg["sweeps"], keep_codes=keep_codes,
                  bank=_BANK.get("bank") if method.startswith("ckvc_mix") else None, n_dict=cfg.get("n_dict", 64),
                  dict_seed=cfg["seed"])


@torch.no_grad()
def build_bank(model, docs, per_doc, seed):
    """query bank per layer [hq, Nd, d]: per_doc random positions (>= 16) of each train document, FP stream"""
    g = torch.Generator().manual_seed(seed + 11)
    bank = {}
    for _, ids in docs:
        st = Stream("bf16", capture_q=True)
        hidden(model, torch.tensor(ids), st)
        for l, ly in st.L.items():
            pos = (torch.randperm(ly.q.shape[1] - 16, generator=g)[:per_doc] + 16).to(ly.q.device)
            bank.setdefault(l, []).append(ly.q[:, pos])
    return {l: torch.cat(v, 1) for l, v in bank.items()}


def _tag(method, bits):
    return "FP" if bits is None else f"K{bits[0]}V{bits[1]}"


# ----------------------------------------------------------------------------------------------- job
def run(cfg):
    t_start = time.time()
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(cfg.get("threads", os.cpu_count() or 4))
    dev = "cuda" if (cfg.get("device") == "cuda" and torch.cuda.is_available()) else "cpu"
    meta = {"cfg": cfg, "env": lmio.env_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device_used": dev}
    attn = register()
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
    log("docs", len(docs))
    dims = _model_dims(model)
    meta["dims"] = {"layers": dims[0], "kv_heads": dims[1], "head_dim": dims[2],
                    "q_heads": model.config.num_attention_heads}
    methods = [m for m in METHODS if m in cfg["methods"]]          # bf16 first (dNLL reference)
    bitpairs = [tuple(b) for b in cfg["bitpairs"]]
    runs = [(m, None) for m in methods if m == "bf16"] + [(m, bp) for m in methods if m != "bf16" for bp in bitpairs]
    meta["runs"] = [f"{m}/{_tag(m, b)}" for m, b in runs]
    meta["bytes_per_tile_head"] = {_tag(None, b): quant.tile_bytes(Bt, dims[2], b[0], b[1], cfg["vgroup"])
                                   for b in bitpairs}
    checks = {}
    recs, toks, grecs, doc_time = [], [], [], []
    if "ckvc_mix" in methods:     # dictionary frozen before any eval document is seen
        dd = lmio.concat_docs("train", cfg["n_dict_docs"], cfg["dict_len"], tok, seed + 7)
        meta["dict_hashes"] = [x[0] for x in dd]
        _BANK["bank"] = build_bank(model, [(x[0], x[1]) for x in dd], cfg["dict_per_doc"], seed)
        log("bank", {l: tuple(v.shape) for l, v in list(_BANK["bank"].items())[:1]})

    # --- E04.0 checks on doc 0: bf16 stream == SDPA; one-pass == unaligned chunked streaming (most complex method)
    ids0 = torch.tensor(docs[0][1])
    ref = teacher_forced(model, ids0)
    mine = teacher_forced(model, ids0, _mk(cfg, "bf16", None))
    checks["bf16_stream_vs_sdpa_max_abs_dnll"] = float((ref - mine).abs().max())
    nchk = min(T, cfg.get("check_tokens", 5 * Bt))
    mchk = next((m for m in ("ckvc_mix", "ckvc_prefix", "vonly_prefix", "rtn") if m in methods), None)
    if mchk:
        a = teacher_forced(model, ids0[:nchk], _mk(cfg, mchk, bitpairs[0]))
        b = teacher_forced(model, ids0[:nchk], _mk(cfg, mchk, bitpairs[0]), chunk=cfg.get("check_chunk", 48))
        checks["onepass_vs_chunked"] = {"method": mchk, "tokens": nchk, "chunk": cfg.get("check_chunk", 48),
                                        "max_abs_dnll": float((a - b).abs().max())}
    log("checks", checks)

    # --- E04.1 teacher-forced streaming NLL
    for di, (dh, ids) in enumerate(docs):
        td = time.time()
        ids = torch.tensor(ids)
        n = len(ids)
        ref_nll = None
        for m, bp in runs:
            tr = time.time()
            st = _mk(cfg, m, bp, keep_codes=(di == 0 and m != "bf16"))
            nll = teacher_forced(model, ids, st, chunk=cfg.get("chunk", 0))
            wall = time.time() - tr
            if m == "bf16":
                ref_nll = nll
            if di == 0 and m != "bf16" and "pack_roundtrip" not in checks:   # bytes = real packed payload
                l0 = min(st.L)
                kc, vc = st.L[l0].kcodes[0][0], st.L[l0].vcodes[0][0]
                pk, pv = quant.pack(kc.long(), bp[0]), quant.pack(vc.long(), bp[1])
                checks["pack_roundtrip"] = (quant.unpack(pk, bp[0], kc.numel()) == kc.long().reshape(-1).tolist()
                                            and quant.unpack(pv, bp[1], vc.numel()) == vc.long().reshape(-1).tolist())
                checks["packed_code_bytes_match_ledger"] = (len(pk) == math.ceil(kc.numel() * bp[0] / 8)
                                                            and len(pv) == math.ceil(vc.numel() * bp[1] / 8))
            tl = st.tile_log
            o0 = float(sum(float(r["obj_rtn"].sum()) for r in tl)) if tl else float("nan")
            o1 = float(sum(float(r["obj_new"].sum()) for r in tl)) if tl else float("nan")
            mv = float(sum(float(r["moves"].sum()) for r in tl)) if tl else 0.0
            cb = cache_bytes(n, dims, m, bp, Bt, cfg["vgroup"])
            cb_mean = sum(cache_bytes(i, dims, m, bp, Bt, cfg["vgroup"]) for i in range(1, n + 1)) / n
            fpb = cache_bytes(n, dims, "bf16", None, Bt, cfg["vgroup"])
            rec = {"doc": dh, "doc_idx": di, "method": m, "bp": _tag(m, bp),
                   "bk": bp[0] if bp else 16, "bv": bp[1] if bp else 16, "n_tok": n,
                   "nll_all": float(nll.mean()), "nll_closed": float(nll[Bt:].mean()) if n - 1 > Bt else float("nan"),
                   "cache_bytes_final": cb, "cache_bytes_mean": cb_mean, "fp16_bytes_final": fpb,
                   "bits_per_elt_final": 8 * cb / (2 * n * dims[0] * dims[1] * dims[2]),
                   "enc_moves": mv, "proxy_obj_rtn": o0, "proxy_obj_new": o1,
                   "proxy_obj_ratio": o1 / o0 if tl and o0 > 0 else float("nan"),
                   "wall_s": round(wall, 2), "enc_s": round(st.enc_s, 2), "attn_s": round(st.attn_s, 2)}
            if ref_nll is not None:
                rec["dnll_all"] = rec["nll_all"] - float(ref_nll.mean())
                rec["dnll_closed"] = rec["nll_closed"] - float(ref_nll[Bt:].mean()) if n - 1 > Bt else float("nan")
            recs.append(rec)
            toks.append({"doc": dh, "method": m, "bp": rec["bp"], "nll": nll.numpy().astype("float32").tolist()})
            log(f"doc {di + 1}/{len(docs)} {m}/{rec['bp']} nll={rec['nll_all']:.4f} "
                f"dnll_closed={rec.get('dnll_closed', float('nan')):+.4f} wall={wall:.1f}s enc={st.enc_s:.1f}s")
        doc_time.append(round(time.time() - td, 1))
        _flush(out, recs, toks, grecs, meta, checks, doc_time, t_start)
        if time.time() - t_start > cfg.get("time_budget_s", 1e9):
            meta["truncated"] = f"time budget hit after {di + 1} docs"
            break

    # --- E04.2 greedy free-running check (streaming decode, one token per forward)
    if "bf16" in methods and "truncated" not in meta:
        for di, (dh, ids) in enumerate(docs[:cfg["greedy_docs"]]):
            Lp = min(cfg["greedy_prefix"], len(ids))
            prefix = torch.tensor(ids[:Lp])
            gref = None
            for m, bp in runs:
                tg = time.time()
                st = _mk(cfg, m, bp)
                gen, lg0 = greedy(model, prefix, st, cfg["greedy_new"])
                if m == "bf16":
                    gref = gen
                # NLL of the bf16 continuation under this method: logits at the last prefix position, then roll the
                # cache back to the prefix (exact) and teacher-force gref[:-1]
                st.truncate(Lp)
                nll0 = (torch.logsumexp(lg0, -1) - lg0[gref[0]]).reshape(1).cpu()
                if len(gref) > 1:
                    hs = hidden(model, gref[:-1], st)
                    nll0 = torch.cat([nll0, head_nll(model, hs, torch.tensor(gref[1:]))])
                nll = nll0
                agree = [int(a == b) for a, b in zip(gen, gref)]
                fd = next((i for i, a in enumerate(agree) if not a), len(agree))
                grecs.append({"doc": dh, "method": m, "bp": _tag(m, bp), "prefix": Lp, "n_new": len(gen),
                              "agree_rate": sum(agree) / len(agree), "first_div": fd,
                              "nll_bf16_cont": float(nll.mean()), "gen": gen, "wall_s": round(time.time() - tg, 2)})
                log(f"greedy doc {di} {m}/{_tag(m, bp)} agree={grecs[-1]['agree_rate']:.3f} first_div={fd} "
                    f"nll_cont={grecs[-1]['nll_bf16_cont']:.4f}")
            ref = [g for g in grecs if g["doc"] == dh and g["method"] == "bf16"][0]["nll_bf16_cont"]
            for g in grecs:
                if g["doc"] == dh:
                    g["dnll_bf16_cont"] = g["nll_bf16_cont"] - ref
    meta["doc_wall_s"] = doc_time
    _flush(out, recs, toks, grecs, meta, checks, doc_time, t_start)
    log("DONE", meta["elapsed_s"], "s")
    return meta


def _flush(out, recs, toks, grecs, meta, checks, doc_time, t_start):
    import pandas as pd
    meta["checks"] = checks
    meta["doc_wall_s"] = doc_time
    meta["elapsed_s"] = round(time.time() - t_start, 1)
    meta["semantics"] = ("append-only KIVI: tile [s,e) FP until token e-1 appended, then quantized; query p reads key "
                         "j quantized iff j < B*floor(p/B). nll_closed = mean over predictions made at positions "
                         ">= B. ckvc/vonly encoders use only positions < e (queries of last n_prefix positions, "
                         "lim=e). bytes: closed tiles = quant.tile_bytes, open tile 2 B/elt; mean = average over "
                         "cache states after each appended token.")
    pd.DataFrame(recs).to_parquet(os.path.join(out, "e04_records.parquet"))
    if toks:
        pd.DataFrame(toks).to_parquet(os.path.join(out, "e04_token_nll.parquet"))
    if grecs:
        pd.DataFrame(grecs).to_parquet(os.path.join(out, "e04_greedy.parquet"))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)


DEFAULT = {"seqlen": 2048, "tile": 64, "n_prefix": 64, "window": 1, "sweeps": 3, "vgroup": 32,
           "bitpairs": [[2, 2], [3, 3]], "methods": list(METHODS), "n_docs": 8, "chunk": 0, "dtype": "float32",
           "device": "cpu", "greedy_docs": 2, "greedy_prefix": 1024, "greedy_new": 64, "check_tokens": 320,
           "check_chunk": 48, "n_dict": 64, "n_dict_docs": 4, "dict_len": 1024, "dict_per_doc": 64}

if __name__ == "__main__":
    cfg = dict(DEFAULT)
    cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        print("CKVC_JOB_FAILED", flush=True)
        sys.exit(2)
