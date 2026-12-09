# Local correctness tests for qlab.py + jobs.py (CPU, tiny random models). Run: python3 test_qlab.py
import os, sys, math, itertools, tempfile, json, gzip
os.environ["QLAB_OUT"] = tempfile.mkdtemp()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "qlab.py")).read() + "\n" + open(os.path.join(HERE, "jobs.py")).read()
G = {"__name__": "qlab_test"}
exec(compile(src, "qlab_inline", "exec"), G)
torch, np, F = G["torch"], G["np"], G["F"]
torch.manual_seed(0)


def ref_gptq(W, H, bits, group, blocksize=128, percdamp=.01, actorder=True):
    """Verbatim logic of IST-DASLab gptq.py fasterquant (+ quant.py Quantizer, asym, no mse/clip),
    except scale rounded to fp16 to mirror the stored format."""
    W = W.clone().float(); H = H.clone()
    maxq = torch.tensor(2 ** bits - 1)
    def find_params(x):
        xmin = torch.minimum(x.min(1)[0], torch.zeros(x.shape[0]))
        xmax = torch.maximum(x.max(1)[0], torch.zeros(x.shape[0]))
        tmp = (xmin == 0) & (xmax == 0); xmin[tmp] = -1; xmax[tmp] = +1
        scale = ((xmax - xmin) / maxq).half().float()
        zero = torch.round(-xmin / scale).clamp(0, maxq)
        return scale.unsqueeze(1), zero.unsqueeze(1)
    def quant(x, s, z):
        q = torch.clamp(torch.round(x / s) + z, 0, maxq); return s * (q - z)
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True); W = W[:, perm]; H = H[perm][:, perm]
    Q = torch.zeros_like(W)
    damp = percdamp * torch.mean(torch.diag(H)); diag = torch.arange(W.shape[1]); H[diag, diag] += damp
    H = torch.linalg.cholesky(H); H = torch.cholesky_inverse(H); H = torch.linalg.cholesky(H, upper=True); Hinv = H
    for i1 in range(0, W.shape[1], blocksize):
        i2 = min(i1 + blocksize, W.shape[1]); count = i2 - i1
        W1 = W[:, i1:i2].clone(); Q1 = torch.zeros_like(W1); Err1 = torch.zeros_like(W1); Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]; d = Hinv1[i, i]
            if (i1 + i) % group == 0:
                s, z = find_params(W[:, (i1 + i):(i1 + i + group)])
            q = quant(w.unsqueeze(1), s, z).flatten(); Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0)); Err1[:, i] = err1
        Q[:, i1:i2] = Q1; W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    if actorder:
        Q = Q[:, torch.argsort(perm)]
    return Q


def test_gptq_matches_reference():
    for (r, c, g, b) in [(48, 256, 128, 3), (32, 384, 64, 2), (17, 128, 32, 4)]:
        W = torch.randn(r, c); X = torch.randn(4 * c, c) * torch.linspace(0.2, 3, c); H = X.t() @ X / X.shape[0]
        Qa = G["gptq_quantize"](W, H, [b] * r, group=g); Qb = ref_gptq(W, H, b, g)
        assert torch.equal(Qa, Qb), (r, c, g, b, (Qa - Qb).abs().max())
        e_g = G["row_output_error"](W, Qa, H).sum(); e_r = G["row_output_error"](W, G["rtn_quantize_weight"](W, [b] * r, g), H).sum()
        assert e_g < e_r, (e_g, e_r)
    print("ok gptq == reference (bit-exact), gptq < rtn")


def test_row_independence():
    r, c = 40, 256
    W = torch.randn(r, c); X = torch.randn(600, c); H = X.t() @ X / 600
    bits = torch.tensor([2, 3, 4, 8, 0, 16] * 6 + [3, 3, 2, 4])
    Qm = G["gptq_quantize"](W, H, bits)
    for b in [2, 3, 4, 8]:
        Qu = G["gptq_quantize"](W, H, [b] * r)
        assert torch.equal(Qm[bits == b], Qu[bits == b]), b
    assert torch.all(Qm[bits == 0] == 0) and torch.equal(Qm[bits == 16], W[bits == 16])
    print("ok per-row bits == uniform runs row-wise; tier 0/16 exact")


def test_alloc_bruteforce():
    rng = np.random.default_rng(0)
    for trial in range(30):
        N, K = 5, 3
        C = np.sort(rng.integers(1, 10, size=(N, K)).astype(float), 1)
        D = -np.sort(-rng.random((N, K)), 1)
        budget = float(rng.integers(int(C[:, 0].sum()), int(C[:, -1].sum()) + 1))
        ch = G["lagrangian_alloc"](D, C, budget)
        assert C[np.arange(N), ch].sum() <= budget + 1e-9
        best = min(sum(D[i, k] for i, k in enumerate(p)) for p in itertools.product(range(K), repeat=N)
                   if sum(C[i, k] for i, k in enumerate(p)) <= budget)
        got = D[np.arange(N), ch].sum()
        assert got <= best * 1.35 + 1e-12, (got, best)   # Lagrangian+greedy is near-optimal, never infeasible
    print("ok allocation feasible & near-optimal vs brute force")


def test_dct_and_kv():
    D = G["_dct_matrix"](128, "cpu")
    assert torch.allclose(D @ D.t(), torch.eye(128), atol=1e-5)
    x = torch.randn(1, 2, 300, 16)
    for m in ["tok", "chan", "sd", "sdc", "dct", "topk"]:
        q = G["kv_quant"](x, m, 4, 128, 8)
        assert torch.equal(q[:, :, 256:], x[:, :, 256:].float()), m       # incomplete tail untouched
        assert (q[:, :, :256] - x[:, :, :256]).abs().max() < 1.0, m
        q8 = G["kv_quant"](x, m, 8, 128, 8)
        assert (q8 - x).abs().max() < (q - x).abs().max() + 1e-6, m
    # causality of sigma-delta: changing future tokens must not change past quantized values
    y = x.clone(); y[:, :, 200:] += 5
    assert torch.equal(G["kv_quant"](x, "sd", 3, 128, 8)[:, :, :200], G["kv_quant"](y, "sd", 3, 128, 8)[:, :, :200])
    assert torch.equal(G["kv_quant"](x, "sdc", 3, 128, 8)[:, :, :200], G["kv_quant"](y, "sdc", 3, 128, 8)[:, :, :200])
    # sink-token stress: plain SD blows up the token after a large-norm token, clipped SD stays bounded
    z = torch.randn(1, 2, 256, 64); z[..., :4] *= 20; z[:, :, 0] *= 30
    rel = lambda m: ((G["kv_quant"](z, m, 2, 128, 8) - z).norm(dim=-1) / z.norm(dim=-1)).max().item()
    assert rel("sd") > 10 and rel("sdc") < 4 * rel("tok"), (rel("sd"), rel("sdc"), rel("tok"))   # bound ~(1+sqrt3)x
    # block methods: a block depends only on its own tokens
    for m in ["chan", "dct", "topk"]:
        assert torch.equal(G["kv_quant"](x, m, 3, 128, 8)[:, :, :128], G["kv_quant"](y, m, 3, 128, 8)[:, :, :128])
    print("ok dct orthonormal; kv quantizers causal/block-local; 8-bit < low-bit error")


def tiny_model(arch="qwen3"):
    from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
    if arch == "qwen3":
        cfg = Qwen3Config(vocab_size=500, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=2048)
        m = Qwen3ForCausalLM(cfg)
    else:
        cfg = LlamaConfig(vocab_size=500, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
        m = LlamaForCausalLM(cfg)
    m.eval(); m.config.use_cache = False
    return m


def test_attention_and_pipeline():
    G["register_qkv"]()
    for arch in ["qwen3", "llama"]:
        m = tiny_model(arch)
        x = torch.randint(0, 500, (2, 300))
        with torch.no_grad():
            ref = m(x).logits
            m.set_attn_implementation("qkv")
            G["KVCFG"].update({"k": "fp", "v": "fp", "bits": 4, "B": 128, "k_hi": 8, "qchunk": 64})
            out = m(x).logits
            assert (ref - out).abs().max() < 1e-4, (arch, (ref - out).abs().max())
            G["KVCFG"].update({"k": "sd", "v": "dct", "bits": 2})
            out2 = m(x).logits
            # tokens in the first block see only FP cache -> identical logits there
            assert (ref[:, :128] - out2[:, :128]).abs().max() < 1e-4
            assert (ref[:, 128:] - out2[:, 128:]).abs().max() > 1e-4
            # causal: perturbing the future must not change earlier logits under quantized cache
            x2 = x.clone(); x2[:, 290:] = (x2[:, 290:] + 1) % 500
            out3 = m(x2).logits
            assert (out2[:, :290] - out3[:, :290]).abs().max() < 1e-4
            m.set_attn_implementation("sdpa")
        # sequential GPTQ + fisher + fp stats on tiny model
        samples = [torch.randint(0, 500, (64,)) for _ in range(6)]
        tw = [torch.rand(64) + 0.1 for _ in range(6)]
        fis = G["output_fisher"](m, samples[:2], "cpu")
        assert all(torch.isfinite(v).all() and (v >= 0).all() for v in fis.values())
        E = {}
        def pg(li, names, mods, H):
            E[(li, tuple(names))] = H
        G["collect_fp_layer_stats"](m, samples, "cpu", pg)
        assert len(E) == 3 * 4
        snap = G["snapshot_weights"](m)
        with torch.no_grad():
            base = m(torch.stack(samples)).logits
        G["sequential_quantize"](m, samples, lambda li, names, mods, H: G["gptq_group"](
            mods, H, [[3] * mm.out_features for mm in mods], group=32), "cpu", token_weights=tw)
        changed = any(not torch.equal(G["get_sub"](G["decoder_layers"](m)[li], n).weight.data, w) for (li, n), w in snap.items())
        assert changed
        G["restore_weights"](m, snap)
        with torch.no_grad():
            assert torch.equal(base, m(torch.stack(samples)).logits)
        # capture with a 2-D batch (cnrg) reproduces the full forward
        st = G["capture_layer0_inputs"](m, [torch.stack(samples)], "cpu")
        hs, kw = st[0]
        with torch.no_grad():
            for l in G["decoder_layers"](m):
                hs = G["run_layer"](l, hs, kw)
            lg = m.lm_head(m.model.norm(hs))
            assert (lg - base).abs().max() < 1e-4
    print("ok custom attention == sdpa (fp), residual window, causality; GPTQ pipeline, fisher, restore, capture")


def test_numerics_fp16_and_chunking():
    """fp16 Fisher with loss scaling ~ fp32 Fisher; chunked NLL / token stats == direct computation."""
    import copy
    m = tiny_model("qwen3")
    samples = [torch.randint(0, 500, (96,)) for _ in range(3)]
    f32 = G["output_fisher"](m, samples, "cpu")
    mh = copy.deepcopy(m).half()
    f16 = G["output_fisher"](mh, samples, "cpu")
    for k in f32:
        rel = ((f16[k] - f32[k]).norm() / f32[k].norm()).item()
        assert rel < 0.05, (k, rel)
    assert G["PROV"]["fisher_loss_scale"] == 256.0
    x = torch.randint(0, 500, (2, 200))
    with torch.no_grad():
        lg = m(x).logits.float()
        lp = F.log_softmax(lg[:, :-1], -1)
        ref = -lp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        ppl, nl = G["eval_ppl"](m, [x[0], x[1]], "cpu")
        assert max(abs(a - b) for a, b in zip(nl, ref.mean(1).tolist())) < 1e-5
        hs = m.model(x).last_hidden_state
        tn = G["token_nll"](m.lm_head, hs[0, :-1], x[0, 1:], chunk=37)
        assert (tn - ref[0]).abs().max() < 1e-5
        nw, pos = G["eval_nll_positions"](m, [x[0], x[1]], "cpu", 2)
        assert abs(nw[0] - ref[0].mean().item()) < 1e-5 and len(pos) == 199
        st = G["token_stats"](m, [x[0].tolist()], "cpu")[0]
        p = F.softmax(lg[0], -1)
        assert (st["entropy"] - (-(p * p.log()).sum(-1))).abs().max() < 1e-4
        assert (st["fisher"] - (1 - (p * p).sum(-1))).abs().max() < 1e-5
        t2 = p.topk(2, -1).values
        assert (st["margin"] - (t2[:, 0] - t2[:, 1])).abs().max() < 1e-5
    print("ok fp16 Fisher (loss-scaled) ~ fp32; chunked NLL/positions/token-stats exact")


def test_fisher_chunked_and_oom_fallback():
    """Chunked/checkpointed-loss Fisher == direct HF-loss Fisher; OOM -> clean restart at ctx/4; CPU cache path."""
    import copy
    m = tiny_model("qwen3")
    samples = [torch.randint(0, 500, (1500,)) for _ in range(2)]      # > 1024 -> exercises the loss chunks

    def ref_fisher(model, ctx):
        fis, hs_ = {}, []
        for li, layer in enumerate(G["decoder_layers"](model)):
            for n in G["LINEAR_NAMES"]:
                mm = G["get_sub"](layer, n)
                fis[(li, n)] = torch.zeros(mm.out_features, dtype=torch.float64)
                def bh(mod, gin, gout, key=(li, n)):
                    g = gout[0].reshape(-1, gout[0].shape[-1]).double(); fis[key] += (g * g).sum(0)
                hs_.append(mm.register_full_backward_hook(bh))
        eh = model.get_input_embeddings().register_forward_hook(lambda mod, i, o: o.requires_grad_(True))
        nt = 0
        for s in samples:
            for piece in s.split(ctx):
                ids = piece.view(1, -1); out = model(ids, labels=ids)
                (out.loss * (ids.numel() - 1)).backward(); nt += ids.numel() - 1
        eh.remove(); [h.remove() for h in hs_]
        return {k: v / nt for k, v in fis.items()}

    got = G["output_fisher"](m, samples, "cpu")
    assert G["PROV"]["fisher_ctx"] == 2048
    ref = ref_fisher(m, 2048)
    for k in ref:
        rel = ((got[k].double() - ref[k]).norm() / ref[k].norm()).item()
        assert rel < 1e-5, (k, rel)
    # simulated OOM at the first (long) context -> whole estimate restarted at ctx 512, no mixing
    inner = m.model
    orig = inner.forward
    state = {"n": 0}
    def flaky(*a, **kw):
        ids = kw.get("input_ids", a[0] if a else None)
        if ids is not None and ids.shape[-1] > 600:
            state["n"] += 1
            raise torch.OutOfMemoryError("simulated")
        return orig(*a, **kw)
    inner.forward = flaky
    got2 = G["output_fisher"](m, samples, "cpu")
    inner.forward = orig
    assert state["n"] == 1 and G["PROV"]["fisher_ctx"] == 512
    ref2 = ref_fisher(m, 512)
    for k in ref2:
        rel = ((got2[k].double() - ref2[k]).norm() / ref2[k].norm()).item()
        assert rel < 1e-5, (k, rel)
    # host-RAM layer cache path == default path (bit-identical quantized weights)
    smp = [torch.randint(0, 500, (64,)) for _ in range(4)]
    outs = []
    for force in (False, True):
        mm = copy.deepcopy(m)
        G["FORCE_CACHE_CPU"] = force
        G["sequential_quantize"](mm, smp, lambda li, names, mods, H: G["gptq_group"](
            mods, H, [[3] * q.out_features for q in mods], group=32), "cpu")
        outs.append(G["snapshot_weights"](mm))
    G["FORCE_CACHE_CPU"] = False
    assert all(torch.equal(outs[0][k], outs[1][k]) for k in outs[0])
    # KV sigma-delta: batching (bs 1 vs 4, qchunk 512 vs 128) does not change per-window NLL
    G["register_qkv"]()
    m.set_attn_implementation("qkv")
    wins = [torch.randint(0, 500, (300,)) for _ in range(4)]
    G["KVCFG"].update({"k": "sd", "v": "sd", "bits": 2, "B": 128, "k_hi": 8, "qchunk": 512})
    with torch.no_grad():
        a1, p1 = G["eval_nll_positions"](m, wins, "cpu", 1)
        G["KVCFG"]["qchunk"] = 128
        a4, p4 = G["eval_nll_positions"](m, wins, "cpu", 4)
    m.set_attn_implementation("sdpa")
    assert max(abs(x - y) for x, y in zip(a1, a4)) < 1e-5 and max(abs(x - y) for x, y in zip(p1, p4)) < 1e-5
    print("ok chunked-loss Fisher == HF-loss Fisher; OOM restart at ctx/4; cache-on-host path identical; SD batch-invariant")


def test_fisher_nonfinite_backoff():
    """fp16 overflow (inf grads) -> AMP-style restart at scale/16, never mixing attempts; overflow at scale 1 ->
    restart at ctx/4. Results equal a clean estimate at the final (ctx, scale)."""
    import copy
    m = tiny_model("qwen3")
    samples = [torch.randint(0, 500, (1500,)) for _ in range(2)]
    q = G["decoder_layers"](m)[0].self_attn.o_proj   # downstream of q/k/v: inf grads propagate back into them
    # (a) fp16 model: inf grads only while the loss scale is 256 -> one restart at 16, then == fp32 Fisher
    mh = copy.deepcopy(m).half()
    qh = G["decoder_layers"](mh)[0].self_attn.o_proj
    seen = {"inj": 0}
    def inj_scale(mod, i, o):
        if o.requires_grad:
            def gh(g):
                if g.abs().max() > 0 and seen["scale"] == 256.0:
                    seen["inj"] += 1
                    return g * float("inf")
                return g
            o.register_hook(gh)
    hk = qh.register_forward_hook(inj_scale)
    seen["scale"] = 256.0
    f32 = G["output_fisher"](m, samples, "cpu")
    # emulate: first attempt overflows (scale 256), the restart uses 16 -> stop injecting after first restart
    orig_log = G["log"]
    def lg(msg):
        if "non-finite" in msg:
            seen["scale"] = 16.0
        orig_log(msg)
    G["log"] = lg
    try:
        f16 = G["output_fisher"](mh, samples, "cpu")
    finally:
        G["log"] = orig_log; hk.remove()
    assert seen["inj"] >= 1
    assert G["PROV"]["fisher_loss_scale"] == 16.0, G["PROV"]["fisher_loss_scale"]
    assert G["PROV"]["fisher_retries"] == [(2048, 256.0, "nonfinite")], G["PROV"]["fisher_retries"]
    for k in f32:
        rel = ((f16[k] - f32[k]).norm() / f32[k].norm()).item()
        assert rel < 0.05, (k, rel)
    # (b) fp32 model (scale 1): inf grads whenever ctx > 600 -> restart at ctx 512 == clean ctx-512 estimate
    def inj_ctx(mod, i, o):
        if o.requires_grad and o.shape[-2] > 600:
            o.register_hook(lambda g: g * float("inf"))
    hk = q.register_forward_hook(inj_ctx)
    try:
        got = G["output_fisher"](m, samples, "cpu")
    finally:
        hk.remove()
    assert G["PROV"]["fisher_ctx"] == 512 and G["PROV"]["fisher_loss_scale"] == 1.0
    assert G["PROV"]["fisher_retries"] == [(2048, 1.0, "nonfinite")], G["PROV"]["fisher_retries"]
    # clean reference at ctx 512: force via a model whose long pieces OOM (existing, tested OOM path)
    inner = m.model; of = inner.forward
    def flaky(*a, **kw):
        ids = kw.get("input_ids", a[0] if a else None)
        if ids is not None and ids.shape[-1] > 600:
            raise torch.OutOfMemoryError("simulated")
        return of(*a, **kw)
    inner.forward = flaky
    try:
        ref = G["output_fisher"](m, samples, "cpu")
    finally:
        inner.forward = of
    for k in ref:
        rel = ((got[k].double() - ref[k].double()).norm() / ref[k].double().norm()).item()
        assert rel < 1e-6, (k, rel)
    print("ok Fisher non-finite backoff: scale 256->16 (fp16 ~ fp32), scale-1 overflow -> ctx/4 (== clean)")


def test_offline_asset_decompressed_gz():
    """Kaggle datasets store *.gz decompressed: local_asset must fall back to the stripped name, verify the
    decompressed content hash, and readers must open both layouts identically."""
    import tempfile, hashlib as hl
    lines = [json.dumps({"text": f"doc {i}"}) for i in range(5)]
    raw = ("\n".join(lines) + "\n").encode()
    fn = "en/c4-validation.00000-of-00008.json.gz"
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        os.makedirs(os.path.join(a, "allenai__c4", "en")); os.makedirs(os.path.join(b, "allenai__c4", "en"))
        with gzip.open(os.path.join(a, "allenai__c4", fn), "wb") as f:
            f.write(raw)
        open(os.path.join(b, "allenai__c4", fn[:-3]), "wb").write(raw)
        for r in (a, b):
            json.dump({}, open(os.path.join(r, "qlab_assets_manifest.json"), "w"))
        old = os.environ.get("QLAB_LOCAL_ROOT"); saved = dict(G["GZ_CONTENT_SHA256"])
        try:
            G["GZ_CONTENT_SHA256"][fn] = hl.sha256(raw).hexdigest()
            os.environ["QLAB_LOCAL_ROOT"] = a; da = G["load_c4_json"]("validation")
            os.environ["QLAB_LOCAL_ROOT"] = b; db = G["load_c4_json"]("validation")
            assert da == db == [f"doc {i}" for i in range(5)]
            assert G["PROV"]["data_files"][-1]["decompressed"] is True
            G["GZ_CONTENT_SHA256"][fn] = "0" * 64
            try:
                G["load_c4_json"]("validation"); raise AssertionError("content sha mismatch not detected")
            except RuntimeError:
                pass
        finally:
            G["GZ_CONTENT_SHA256"].clear(); G["GZ_CONTENT_SHA256"].update(saved)
            if old is None: os.environ.pop("QLAB_LOCAL_ROOT", None)
            else: os.environ["QLAB_LOCAL_ROOT"] = old
    print("ok offline assets: Kaggle-decompressed .gz fallback + content-hash check")


def test_gptq_hessian_guards():
    """Non-finite H -> explicit FloatingPointError (no silent repair); indefinite H -> damping escalation recorded;
    a healthy H is untouched (bit-identical to the reference path, covered by test_gptq_matches_reference)."""
    torch.manual_seed(0)
    W = torch.randn(8, 16)
    X = torch.randn(64, 16)
    H = X.t() @ X
    Hn = H.clone(); Hn[3, 5] = float("inf")
    try:
        G["gptq_quantize"](W, Hn, [3] * 8, group=8); raise AssertionError("non-finite H accepted")
    except FloatingPointError:
        pass
    Hi = H.clone(); Hi[0, 1] = Hi[1, 0] = 5 * float(H.diag().max())    # indefinite but finite
    G["PROV"].pop("gptq_damp_escalations", None)
    Q = G["gptq_quantize"](W, Hi, [3] * 8, group=8)
    assert torch.isfinite(Q).all() and G["PROV"].get("gptq_damp_escalations"), G["PROV"].get("gptq_damp_escalations")
    print("ok GPTQ Hessian guards: non-finite raises, indefinite -> damping escalation")


def test_bits_ledger():
    assert G["row_bits_cost"](3, 2048, 128) == 3 * 2048 + 16 * 19
    assert G["matrix_bits"]([3] * 4, 256, 128) == 4 * (3 * 256 + 2 * 19) + 32 * 256
    assert G["matrix_bits"]([3, 4, 0, 16], 256, 128) == (3 * 256 + 2 * 19) + (4 * 256 + 2 * 20) + 0 + 16 * 256 + 32 * 256 + 80
    print("ok byte ledger")


def test_answer_extract():
    ea = G["extract_answer"]
    assert ea("so \\boxed{1,234}") == 1234 and ea("\\boxed{\\$18}") == 18 and ea("answer is 7.") == 7
    assert ea("\\boxed{\\frac{1}{2}} then 3") is not None
    assert G["gold_answer"]("blah #### 72") == 72
    print("ok answer extraction")


def test_rotation_v13():
    """QuIP-style incoherence: U orthogonal, seeded; rotated GPTQ keeps 16-bit rows exact, zeroes 0-bit rows,
    and lowers the max |w| / rms ratio (incoherence) of outlier-heavy weights."""
    torch.manual_seed(0)
    W = torch.randn(32, 96); W[:, 5] *= 40
    X = torch.randn(400, 96); H = X.t() @ X / 400
    G['ROT'].update(on=True, seed=3); G['ROT']["cache"].clear()
    try:
        U = G['rot_matrix'](96, "cpu")
        assert torch.allclose(U.t() @ U, torch.eye(96), atol=1e-5)
        bits = torch.tensor([16] * 8 + [0] * 8 + [3] * 16)
        Q = G['gptq_quantize'](W, H, bits, group=32)
        assert torch.allclose(Q[:8], W[:8], atol=1e-4) and Q[8:16].abs().max() < 1e-5
        Wr = W @ U
        assert (Wr.abs().max() / Wr.pow(2).mean().sqrt()) < (W.abs().max() / W.pow(2).mean().sqrt())
        G['ROT']["seed"] = 4
        assert not torch.allclose(G['rot_matrix'](96, "cpu"), U)
    finally:
        G['ROT'].update(on=False, seed=0); G['ROT']["cache"].clear()
    print("ok rotation (QuIP-style incoherence) exactness + seeding")


if __name__ == "__main__":
    test_bits_ledger(); test_answer_extract(); test_gptq_matches_reference(); test_row_independence()
    test_alloc_bruteforce(); test_dct_and_kv(); test_numerics_fp16_and_chunking(); test_attention_and_pipeline()
    test_fisher_chunked_and_oom_fallback(); test_fisher_nonfinite_backoff(); test_offline_asset_decompressed_gz(); test_gptq_hessian_guards()
    test_rotation_v13()
    print("ALL TESTS PASSED")
