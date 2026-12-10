# CPU tests for the V14 offload engine + per-layer loader: every path must be BIT-IDENTICAL to the resident model.
# Run: python3 test_offload.py   (tiny random Llama with a 70B-like GQA ratio; ~1-2 min on 4 CPUs)
import os, sys, copy, json, tempfile, hashlib, shutil
os.environ["QLAB_OUT"] = tempfile.mkdtemp()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "qlab.py")).read() + "\n" + open(os.path.join(HERE, "jobs.py")).read()
G = {"__name__": "qlab_offload_test"}
exec(compile(src, "qlab_inline", "exec"), G)
torch, nn = G["torch"], G["nn"]
import glob as _glob
TOK = os.environ.get("QLAB_TEST_TOK") or next(iter(sorted(_glob.glob("/tmp/claude-0/s/*/scratchpad/tokt/unsloth_llama-3-8b"))),
                                             "unsloth/llama-3-8b")   # scratchpad ids change per session (QL-A52)


def tiny(dtype=torch.float32, L=4, seed=0, vocab=512):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=128, intermediate_size=320, num_hidden_layers=L, num_attention_heads=8,
                      num_key_value_heads=1, vocab_size=vocab, max_position_embeddings=256, rope_theta=500000.0,
                      tie_word_embeddings=False, attn_implementation="sdpa")
    m = LlamaForCausalLM(cfg).to(dtype).eval()
    m.config.use_cache = False
    with torch.no_grad():                       # non-trivial norms
        for n, p in m.named_parameters():
            if "norm" in n:
                p.add_(0.1 * torch.randn_like(p))
    return m


def pair(dtype=torch.float32, nres=1):
    a = tiny(dtype); b = copy.deepcopy(a)
    G["offload_model"](b, "cpu", n_resident=nres)
    return a, b


def weights(m):
    return {n: p.detach().clone() for n, p in m.named_parameters()}


def same_w(a, b):
    wa, wb = weights(a), weights(b)
    assert wa.keys() == wb.keys()
    bad = [n for n in wa if not torch.equal(wa[n], wb[n])]
    assert not bad, bad[:5]


def samples(n=6, T=48, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 512, (T,), generator=g) for _ in range(n)]


def test_forward_ppl():
    for dt in (torch.float32, torch.bfloat16):
        a, b = pair(dt)
        x = torch.stack(samples(3))
        with torch.no_grad():
            assert torch.equal(a(x).logits, b(x).logits)
        pa, na = G["eval_ppl"](a, list(x), "cpu", bs=2)
        pb, nb = G["eval_ppl"](b, list(x), "cpu", bs=2)
        assert na == nb
        eng = G["offload_engine"](b)
        assert eng.stats["prefetch_hit"] > 0 and not any(lo.on_dev for lo in eng.layers.values())
        # host copies untouched by forwards
        same_w(a, b)


def test_fisher():
    G["FISHER_DET"]["on"] = True
    a, b = pair()
    s = samples(3)
    fa = G["output_fisher"](a, s, "cpu"); fb = G["output_fisher"](b, s, "cpu")
    assert fa.keys() == fb.keys()
    bad = [k for k in fa if not torch.equal(fa[k], fb[k])]
    assert not bad, bad[:4]
    assert all(isinstance(l, type(G["decoder_layers"](a)[0])) for l in G["decoder_layers"](b))   # wrappers removed
    assert not any(lo.on_dev for lo in G["offload_engine"](b).layers.values())
    G["FISHER_DET"]["on"] = False


def gptq_fn(li, names, mods, H):
    return [G["gptq_quantize"](m.weight.data.float(), H, [3] * m.out_features, group=32) for m in mods]


def test_sequential_and_stats_and_snapshot():
    a, b = pair()
    s = samples()
    sa, sb = G["snapshot_weights"](a), G["snapshot_weights"](b)
    assert "__disk__" in sb
    Ha, Hb = {}, {}
    G["collect_fp_layer_stats"](a, s, "cpu", lambda li, nm, ms, H: Ha.__setitem__((li, nm[0]), H.clone()))
    G["collect_fp_layer_stats"](b, s, "cpu", lambda li, nm, ms, H: Hb.__setitem__((li, nm[0]), H.clone()))
    assert all(torch.equal(Ha[k], Hb[k]) for k in Ha)
    G["sequential_quantize"](a, s, gptq_fn, "cpu")
    G["sequential_quantize"](b, s, gptq_fn, "cpu")
    same_w(a, b)                                 # includes the write-back of offloaded layers
    w0 = weights(tiny())
    assert not torch.equal(weights(b)["model.layers.3.mlp.down_proj.weight"], w0["model.layers.3.mlp.down_proj.weight"])
    G["restore_weights"](a, sa); G["restore_weights"](b, sb)
    same_w(a, b)
    assert torch.equal(weights(b)["model.layers.3.mlp.down_proj.weight"], w0["model.layers.3.mlp.down_proj.weight"])


def test_awq_slim():
    a, b = pair()
    s = samples(4, 64)
    G["awq_transform"](a, s, 3, 32, "cpu", chunk=2); G["awq_transform"](b, s, 3, 32, "cpu", chunk=2)
    same_w(a, b)
    ra = G["slim_sequential"](a, s, 3, 32, "cpu"); rb = G["slim_sequential"](b, s, 3, 32, "cpu")
    assert ra[1] == rb[1] and all(torch.equal(torch.as_tensor(ra[0][k]), torch.as_tensor(rb[0][k])) for k in ra[0])
    same_w(a, b)


def test_zeroshot_scorer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    a = tiny(vocab=len(tok)); b = copy.deepcopy(a); G["offload_model"](b, "cpu", n_resident=1)
    reqs = [("The cat sat on", " the mat"), ("Paris is the capital of", " France"), ("1 2 3", " 4 5")] * 3
    ra = G["zs_loglik"](a, tok, [(c, t) for c, t in reqs], "cpu", tok_budget=64)
    rb = G["zs_loglik"](b, tok, [(c, t) for c, t in reqs], "cpu", tok_budget=64)
    assert ra == rb


def test_layered_loader():
    from safetensors.torch import save_file
    a = tiny(torch.bfloat16, L=5)
    root = tempfile.mkdtemp(); repo = "toy/llama-tiny"
    sd = {k: v.contiguous() for k, v in a.state_dict().items()}
    parts = [(0, 0, 2), (1, 2, 5)]
    for part, lo, hi in parts:
        pr = os.path.join(root, f"p{part}"); d = os.path.join(pr, repo.replace("/", "__")); os.makedirs(d + "/layers")
        a.config.save_pretrained(d)
        for f in os.listdir(TOK):
            if f.startswith("tokenizer") or f == "special_tokens_map.json":
                shutil.copy(os.path.join(TOK, f), d)
        for li in range(lo, hi):
            save_file({k: v for k, v in sd.items() if k.startswith(f"model.layers.{li}.")}, f"{d}/layers/L{li:03d}.safetensors")
        if part == 0:
            save_file({k: v for k, v in sd.items() if not k.startswith("model.layers.")}, f"{d}/top.safetensors")
        files = {}
        for r, _, fs in os.walk(d):
            for f in fs:
                files[os.path.relpath(os.path.join(r, f), d)] = hashlib.sha256(open(os.path.join(r, f), "rb").read()).hexdigest()
        json.dump({repo: {"revision": "x", "format": "qlab-per-layer-v14", "part": part, "layers": [lo, hi],
                          "has_top": part == 0, "files": files}}, open(os.path.join(pr, "qlab_assets_manifest.json"), "w"))
    os.environ["QLAB_LOCAL_ROOT"] = os.pathsep.join(os.path.join(root, f"p{p}") for p, _, _ in parts)
    try:
        b, tok = G["load_model_layered"](repo, "cpu", n_resident=2, threads=3)
        # reference: the standard HF path (from_pretrained keeps the rotary buffers in fp32, unlike .to(bf16))
        from transformers import AutoModelForCausalLM
        ref = tempfile.mkdtemp(); a.save_pretrained(ref)
        a = AutoModelForCausalLM.from_pretrained(ref, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        assert all(torch.equal(x, y) for x, y in zip(a.buffers(), b.buffers()))
        x = torch.stack(samples(2))
        with torch.no_grad():
            assert torch.equal(a(x).logits, b(x).logits)
        assert len(G["offload_engine"](b).layers) == 3
        # V14 (A46): source-file snapshot and AWQ replay restore the exact bits without a disk copy
        def state(m):
            return {k: v.detach().clone() for k, v in m.state_dict().items()}
        def scramble(m):
            with torch.no_grad():
                for p in G["decoder_layers"](m).parameters():
                    p.data.add_(1.0)
        def same(s1, s2):
            return s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1)
        s0 = state(b)
        snap = G["snapshot_weights"](b, from_source=True)
        assert "__src__" in snap
        scramble(b); assert not same(state(b), s0)
        G["restore_weights"](b, snap); assert same(state(b), s0), "source restore not exact"
        cal = samples(4)
        G["awq_transform"](b, cal, 3, 32, "cpu", chunk=2)
        s_awq = state(b); assert not same(s_awq, s0)
        try:
            G["snapshot_weights"](b, from_source=True); raise AssertionError("AWQ-transformed weights not refused")
        except AssertionError as e:
            assert "AWQ" in str(e), e
        snap2 = G["snapshot_weights"](b, from_source="awq")
        scramble(b); G["restore_weights"](b, snap2); assert same(state(b), s_awq), "AWQ replay not exact"
        # the transform itself equals the resident model's AWQ (bit-identical)
        c = AutoModelForCausalLM.from_pretrained(ref, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        G["configure_arch"](c)
        G["awq_transform"](c, cal, 3, 32, "cpu", chunk=2)
        sc_ = state(c); assert all(torch.equal(sc_[k], s_awq[k]) for k in sc_), "offloaded AWQ != resident AWQ"
        # a corrupted file must be caught by the sha check
        f = os.path.join(root, "p1", repo.replace("/", "__"), "layers", "L003.safetensors")
        raw = bytearray(open(f, "rb").read()); raw[-1] ^= 1; open(f, "wb").write(bytes(raw))
        try:
            G["load_model_layered"](repo, "cpu", n_resident=2, threads=3)
            raise AssertionError("sha mismatch not caught")
        except IOError:
            pass
    finally:
        del os.environ["QLAB_LOCAL_ROOT"]


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            t = time.time(); fn(); print(f"{name} OK ({time.time() - t:.1f}s)", flush=True)
    print("ALL OFFLOAD TESTS PASSED")
