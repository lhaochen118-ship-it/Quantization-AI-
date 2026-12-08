# qlab.py — Quantization lab for Step 5 pilots (V10).
# Single-file library: inlined into every Kaggle job by build_jobs.py.
# Everything here is deterministic given seeds; every result row carries provenance.
import os, sys, json, time, math, gzip, random, hashlib, platform, subprocess, gc
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

T0 = time.time()
OUT = os.environ.get("QLAB_OUT", "/kaggle/working")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)


def log(*a):
    msg = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(OUT, "run.log"), "a") as fh:
        fh.write(msg + "\n")


def dump_json(name, obj):
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=str)


def append_jsonl(name, obj):
    with open(os.path.join(OUT, name), "a") as fh:
        fh.write(json.dumps(obj, default=str) + "\n")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sha256_tensor(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def device_info():
    info = {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
            "cpu_count": os.cpu_count()}
    try:
        import transformers; info["transformers"] = transformers.__version__
    except Exception as e:
        info["transformers"] = repr(e)
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["gpu_mem_gb"] = [round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)
                              for i in range(torch.cuda.device_count())]
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        info["nvidia_smi"] = ""
    return info


# ----------------------------------------------------------------------------------------------
# Data (raw files pinned by HF repo revision recorded in provenance)
# ----------------------------------------------------------------------------------------------
# Offline kernels (RTX/L4 competition-grant tiers forbid internet, A20): the asset kernel stages real files (no HF cache
# symlinks) under QLAB_LOCAL_ROOT/<owner>__<name>/<file>, plus qlab_assets_manifest.json with revision + sha256.
def _asset_roots():
    r = os.environ.get("QLAB_LOCAL_ROOT")
    return [x for x in r.split(os.pathsep) if x] if r else []


def local_asset(repo, filename=""):
    """Offline mode (QLAB_LOCAL_ROOT = one or more asset roots joined by os.pathsep, e.g. the shared public dataset
    plus per-account model kernels): path of <root>/<owner>__<name>/<filename> in the first root that has it."""
    roots = _asset_roots()
    if not roots:
        return None
    for root in roots:
        p = os.path.join(root, repo.replace("/", "__"), filename)
        if os.path.exists(p):
            return p
        if p.endswith(".gz") and os.path.exists(p[:-3]):
            return p[:-3]              # Kaggle datasets auto-decompress *.gz on ingest (A24)
    raise FileNotFoundError(f"offline mode: asset {repo}/{filename} missing under {roots}")


# sha256 of the DECOMPRESSED content of staged .gz assets (Kaggle stores them decompressed)
GZ_CONTENT_SHA256 = {
    "en/c4-train.00000-of-01024.json.gz": "de0723fdb55d5b9a5e4e3f1cd7683bac68f8f235314ae423adb1f87ab5926d16",
    "en/c4-validation.00000-of-00008.json.gz": "7838bd5f9bdaf2ae9bb06307242fadd66679b995cd4320deb344e3a4a4871f9a",
}


def open_text(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p, "rt")


def asset_manifest():
    """Union of the manifests of all asset roots (first root wins on a repo present twice)."""
    m = {}
    for root in reversed(_asset_roots()):
        f = os.path.join(root, "qlab_assets_manifest.json")
        if os.path.exists(f):
            m.update(json.load(open(f)))
    return m


def hf_file(repo, filename, repo_type="dataset"):
    lp = local_asset(repo, filename)
    if lp is not None:
        m = asset_manifest().get(repo, {})
        sha = hashlib.sha256(open(lp, "rb").read()).hexdigest()
        rec = {"repo": repo, "file": filename, "revision": m.get("revision"), "sha256": sha,
               "staged_sha256": m.get("files", {}).get(filename), "offline": True}
        if not lp.endswith(filename):
            # decompressed by Kaggle: the staged sha is of the .gz -> check the content hash instead
            exp = GZ_CONTENT_SHA256.get(filename)
            rec.update(decompressed=True, content_sha256_expected=exp)
            if exp is not None and exp != sha:
                raise RuntimeError(f"offline asset {repo}/{filename}: content sha256 {sha} != expected {exp}")
        PROV.setdefault("data_files", []).append(rec)
        return lp
    from huggingface_hub import hf_hub_download, HfApi
    p = hf_hub_download(repo, filename, repo_type=repo_type)
    try:
        sha = (HfApi().dataset_info(repo) if repo_type == "dataset" else HfApi().model_info(repo)).sha
    except Exception as e:
        sha = f"unknown:{e!r}"
    PROV.setdefault("data_files", []).append({"repo": repo, "file": filename, "revision": sha,
                                             "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()})
    return p


PROV = {}


def load_wikitext2_test_text():
    import pandas as pd
    p = hf_file("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
    return "\n\n".join(pd.read_parquet(p)["text"].tolist())


def load_c4_json(split):
    fn = "en/c4-train.00000-of-01024.json.gz" if split == "train" else "en/c4-validation.00000-of-00008.json.gz"
    p = hf_file("allenai/c4", fn)
    docs = []
    with open_text(p) as fh:
        for line in fh:
            docs.append(json.loads(line)["text"])
    return docs


def load_gsm8k(split):
    import pandas as pd
    p = hf_file("openai/gsm8k", f"main/{split}-00000-of-00001.parquet")
    return pd.read_parquet(p).to_dict("records")


def eval_windows_wikitext(tok, seqlen):
    ids = tok(load_wikitext2_test_text(), return_tensors="pt").input_ids[0]
    n = ids.numel() // seqlen
    return [ids[i * seqlen:(i + 1) * seqlen] for i in range(n)]


def eval_windows_c4(tok, seqlen, nsamples=256):
    # GPTQ-repo convention: first 1100 validation docs joined by " ", first nsamples*seqlen tokens.
    docs = load_c4_json("validation")
    ids = tok(" ".join(docs[:1100]), return_tensors="pt").input_ids[0][: nsamples * seqlen]
    n = ids.numel() // seqlen
    return [ids[i * seqlen:(i + 1) * seqlen] for i in range(n)]


def calib_c4(tok, nsamples, seqlen, seed=0):
    # GPTQ-repo convention: random train docs longer than seqlen, random window.
    docs = load_c4_json("train")
    rng = random.Random(seed)
    out = []
    while len(out) < nsamples:
        d = docs[rng.randint(0, len(docs) - 1)]
        ids = tok(d, return_tensors="pt").input_ids[0]
        if ids.numel() <= seqlen:
            continue
        s = rng.randint(0, ids.numel() - seqlen - 1)
        out.append(ids[s:s + seqlen])
    return out


# ----------------------------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------------------------
def load_model(name, dtype=None, device=None, attn="sdpa"):
    device = device or DEV
    if dtype is None:
        dtype = torch.bfloat16 if (device == "cpu" or torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import HfApi
    src = local_asset(name) or name
    if src != name:
        PROV["model_source"] = {"repo": name, "offline_dir": src, "revision": asset_manifest().get(name, {}).get("revision")}
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype, attn_implementation=attn)
    model.to(device).eval()
    model.config.use_cache = False
    configure_arch(model)
    if dtype == torch.float16:
        # fp16 overflow guard (pre-Ampere GPUs, e.g. T4, have no fast bf16): probe a long forward; if any activation
        # is non-finite, reload in fp32 when it fits, else stop loudly rather than report garbage numbers.
        txt = ("The quick brown fox jumps over the lazy dog. In 1905 Einstein published four papers that changed "
               "physics; the results were later confirmed by many independent experiments. ") * 40
        ids = tok(txt, return_tensors="pt").input_ids[:, :1024].to(device)
        with torch.no_grad():
            out = model(ids, output_hidden_states=True)
        bad = [i for i, h in enumerate(out.hidden_states) if not torch.isfinite(h).all()]
        if bad or not torch.isfinite(out.logits).all():
            nbytes = sum(p.numel() for p in model.parameters()) * 4
            free = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 1 << 40
            log(f"fp16 overflow at hidden states {bad[:5]} -> {'fp32' if nbytes < 0.6 * free else 'ABORT'}")
            if nbytes >= 0.6 * free:
                raise RuntimeError("fp16 overflow and fp32 does not fit on this GPU")
            del model, out; torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation=attn)
            model.to(device).eval(); model.config.use_cache = False
            dtype = torch.float32
        else:
            del out
    try:
        rev = HfApi().model_info(name).sha
    except Exception as e:
        rev = f"unknown:{e!r}"
    PROV["model"] = {"name": name, "revision": rev, "dtype": str(dtype)}
    return model, tok


def decoder_layers(model):
    return model.model.layers


LINEAR_GROUPS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                 ["self_attn.o_proj"],
                 ["mlp.gate_proj", "mlp.up_proj"],
                 ["mlp.down_proj"]]
LINEAR_NAMES = [n for g in LINEAR_GROUPS for n in g]
_ARCH_GROUPS = {
    # Llama / Qwen2 / Qwen3 / Mistral / SmolLM2 (llama): separate projections
    "default": [list(g) for g in LINEAR_GROUPS],
    # Phi-3 / Phi-3.5: fused qkv and gate_up projections (rows = concatenated outputs; same input per module)
    "phi3": [["self_attn.qkv_proj"], ["self_attn.o_proj"], ["mlp.gate_up_proj"], ["mlp.down_proj"]],
}


def configure_arch(model):
    """Point LINEAR_GROUPS / LINEAR_NAMES at this model's linear layers (mutated IN PLACE: every user reads them at
    call time). Verifies every listed module exists in every decoder layer and that no Linear is left out."""
    mt = getattr(model.config, "model_type", "default")
    groups = _ARCH_GROUPS.get(mt, _ARCH_GROUPS["default"])
    LINEAR_GROUPS[:] = [list(g) for g in groups]
    LINEAR_NAMES[:] = [n for g in groups for n in g]
    for li, layer in enumerate(decoder_layers(model)):
        lin = {n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        if lin != set(LINEAR_NAMES):
            raise RuntimeError(f"arch {mt}: layer {li} linears {sorted(lin)} != configured {LINEAR_NAMES}")
    PROV["arch"] = {"model_type": mt, "linear_groups": LINEAR_GROUPS}
    return mt


def get_sub(mod, name):
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


# ----------------------------------------------------------------------------------------------
# Quantizer primitives (asymmetric uniform, per-row bits, fp16 scales, integer zero points)
# ----------------------------------------------------------------------------------------------
def qparams(x, maxq):
    """x: [rows, n] fp32; maxq: [rows,1] fp32 (2^b-1). Returns scale,zero [rows,1] (scale rounded to fp16)."""
    xmin = torch.minimum(x.min(dim=1, keepdim=True)[0], torch.zeros_like(x[:, :1]))
    xmax = torch.maximum(x.max(dim=1, keepdim=True)[0], torch.zeros_like(x[:, :1]))
    tie = (xmax == xmin)
    xmin = torch.where(tie, xmin - 1, xmin)
    xmax = torch.where(tie, xmax + 1, xmax)
    scale = ((xmax - xmin) / maxq).half().float()          # stored as fp16
    scale = torch.where(scale == 0, torch.full_like(scale, 2.0 ** -24), scale)
    zero = torch.clamp(torch.round(-xmin / scale), torch.zeros_like(maxq), maxq)
    return scale, zero


def qdq(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, torch.zeros_like(maxq), maxq)
    return scale * (q - zero)


def bits_to_maxq(bits_rows, device):
    b = torch.as_tensor(bits_rows, device=device, dtype=torch.float32).view(-1, 1)
    return (2.0 ** b) - 1.0


def rtn_quantize_weight(W, bits_rows, group):
    """RTN with per-row bit widths. bits 0 => zero row; bits>=16 => keep."""
    W = W.float()
    rows, cols = W.shape
    bits_rows = torch.as_tensor(bits_rows, device=W.device).view(-1)
    Q = W.clone()
    qmask = (bits_rows > 0) & (bits_rows < 16)
    Q[bits_rows == 0] = 0
    if qmask.any():
        Wq = W[qmask]
        maxq = bits_to_maxq(bits_rows[qmask], W.device)
        out = torch.empty_like(Wq)
        for c in range(0, cols, group):
            blk = Wq[:, c:c + group]
            s, z = qparams(blk, maxq)
            out[:, c:c + group] = qdq(blk, s, z, maxq)
        Q[qmask] = out
    return Q


# ----------------------------------------------------------------------------------------------
# GPTQ (Frantar et al. 2023) — faithful port of the reference algorithm, with per-row bit widths.
# act_order=True uses dynamic groups in permuted order (desc_act / g_idx format, Marlin/ExLlama-legal).
# Rows are independent given H, so per-row bits give exactly the same row as a uniform run at that bit.
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def gptq_quantize(W, H, bits_rows, group=128, blocksize=128, percdamp=0.01, act_order=True):
    W = W.clone().float()
    rows, cols = W.shape
    dev = W.device
    bits_rows = torch.as_tensor(bits_rows, device=dev).view(-1)
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
    if not bool(torch.isfinite(H).all()):
        # never "repair" silently: a non-finite H means the calibration activations overflowed (fp16)
        raise FloatingPointError(f"gptq: non-finite Hessian ({int((~torch.isfinite(H)).sum())} entries); "
                                 f"calibration activations overflowed -> run this model in bf16/fp32")
    idx = torch.arange(cols, device=dev)
    mdiag = torch.mean(torch.diag(H))
    L = None
    for k in range(4):                  # AutoGPTQ-style: escalate damping only if H is numerically indefinite
        Hd = H.clone()
        Hd[idx, idx] += percdamp * (10 ** k) * mdiag
        L, info = torch.linalg.cholesky_ex(Hd)
        if int(info) == 0:
            if k:
                PROV.setdefault("gptq_damp_escalations", []).append(percdamp * 10 ** k)
            break
    else:
        raise torch.linalg.LinAlgError(f"gptq: Hessian not PD even at damp={percdamp * 1000}")
    H = Hd
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    keep = bits_rows >= 16
    zero_rows = bits_rows == 0
    qrows = ~(keep | zero_rows)
    maxq = bits_to_maxq(torch.where(qrows, bits_rows, torch.full_like(bits_rows, 8)), dev)  # dummy 8 for non-q rows
    Q = torch.zeros_like(W)
    scale = zero = None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if (i1 + i) % group == 0:
                scale, zero = qparams(W[:, i1 + i:i1 + i + group], maxq)
            q = qdq(w.unsqueeze(1), scale, zero, maxq).flatten()
            q = torch.where(keep, w, q)
            q = torch.where(zero_rows, torch.zeros_like(w), q)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
        # NOTE: group params computed lazily on the *updated* W — identical to reference gptq.py
    if act_order:
        invperm = torch.argsort(perm)
        Q = Q[:, invperm]
    return Q


def row_output_error(W, Q, H):
    """Exact per-row output error  (w-q) H (w-q)^T  (H is the *undamped* Gram matrix / ntokens)."""
    D = (W.float() - Q.float())
    return ((D @ H) * D).sum(dim=1)


# ----------------------------------------------------------------------------------------------
# Byte ledger (bits per weight over all decoder-block linear weights; embeddings/lm_head kept 16-bit
# for every method and reported separately).
#   quantized row (b in 2..8), group g: b*cols + ngroups*(16 fp16 scale + b zero)
#   act_order g_idx: 32 bits per input column (shared by all rows of the matrix)
#   zero row: 0 ; fp16 row: 16*cols ; mixed-row matrix: +16 bits/row permutation + 4 bits/row tier id
# ----------------------------------------------------------------------------------------------
def row_bits_cost(b, cols, group):
    if b == 0:
        return 0.0
    if b >= 16:
        return 16.0 * cols
    ng = math.ceil(cols / group)
    return b * cols + ng * (16 + b)


def matrix_bits(bits_rows, cols, group, act_order=True):
    br = [int(x) for x in bits_rows]
    tot = sum(row_bits_cost(b, cols, group) for b in br)
    if act_order and any(2 <= b <= 8 for b in br):
        tot += 32 * cols
    if len(set(br)) > 1:
        tot += 20 * len(br)
    return tot


# ----------------------------------------------------------------------------------------------
# Hessian collection
# ----------------------------------------------------------------------------------------------
class HessAcc:
    def __init__(self, cols, dev):
        self.H = torch.zeros(cols, cols, device=dev, dtype=torch.float32)
        self.n = 0.0

    def add(self, x, w=None):
        x = x.reshape(-1, x.shape[-1]).float()
        if w is not None:
            x = x * w.reshape(-1, 1).float().sqrt()
            self.n += float(w.sum())
        else:
            self.n += x.shape[0]
        self.H.addmm_(x.t(), x)

    def get(self):
        return self.H / max(self.n, 1.0)


FORCE_CACHE_CPU = False   # tests only


def cache_device(model, samples, dev):
    """Where the per-sample layer-input cache lives. On small GPUs (T4 16 GB) a 4B model (8 GB fp16) + two
    copies of a 128x2048 activation cache + GPTQ work buffers do not fit; the cache then lives in host RAM and is
    streamed layer by layer (cost ~0.1-0.3 s per pass over the cache, negligible vs GPTQ)."""
    if FORCE_CACHE_CPU:
        return "cpu"
    if not (torch.cuda.is_available() and str(dev).startswith("cuda")):
        return dev
    p = next(model.parameters())
    model_b = sum(q.numel() for q in model.parameters()) * p.element_size()
    ntok = sum(s.numel() for s in samples)
    cache_b = ntok * model.config.hidden_size * p.element_size()
    total = torch.cuda.get_device_properties(0).total_memory
    return dev if model_b + 3 * cache_b < 0.6 * total else "cpu"


def capture_layer0_inputs(model, samples, dev):
    """Run embeddings for each sample; return list of (hidden, kwargs) at the input of layer 0.
    hidden is stored on cache_device() (GPU, or host RAM on small GPUs); kwargs stay on dev."""
    layers = decoder_layers(model)
    store = []
    cdev = cache_device(model, samples, dev)
    PROV["layer_cache_device"] = str(cdev)

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, hs, *args, **kwargs):
            kw = {k: v for k, v in kwargs.items() if k in ("attention_mask", "position_ids", "position_embeddings")}
            store.append((hs.detach().to(cdev), kw))
            raise ValueError("caught")

    layers[0] = Catcher(layers[0])
    for s in samples:
        try:
            model((s.view(1, -1) if s.dim() == 1 else s).to(dev))
        except ValueError as e:
            if str(e) != "caught":
                raise
    layers[0] = layers[0].m
    return store


def run_layer(layer, hs, kw):
    """Run one decoder layer; the input may live in host RAM (see cache_device), the output goes back there."""
    cdev = hs.device
    dev = next(layer.parameters()).device
    out = layer(hs.to(dev, non_blocking=True), **kw)
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.to(cdev) if cdev != dev else out


# ----------------------------------------------------------------------------------------------
# Sequential (true-sequential) layer-wise quantization driver.
#   quantize_fn(layer_idx, name, module, H) -> new weight (fp32) ; called group by group
#   token_weights: optional list (per sample) of [seq] tensors (FORQ-style weighting of H)
# ----------------------------------------------------------------------------------------------
def _hook_groups(layer, groups, accs, cur):
    """One shared Hessian per group (all modules of a group read the same input)."""
    handles = []
    for gi, group in enumerate(groups):
        m = get_sub(layer, group[0])
        def hook(mod, inp, out, gi=gi):
            accs[gi].add(inp[0], cur["w"])
        handles.append(m.register_forward_hook(hook))
    return handles


@torch.no_grad()
def sequential_quantize(model, samples, quantize_group_fn, dev, token_weights=None, log_every=7):
    """True-sequential layer-wise PTQ. quantize_group_fn(li, names, mods, H) -> list of new fp32 weights.
    Inputs of every group come from the already-quantized prefix of the network (GPTQ reference protocol)."""
    layers = decoder_layers(model)
    cache = capture_layer0_inputs(model, samples, dev)
    cur = {"w": None}
    for li, layer in enumerate(layers):
        for group in LINEAR_GROUPS:
            mods = [get_sub(layer, n) for n in group]
            accs = [HessAcc(mods[0].in_features, dev)]
            handles = _hook_groups(layer, [group], accs, cur)
            for si, (hs, kw) in enumerate(cache):
                cur["w"] = None if token_weights is None else token_weights[si].to(dev)
                run_layer(layer, hs, kw)
            for h in handles:
                h.remove()
            new_ws = quantize_group_fn(li, group, mods, accs[0].get())
            for m, Wn in zip(mods, new_ws):
                m.weight.data.copy_(Wn.to(m.weight.dtype))
            del accs
        for si in range(len(cache)):      # in place: never two full caches alive at once
            hs, kw = cache[si]
            cache[si] = (run_layer(layer, hs, kw), kw)
            del hs
        if li % log_every == 0 or li == len(layers) - 1:
            log(f"  seq-quant layer {li} done")
    del cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def collect_fp_layer_stats(model, samples, dev, per_group_fn, token_weights=None):
    """Non-modifying pass over the FP model: per_group_fn(li, names, mods, H) with FP-input Hessians."""
    layers = decoder_layers(model)
    cache = capture_layer0_inputs(model, samples, dev)
    cur = {"w": None}
    for li, layer in enumerate(layers):
        accs = [HessAcc(get_sub(layer, g[0]).in_features, dev) for g in LINEAR_GROUPS]
        handles = _hook_groups(layer, LINEAR_GROUPS, accs, cur)
        for si in range(len(cache)):      # in place: the previous layer's activations are freed as we go
            cur["w"] = None if token_weights is None else token_weights[si].to(dev)
            hs, kw = cache[si]
            cache[si] = (run_layer(layer, hs, kw), kw)
            del hs
        for h in handles:
            h.remove()
        for gi, group in enumerate(LINEAR_GROUPS):
            per_group_fn(li, group, [get_sub(layer, n) for n in group], accs[gi].get())
        del accs
    del cache


def gptq_group(mods, H, bits_per_module, group=128, act_order=True, percdamp=0.01):
    """GPTQ on a group of modules sharing H: rows of all modules are concatenated (rows independent).
    bits_per_module: list of per-row bit tensors (one per module)."""
    W = torch.cat([m.weight.data.float() for m in mods], 0)
    b = torch.cat([torch.as_tensor(x, device=W.device).view(-1) for x in bits_per_module])
    Q = gptq_quantize(W, H, b, group=group, act_order=act_order, percdamp=percdamp)
    out, o = [], 0
    for m in mods:
        out.append(Q[o:o + m.out_features]); o += m.out_features
    return out


# ----------------------------------------------------------------------------------------------
# Output-channel Fisher (diag of E[(dL/dy)^2]) for every decoder linear, via backward hooks.
# ----------------------------------------------------------------------------------------------
def output_fisher(model, samples, dev):
    layers = decoder_layers(model)
    fis = {}
    handles = []
    ntok = [0]
    for li, layer in enumerate(layers):
        for n in LINEAR_NAMES:
            m = get_sub(layer, n)
            fis[(li, n)] = torch.zeros(m.out_features, device=dev, dtype=torch.float64)

            def bh(mod, gin, gout, key=(li, n)):
                g = gout[0].reshape(-1, gout[0].shape[-1]).double()
                fis[key] += (g * g).sum(0)
            handles.append(m.register_full_backward_hook(bh))
    for p in model.parameters():
        p.requires_grad_(False)
    emb = model.get_input_embeddings()
    eh = emb.register_forward_hook(lambda mod, i, o: o.requires_grad_(True))
    # Loss = summed next-token CE, computed from the final hidden states in 1024-position chunks, each chunk
    # checkpointed: the [T, 150k] fp32 logits/softmax are never all alive (they OOM a 16 GB T4 at T=2048).
    # Context: 2048 (the calibration length) by default; >3B models on small GPUs use 512. If a context still
    # does not fit, restart the whole estimate at ctx/4 (never mix contexts). The used ctx is in PROV.
    nparam = sum(p.numel() for p in model.parameters())
    gmem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 1e9
    ctx = 2048 if gmem > 40 or nparam < 2.5e9 else 512
    lscale = lscale0 = 256.0 if next(model.parameters()).dtype == torch.float16 else 1.0
    lm = model.lm_head
    retries = []                       # (ctx, lscale, reason) of every abandoned attempt -> PROV

    class _NonFinite(Exception):
        pass

    def finite_now():
        return bool(torch.isfinite(torch.stack([v.sum() for v in fis.values()])).all())

    def chunk_ce(h, t):
        return F.cross_entropy(lm(h).float(), t, reduction="sum")

    while True:
        oom = nonfin = False
        try:
            for v in fis.values():
                v.zero_()
            ntok[0] = 0
            for s in samples:
                for piece in s.view(-1).split(ctx):
                    if piece.numel() < 2:
                        continue
                    ids = piece.view(1, -1).to(dev)
                    hs = model.model(ids).last_hidden_state[0, :-1]
                    tgt = ids[0, 1:]
                    loss = sum(torch.utils.checkpoint.checkpoint(chunk_ce, hs[a:a + 1024], tgt[a:a + 1024],
                                                                 use_reentrant=False)
                               for a in range(0, hs.shape[0], 1024))
                    # fp16 models: static loss scale S (as in AMP) so small dL/dy do not flush to zero; Fisher /= S^2.
                    (loss * lscale).backward()
                    ntok[0] += tgt.numel()
                    del hs, loss
                # fp16 overflow (inf/nan grads) is detected per sample (fail fast) -> restart, never mix attempts
                if not finite_now():
                    raise _NonFinite()
        except torch.OutOfMemoryError:
            if ctx <= 128:
                raise
            oom = True                 # handled after the except block, when the traceback (and its tensors) is gone
        except _NonFinite:
            nonfin = True
        if not (oom or nonfin):
            break
        hs = loss = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if oom:
            retries.append((ctx, lscale, "oom"))
            log(f"output_fisher: OOM at ctx={ctx} -> restarting at ctx={ctx // 4}")
            ctx //= 4
        elif lscale > 1.0:             # AMP-style backoff of the static loss scale
            retries.append((ctx, lscale, "nonfinite"))
            log(f"output_fisher: non-finite grads at ctx={ctx}, scale={lscale} -> restarting at scale={lscale / 16}")
            lscale = max(lscale / 16, 1.0)
        elif ctx > 128:                # overflow without scaling: activations too large over a long context
            retries.append((ctx, lscale, "nonfinite"))
            log(f"output_fisher: non-finite grads at ctx={ctx}, scale=1 -> restarting at ctx={ctx // 4}, "
                f"scale={lscale0}")
            ctx //= 4
            lscale = lscale0           # shorter context: the original scale again (fp16 underflow protection)
        else:
            raise RuntimeError("output_fisher: non-finite gradients even at ctx=128, loss scale 1")
    PROV["fisher_ctx"] = ctx
    PROV["fisher_loss_scale"] = lscale
    PROV["fisher_retries"] = retries
    eh.remove()
    for h in handles:
        h.remove()
    bad = [k for k, v in fis.items() if not torch.isfinite(v).all()]
    if bad:
        raise RuntimeError(f"non-finite Fisher in {len(bad)} matrices (e.g. {bad[:3]})")
    return {k: (v / (ntok[0] * lscale * lscale)).float() for k, v in fis.items()}


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def eval_ppl(model, windows, dev, bs=1, return_per_window=True):
    nlls = []
    for i in range(0, len(windows), bs):
        x = torch.stack(windows[i:i + bs]).to(dev)
        hs = model.model(x).last_hidden_state
        for r in range(x.shape[0]):
            nll = []
            for a in range(0, x.shape[1] - 1, 1024):   # chunked fp32 log-softmax (vocab 150k) to bound memory
                lp = F.log_softmax(model.lm_head(hs[r, a:min(a + 1024, x.shape[1] - 1)]).float(), -1)
                nll.append(-lp.gather(-1, x[r, a + 1:a + 1 + lp.shape[0]].unsqueeze(-1)).squeeze(-1))
                del lp
            nlls.append(float(torch.cat(nll).double().mean()))
        del hs
    ppl = math.exp(sum(nlls) / len(nlls))
    return (ppl, nlls) if return_per_window else ppl


def paired_bootstrap(a, b, B=10000, seed=0):
    """Mean difference (b - a) of per-window NLL with 95% CI; windows are the resampling unit."""
    a = np.asarray(a); b = np.asarray(b); d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    bs = d[idx].mean(axis=1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "p_le0": float((bs <= 0).mean())}


def snapshot_weights(model):
    return {(li, n): get_sub(l, n).weight.data.detach().clone().cpu()
            for li, l in enumerate(decoder_layers(model)) for n in LINEAR_NAMES}


def restore_weights(model, snap):
    for (li, n), w in snap.items():
        get_sub(decoder_layers(model)[li], n).weight.data.copy_(w.to(get_sub(decoder_layers(model)[li], n).weight.device))


def finish(extra=None):
    PROV["device"] = device_info()
    PROV["wall_seconds"] = time.time() - T0
    if extra:
        PROV.update(extra)
    dump_json("provenance.json", PROV)
    log("DONE")
