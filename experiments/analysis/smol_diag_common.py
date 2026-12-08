"""Shared helpers for the SmolLM2 diagnosis (read-only on experiments/results)."""
import glob, json, math, os
import numpy as np
import torch

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODELS = {"q17b": "Qwen3-1.7B", "q4b": "Qwen3-4B", "smol17": "SmolLM2-1.7B"}
CELLS = [(2, 128), (2, 64), (2, 32), (3, 128), (3, 64), (3, 32), (4, 128)]
TIERS = [0, 2, 3, 4, 8, 16]


def job_dirs(m, b, g):
    """All dirs (job top + workers) holding results for (model, cell); rtx job preferred for q4b tiers."""
    base = f"wq-{m}-w{b}g{g}"
    out = []
    for suf in ["-rtx", "", "-gptqnoact"]:
        d = os.path.join(RES, base + suf)
        if not os.path.isdir(d):
            continue
        for sub in ["", "w0", "w1"]:
            dd = os.path.join(d, sub)
            if os.path.isfile(os.path.join(dd, "results.jsonl")):
                out.append(dd)
    return out


def rows(m, b, g):
    """tag -> (row, dir); first occurrence wins in order rtx > main > noact."""
    res = {}
    for d in job_dirs(m, b, g):
        for l in open(os.path.join(d, "results.jsonl")):
            r = json.loads(l)
            res.setdefault(r["tag"], (r, d))
    return res


def nll(d, tag):
    x = torch.load(os.path.join(d, f"nll_{tag}.pt"), weights_only=False)
    return np.asarray(x["wikitext2"], float), np.asarray(x["c4"], float)


def dr_path(m):
    """dr_curves are target-independent (E at g128, F output-Fisher): use the w3g64 job."""
    c = sorted(glob.glob(os.path.join(RES, f"wq-{m}-w3g64*", "**", "dr_curves.pt"), recursive=True))
    return c[0]


def load_dr(path):
    d = torch.load(path, weights_only=False, map_location="cpu")
    E = {k: v.double().numpy() for k, v in d["E"].items()}
    F = {k: v.double().numpy() for k, v in d["F"].items()}
    return E, F


def key_split(k):
    li, n = k.split("|")
    return int(li), n.split(".")[-1]


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if x.sum() <= 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def topshare(x, q):
    x = np.sort(np.asarray(x, float))[::-1]
    k = max(1, int(round(q * len(x))))
    return float(x[:k].sum() / max(x.sum(), 1e-300))


ASSETS = "/tmp/claude-0/s/157881563250/scratchpad/qlab-assets"
ASSET_DIR = {"q17b": "Qwen__Qwen3-1.7B-Base", "q4b": "Qwen__Qwen3-4B-Base", "smol17": "HuggingFaceTB__SmolLM2-1.7B"}


def cols_of(m, name):
    c = json.load(open(os.path.join(ASSETS, ASSET_DIR[m], "config.json")))
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    n = name.split(".")[-1]
    return {"o_proj": c["num_attention_heads"] * hd, "down_proj": c["intermediate_size"]}.get(n, c["hidden_size"])


def row_bits_cost(b, cols, group=128):
    if b == 0:
        return 0.0
    if b >= 16:
        return 16.0 * cols
    return b * cols + math.ceil(cols / group) * (16 + b)


def lagrangian_alloc(D, C, budget):
    """Copy of experiments/qlab/jobs.py:lagrangian_alloc (read-only reference)."""
    N, K = D.shape
    if C.min(1).sum() > budget:
        raise ValueError("infeasible")
    choose = lambda lam: np.argmin(D + lam * C, axis=1)
    cost = lambda ch: C[np.arange(N), ch].sum()
    lo, hi = 0.0, 1.0
    while cost(choose(hi)) > budget:
        hi *= 4.0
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
    ch = choose(hi)
    slack = budget - cost(ch)
    cur_d = D[np.arange(N), ch]; cur_c = C[np.arange(N), ch]
    dD = cur_d[:, None] - D; dC = C - cur_c[:, None]
    ok = (dC > 0) & (dD > 0)
    eff = np.where(ok, dD / np.where(dC > 0, dC, 1), -np.inf)
    best = eff.argmax(1)
    for i in np.argsort(-eff[np.arange(N), best]):
        k = best[i]
        if not np.isfinite(eff[i, k]):
            break
        if dC[i, k] <= slack:
            ch[i] = k; slack -= dC[i, k]
    return ch


def bpw_uniform(shapes, b, g):
    tot = sum(r * (row_bits_cost(b, c, g)) + 32 * c for (r, c) in shapes.values())
    return tot / sum(r * c for r, c in shapes.values())
