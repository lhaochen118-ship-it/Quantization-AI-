# SDV-KV falsifier (plan §9: "a small diagnostic only if an independent empirical question exists").
# Question: on real LLM attention, what share of the per-token-RTN V-read-out error sits in heads/queries where
# token-axis error feedback helps? Preregistered revival rule (plan_v1/w1/W1-03/prereg_sdv_falsifier.md):
#   revive SDV-KV for GPU only if measured SD/RTN error ratio <= 0.8 on > 50% of the RTN-error mass (2-bit V),
#   on BOTH models; SDV-beta (per-head beta fitted on fit docs) is reported, not used for the rule.
import glob, json, math, os, random, subprocess, sys, time
try:
    import transformers.models.qwen3_5  # noqa: F401  (Qwen3.5 needs transformers >= 5)
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1"], check=True)
import torch, torch.nn.functional as F
torch.set_num_threads(os.cpu_count())
T0 = time.time()
OUT = "/kaggle/working"
def log(*a):
    m = f"[{time.time()-T0:7.1f}s] " + " ".join(map(str, a)); print(m, flush=True)
    open(f"{OUT}/run.log", "a").write(m + "\n")

MODELS = json.loads(os.environ["SDV_MODELS"])          # [[name, dirglob], ...]
CTX = int(os.environ.get("SDV_CTX", "4096"))
NQ = int(os.environ.get("SDV_NQ", "384"))
BITS = (2, 3, 4)
G = 128
SPLITS = glob.glob("/kaggle/input/**/qv1splits", recursive=True)[0]
TASKS = ["narrativeqa", "gov_report", "musique", "passage_retrieval_en", "lcc", "qmsum"]

def docs(tok, n):
    out = []
    for t in TASKS:
        for line in open(f"{SPLITS}/lb_{t}_dev.jsonl"):
            r = json.loads(line)
            ids = tok(r["context"], return_tensors="pt").input_ids[0]
            if ids.numel() >= CTX:
                out.append((t, r["_key"][:12], ids[:CTX])); break
        if len(out) >= n: break
    return out

def quant_rows(V, bits, beta):
    """V [R,T,d] fp32; bits [R]; beta [R]. Error feedback along T, scale computed on the carried input
    (no overload by construction). Returns dequantized [R,T,d] and #saturated entries."""
    R, T, d = V.shape
    qmax = (2.0 ** bits - 1).view(R, 1, 1)
    b = beta.view(R, 1)
    e = torch.zeros(R, d); out = torch.empty_like(V); nsat = 0
    for t in range(T):
        u = V[:, t] + b * e
        ug = u.view(R, d // G, G)
        mn = ug.amin(-1, keepdim=True).half().float()
        s = ((ug.amax(-1, keepdim=True) - mn) / qmax).half().float().clamp_min(1e-12)
        q = (torch.minimum(torch.round((ug - mn) / s).clamp_min(0), qmax) * s + mn).view(R, d)
        e = u - q
        nsat += int((e.abs().view(R, d // G, G) > s * 0.505 + 1e-6).sum())
        out[:, t] = q
    return out, nsat

CAP = {}
def cap_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    li = module.layer_idx
    T = query.shape[2]
    qi = CAP["qidx"]
    q = query[0, :, qi].float(); k = key[0].float(); v = value[0].float()      # [Hq,Nq,d] [Hkv,T,d]
    rep = q.shape[0] // k.shape[0]
    sc = torch.einsum("hqd,htd->hqt", q, k.repeat_interleave(rep, 0)) * (scaling or q.shape[-1] ** -0.5)
    mask = torch.arange(T)[None, :] > qi[:, None]
    A = torch.softmax(sc.masked_fill(mask[None], float("-inf")), -1)          # [Hq,Nq,T]
    CAP["layers"][li] = (A, v)
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)

def run_model(name, dglob):
    from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
    AttentionInterface.register("qv1cap", cap_attn)
    src = glob.glob(f"/kaggle/input/**/{dglob}", recursive=True)[0]
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation="qv1cap").eval()
    log("loaded", name, src)
    D = docs(tok, 4)
    fit, ev = D[:2], D[2:]
    rng = random.Random(0)
    qidx = torch.tensor(sorted(set(range(CTX - NQ // 2, CTX)) | set(rng.sample(range(CTX // 2, CTX - NQ // 2), NQ // 2))))
    CAP["qidx"] = qidx
    stats = {}   # (layer, kvh) -> [sum a_t a_{t+1}, sum a_{t+1}^2] over fit queries
    rows = []
    for phase, dd in (("fit", fit), ("eval", ev)):
        for task, key, ids in dd:
            CAP["layers"] = {}
            with torch.no_grad():
                model.model(ids.view(1, -1))
            for li, (A, v) in sorted(CAP["layers"].items()):
                Hq, Hkv = A.shape[0], v.shape[0]; rep = Hq // Hkv
                if phase == "fit":
                    for h in range(Hkv):
                        a = A[h * rep:(h + 1) * rep]
                        s = stats.setdefault((li, h), [0.0, 0.0])
                        s[0] += float((a[..., :-1] * a[..., 1:]).sum()); s[1] += float((a[..., 1:] ** 2).sum())
                    continue
                betas = torch.tensor([min(1.0, max(0.0, stats[(li, h)][0] / stats[(li, h)][1])) for h in range(Hkv)])
                meth = [("rtn", 0.0), ("sd", 1.0), ("sdb", None)]
                Vr, br, be = [], [], []
                for b in BITS:
                    for m, bb in meth:
                        Vr.append(v); br += [b] * Hkv; be.append(betas if bb is None else torch.full((Hkv,), bb))
                Vq, nsat = quant_rows(torch.cat(Vr, 0), torch.tensor(br, dtype=torch.float32), torch.cat(be))
                Vq = Vq.view(len(BITS), len(meth), Hkv, *v.shape[1:])
                y = torch.einsum("hqt,htd->hqd", A, v.repeat_interleave(rep, 0))
                a = A
                rho = (a[..., :-1] * a[..., 1:]).sum(-1) / (a * a).sum(-1)                       # [Hq,Nq]
                a2 = (a * a).sum(-1)
                for bi, b in enumerate(BITS):
                    errs = {}
                    for mi, (m, _) in enumerate(meth):
                        dv = (Vq[bi, mi] - v).repeat_interleave(rep, 0)
                        errs[m] = torch.linalg.vector_norm(torch.einsum("hqt,htd->hqd", a, dv), dim=-1)  # [Hq,Nq]
                    rows.append({"model": name, "task": task, "doc": key, "layer": li, "bits": b,
                                 "rho1": rho.flatten().tolist(), "a2": a2.flatten().tolist(),
                                 "ynorm": torch.linalg.vector_norm(y, dim=-1).flatten().tolist(),
                                 "err_rtn": errs["rtn"].flatten().tolist(), "err_sd": errs["sd"].flatten().tolist(),
                                 "err_sdb": errs["sdb"].flatten().tolist(), "betas": betas.tolist(), "nsat": nsat})
            log(phase, name, task, "done")
    del model
    return rows

def summarize(rows):
    S = {}
    for r in rows:
        k = (r["model"], r["bits"])
        s = S.setdefault(k, {"mass": 0.0, "mass_ok": 0.0, "e_rtn": 0.0, "e_sd": 0.0, "e_sdb": 0.0, "n": 0, "n_ok": 0, "rho_ge_068": 0, "nsat": 0})
        s["nsat"] += r["nsat"]
        for rho, er, es, eb in zip(r["rho1"], r["err_rtn"], r["err_sd"], r["err_sdb"]):
            m = er * er
            s["mass"] += m; s["e_rtn"] += m; s["e_sd"] += es * es; s["e_sdb"] += eb * eb; s["n"] += 1
            if es <= 0.8 * er: s["mass_ok"] += m; s["n_ok"] += 1
            s["rho_ge_068"] += rho >= 0.68
    out = {}
    for (m, b), s in S.items():
        out[f"{m}|{b}"] = {"share_rtn_error_mass_where_sd_le_0.8": s["mass_ok"] / s["mass"],
                           "share_queries_sd_le_0.8": s["n_ok"] / s["n"], "share_rows_rho1_ge_0.68": s["rho_ge_068"] / s["n"],
                           "aggregate_ratio_sd_over_rtn": math.sqrt(s["e_sd"] / s["e_rtn"]),
                           "aggregate_ratio_sdb_over_rtn": math.sqrt(s["e_sdb"] / s["e_rtn"]), "n_rows": s["n"], "nsat": s["nsat"]}
    return out

allrows = []
for name, dg in MODELS:
    rr = run_model(name, dg)
    with open(f"{OUT}/sdv_falsifier_rows.jsonl", "a") as f:
        for r in rr: f.write(json.dumps(r) + "\n")
    allrows += rr
    json.dump(summarize(allrows), open(f"{OUT}/summary.json", "w"), indent=1)
    log("model done", name)
summ = summarize(allrows)
rule = {m: summ[f"{m}|2"]["share_rtn_error_mass_where_sd_le_0.8"] > 0.5 for m, _ in MODELS}
summ["revival_rule_2bit"] = {"per_model": rule, "revive": all(rule.values())}
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
log(json.dumps(summ["revival_rule_2bit"]))
print("] DONE", flush=True)
