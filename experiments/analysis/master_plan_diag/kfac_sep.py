# Diagnostic D-KFAC: is per-element empirical Fisher s_rc = sum_t g_tr^2 x_tc^2
# approximately separable (rank-1 / Kronecker-diagonal) as f_r * a_c ?
import torch, json, sys, math, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download
import pandas as pd
torch.manual_seed(0); torch.set_num_threads(4)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B-Base"
NSEQ, L = int(sys.argv[2]) if len(sys.argv) > 2 else 8, 512
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32); model.eval()
p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset")
text = "\n\n".join(pd.read_parquet(p)["text"].tolist())
ids = tok(text[:2_000_000], return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(1)
starts = torch.randint(0, ids.numel() - L - 1, (NSEQ,), generator=g)
lins = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n}
acc = {n: None for n in lins}; X = {}
def fwd_hook(n):
    def h(m, inp, out):
        X[n] = inp[0].detach()
        out.register_hook(lambda gr, n=n: bwd(n, gr))
    return h
def bwd(n, gr):
    x = X[n].reshape(-1, X[n].shape[-1]); gg = gr.reshape(-1, gr.shape[-1])
    s = (gg ** 2).T @ (x ** 2)                      # m x n exact diag empirical Fisher (per-token outer)
    f = (gg ** 2).sum(0); a = (x ** 2).sum(0); T = x.shape[0]
    if acc[n] is None: acc[n] = [s, f, a, T]
    else: acc[n][0] += s; acc[n][1] += f; acc[n][2] += a; acc[n][3] += T
hs = [m.register_forward_hook(fwd_hook(n)) for n, m in lins.items()]
t0 = time.time()
for i, s0 in enumerate(starts):
    inp = ids[s0:s0 + L].unsqueeze(0)
    out = model(inp, labels=inp); out.loss.backward(); model.zero_grad(set_to_none=True)
    print(f"seq {i} loss {out.loss.item():.3f} t={time.time()-t0:.0f}s", flush=True)
res = {}
def rtn(w, b, gsz=128):
    m, n = w.shape; wg = w.reshape(m, n // gsz, gsz)
    mx = wg.abs().amax(-1, keepdim=True).clamp_min(1e-8); q = 2 ** (b - 1) - 1
    sc = mx / q; return ((wg / sc).round().clamp(-q - 1, q) * sc).reshape(m, n)
for n, (s, f, a, T) in acc.items():
    sep = torch.outer(f, a) / T
    ls, lsep = torch.log(s + 1e-30), torch.log(sep + 1e-30)
    # additive-in-log fit: log s = alpha_r + beta_c (two-way ANOVA, least squares)
    mu = ls.mean(); al = ls.mean(1, keepdim=True) - mu; be = ls.mean(0, keepdim=True) - mu
    fit = mu + al + be; r2_add = 1 - ((ls - fit) ** 2).sum() / ((ls - mu) ** 2).sum()
    r2_kfac = 1 - ((ls - lsep - (ls - lsep).mean()) ** 2).sum() / ((ls - mu) ** 2).sum()
    var_row, var_col = al.var().item(), be.var().item(); var_tot = ls.var().item()
    W = lins[n].weight.detach(); E = (rtn(W, 3) - W) ** 2
    d_exact, d_sep = (s * E).sum().item(), (sep * E).sum().item()
    # ranking agreement of 'which 12% of elements are most sensitive' (top mass)
    k = int(0.12 * s.numel()); top_e = set(torch.topk(s.flatten(), k).indices.tolist())
    top_s = set(torch.topk(sep.flatten(), k).indices.tolist()); jacc = len(top_e & top_s) / len(top_e | top_s)
    res[n] = dict(r2_additive_log=r2_add.item(), r2_kfac_log=r2_kfac.item(), var_log_row=var_row,
                  var_log_col=var_col, var_log_total=var_tot, damage_ratio_sep_over_exact=d_sep / d_exact,
                  top12_jaccard=jacc)
json.dump(res, open(f"kfac_sep_{MODEL.split('/')[-1]}.json", "w"), indent=1)
import statistics as st
for key in ["r2_additive_log", "r2_kfac_log", "var_log_row", "var_log_col", "var_log_total", "damage_ratio_sep_over_exact", "top12_jaccard"]:
    vals = [v[key] for v in res.values()]
    print(f"{key:30s} median {st.median(vals):.3f}  min {min(vals):.3f}  max {max(vals):.3f}")
for typ in ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]:
    vs = [v for k_, v in res.items() if k_.endswith(typ)]
    print(typ, "r2_add %.3f var_row %.2f var_col %.2f dmg_ratio %.3f" % (st.median([v["r2_additive_log"] for v in vs]), st.median([v["var_log_row"] for v in vs]), st.median([v["var_log_col"] for v in vs]), st.median([v["damage_ratio_sep_over_exact"] for v in vs])))
