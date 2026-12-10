"""V14 WP3 (CPU only, from stored V10-V13 job outputs): T2 duality certificate, T3 closed-form gain vs measured dNLL,
T4 rotation decomposition. Inputs per job dir: dr_curves.pt (E per row per tier, output Fisher F), provenance.json (cfg),
summary.json (budget), alloc_tier_row_fisher_234.pt (chosen bits), nll_*.pt (per-window NLL).
Usage: python3 theory_v14.py [results_dir] [out_json]"""
import glob, json, math, os, sys
import numpy as np, torch

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
OUTF = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "theory_v14_out.json")
TIERS_FULL = [0, 2, 3, 4, 8, 16]
T234 = [2, 3, 4]


def row_bits_cost(b, cols, group):
    return b * cols + math.ceil(cols / group) * (16 + b)


def matrix_bits(r, b, cols, group, act_order=True):
    return r * row_bits_cost(b, cols, group) + (32 * cols if act_order else 0)


def shapes_of(E):
    rows = {k: v.shape[0] for k, v in E.items()}
    out = {}
    for k, r in rows.items():
        li, n = k.split("|")
        g = lambda name: rows.get(f"{li}|{name}")
        hid = g("self_attn.o_proj")
        if n.endswith("o_proj"):
            c = g("self_attn.q_proj") or hid
        elif n.endswith("down_proj"):
            c = g("mlp.up_proj") or (g("mlp.gate_up_proj") // 2)
        else:
            c = hid
        out[k] = (r, c)
    return out


def dual_bound(D, C, B):
    """max_lam  sum_i min_k (D_ik + lam C_ik) - lam B  (Lagrangian dual = LP relaxation of the MCKP)."""
    def g(lam):
        v = D + lam * C
        k = v.argmin(1)
        return float(v[np.arange(len(k)), k].sum() - lam * B), float(C[np.arange(len(k)), k].sum() - B)
    lo, hi = 0.0, 1.0
    while g(hi)[1] > 0:
        hi *= 4
    if g(lo)[1] <= 0:
        return g(lo)[0], 0.0
    for _ in range(200):
        mid = math.sqrt(lo * hi) if lo > 0 else hi / 1e9
        if g(mid)[1] > 0:
            lo = mid
        else:
            hi = mid
        if hi / max(lo, 1e-300) < 1 + 1e-13:
            break
    return max(g(lo)[0], g(hi)[0]), hi


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(R, "*"))):
        need = ["dr_curves.pt", "provenance.json", "summary.json", "alloc_tier_row_fisher_234.pt"]
        if not all(os.path.exists(os.path.join(d, f)) for f in need):
            continue
        prov = json.load(open(os.path.join(d, "provenance.json"))); cfg = prov.get("cfg", {})
        summ = json.load(open(os.path.join(d, "summary.json")))
        dr = torch.load(os.path.join(d, "dr_curves.pt"))
        al = torch.load(os.path.join(d, "alloc_tier_row_fisher_234.pt"))
        E = {k: v.double().numpy() for k, v in dr["E"].items()}; Fi = {k: v.double().numpy() for k, v in dr["F"].items()}
        tiers = dr.get("tiers", TIERS_FULL); ci = [tiers.index(b) for b in T234]
        shp = shapes_of(E); keys = sorted(E)
        TG = int(prov.get("tier_group", cfg.get("tier_group", 128)))
        b0, g0 = summ["target"]
        total_w = sum(r * c for r, c in shp.values())
        B = summ["budget_bpw"] * total_w - sum(32 * c + 20 * r for r, c in shp.values())
        D = np.concatenate([E[k][:, ci] * Fi[k][:, None] for k in keys])
        C = np.concatenate([np.tile([row_bits_cost(b, shp[k][1], TG) for b in T234], (shp[k][0], 1)) for k in keys])
        ch = np.concatenate([np.array([T234.index(int(b)) for b in al[k].tolist()]) for k in keys])
        P = float(D[np.arange(len(ch)), ch].sum()); used = float(C[np.arange(len(ch)), ch].sum())
        LB, lam = dual_bound(D, C, B)
        rec = {"job": os.path.basename(d), "model": cfg.get("model", prov.get("model", {}).get("name")), "target": [b0, g0],
               "tier_group": TG, "base": cfg.get("base"), "seed": cfg.get("seed"), "budget_override": cfg.get("budget_bpw"),
               "P": P, "dual_LB": LB, "rel_gap": (P - LB) / P, "feasible": used <= B + 1e-6, "slack_bits": B - used,
               "pred_stored": summ.get("variants", {}).get("tier_row_fisher_234", {}).get("pred"), "n_rows": int(len(ch))}
        # T3: high-rate model E_r(b) ~ c_r 4^-b ; w_r = f_r c_r ; continuous water-filling ratio (cost ~ cols)
        cw = np.concatenate([np.exp(np.log(np.clip(E[k][:, ci], 1e-300, None)).mean(1) + np.log(4.0) * 3) * Fi[k] for k in keys])
        cols = np.concatenate([np.full(shp[k][0], shp[k][1], dtype=np.float64) for k in keys])
        ok = cw > 0
        x = np.log(cw[ok] / cols[ok]); wts = cols[ok] / cols[ok].sum()
        rec["T3_log_gain_cont"] = float(np.log((cw[ok]).sum() / cols[ok].sum()) - (wts * x).sum())   # log(AM/GM), >= 0
        rec["T3_sd_logw"] = float(np.sqrt((wts * (x - (wts * x).sum()) ** 2).sum()))
        fl = np.concatenate([Fi[k] for k in keys]); cl = cw / np.where(fl > 0, fl, np.nan)
        rec["T4_sd_log_f"] = float(np.nanstd(np.log(fl[fl > 0])))
        rec["T4_sd_log_c"] = float(np.nanstd(np.log(cl[np.isfinite(cl) & (cl > 0)])))
        if b0 in T234 and g0 == TG:
            j = T234.index(b0)
            rec["proxy_uniform"] = float(D[:, j].sum()); rec["log_proxy_ratio"] = float(np.log(P / rec["proxy_uniform"]))
        # measured dNLL: tier vs GPTQ act-order, same job, WikiText2 windows
        sfx = cfg.get("tag_suffix", "")
        ft = glob.glob(os.path.join(d, f"nll_tier_row_fisher_234_at_w{b0}g{g0}{sfx}.pt"))
        fg = os.path.join(d, f"nll_gptq_w{b0}g{g0}{sfx}.pt")
        if ft and os.path.exists(fg):
            a, b = (torch.as_tensor(np.asarray(torch.load(f)["wikitext2"], dtype=np.float64)) for f in (ft[0], fg))
            rec["dNLL_vs_gptq"] = float((a - b).mean())
        rows.append(rec)
        print(f"{rec['job']:40s} gap={rec['rel_gap']:.2e} feas={rec['feasible']} logAMGM={rec['T3_log_gain_cont']:.3f} "
              f"lpr={rec.get('log_proxy_ratio', float('nan')):+.3f} dNLL={rec.get('dNLL_vs_gptq', float('nan')):+.4f}", flush=True)
    json.dump(rows, open(OUTF, "w"), indent=1)


if __name__ == "__main__":
    main()
