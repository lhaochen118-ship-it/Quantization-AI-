# e02b_cpu.py — H-E02b (Prop. 1, registered in PROTOCOL_V17_W1 §4) on CPU, W3 cells that carry u_s dumps
# (v17-t-* = L8/L32/Q17B/Q25/Q4B, v17-h-* = E18 M7/Q7/L31). Read-only on results.
#
# a0 = tier (beta = 0, pooled Fisher), a1 = seqnorm (beta = 1). D_r(a) = E_r(b_r(a)) from dr_curves.pt.
# c_r = Cov_s(T_s, u_{s,r}) / E[T]  on the FIT dump (fisher_seqZ__c4_multi.pt; held-out draw _s{1000+seed} as check).
# proj = sum_r c_r (D_r(a1) - D_r(a0)), reported relative to J(tier) = sum_r E[u]_r D_r(a0).
# Registered test: sign(proj) predicts sign(NLL_A(a0) - NLL_A(a1)) in >= 80% of cells with |gap| > 0.005 nats.
# Caveat computed here as well: if both plans were exact optima of their own objective at equal bytes, then
# proj >= 0 always (pooled objective = E[T](E[u] + c).D), so the sign test degenerates to "tier loses on A".
# We therefore also report the share of proj > 0 and the Spearman of proj_rel vs the gap (magnitude test).
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
sys.path.insert(0, HERE)
from ptload import load  # noqa: E402  (numpy reader of torch.save files; works without torch)

TIER, SEQ = "tier_row_fisher_234", "tierF__c4_multi__b100"


def _find(d, name):                      # same as analyze_v17._find (T4 x2 jobs split files over w0/w1)
    for sub in ("", "w0", "w1"):
        p = os.path.join(d, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(d, name)


def _nll(d, tag):                        # per-window C4 NLL, same file rule as analyze_v17.nll
    f = glob.glob(os.path.join(d, f"nll_{tag}_at_*.pt")) + glob.glob(os.path.join(d, "w[01]", f"nll_{tag}_at_*.pt"))
    return np.asarray(load(f[0])["c4"], dtype=np.float64) if f else None


def load_vec(jd, keys, rows, name, E, tiers):   # same as darq_cpu.load_vec: E_r at the plan's bit, rows concatenated
    al = load(_find(jd, f"alloc_{name}.pt"))
    return np.concatenate([np.asarray(E[k], np.float64)[np.arange(r), [tiers.index(int(x)) for x in al[k]]]
                           for k, r in zip(keys, rows)])


def stats(zf, keys_ref, e0, e1):
    z = load(zf)
    assert list(z["keys"]) == list(keys_ref)
    U = np.asarray(z["U"], np.float64)                         # [S, N]
    T = np.asarray(z["T"], np.float64)
    Eu = U.mean(0)
    c = ((T - T.mean())[:, None] * (U - Eu)).mean(0) / T.mean()
    dD = e1 - e0
    return float(c @ dD), float(Eu @ e0), float(Eu @ dD)


def cell(jd):
    sd = int(os.path.basename(jd).rsplit("-s", 1)[1])
    zf, zh, dr = (_find(jd, f) for f in ("fisher_seqZ__c4_multi.pt", f"fisher_seqZ__c4_multi_s{1000 + sd}.pt",
                                             "dr_curves.pt"))
    if not (os.path.exists(zf) and os.path.exists(dr) and os.path.exists(_find(jd, f"alloc_{SEQ}.pt"))):
        return None
    d = load(dr)
    z = load(zf)
    keys, rows, tiers = z["keys"], z["rows"], [int(t) for t in d["tiers"]]
    del z
    e0 = load_vec(jd, keys, rows, TIER, d["E"], tiers)
    e1 = load_vec(jd, keys, rows, SEQ, d["E"], tiers)
    L0, L1 = _nll(jd, TIER), _nll(jd, SEQ)
    if L0 is None or L1 is None:
        return None
    nw = min(len(L0), len(L1))
    gapA = float((np.asarray(L0[:nw])[:128] - np.asarray(L1[:nw])[:128]).mean())
    out = {"gap_A_tier_minus_seqnorm": gapA, "rows_changed": int((e0 != e1).sum())}
    for tag, f in (("fit", zf), ("heldout", zh)):
        if os.path.exists(f):
            p, j0, lin = stats(f, keys, e0, e1)
            out[tag] = {"proj": p, "proj_rel": p / j0, "Eu_dD_rel": lin / j0}
    return out


def main():
    cells = {}
    for jd in sorted(glob.glob(os.path.join(RES, "v17-t-*")) + glob.glob(os.path.join(RES, "v17-h-*-w3g128-*"))):
        r = cell(jd)
        if r is not None:
            cells[os.path.basename(jd)] = r
            print(os.path.basename(jd), round(r["gap_A_tier_minus_seqnorm"], 4), round(r["fit"]["proj_rel"], 5),
                  flush=True)
    summ = {}
    for tag in ("fit", "heldout"):
        ks = [k for k in cells if tag in cells[k]]
        g = np.array([cells[k]["gap_A_tier_minus_seqnorm"] for k in ks])
        p = np.array([cells[k][tag]["proj_rel"] for k in ks])
        big = np.abs(g) > 0.005
        summ[tag] = {
            "n_cells": len(ks), "n_big": int(big.sum()),
            "sign_acc_big": float((np.sign(p[big]) == np.sign(g[big])).mean()) if big.any() else None,
            "share_proj_pos": float((p > 0).mean()),
            "share_tier_loses_big": float((g[big] > 0).mean()) if big.any() else None,
            "spearman_projrel_vs_gap": float(spearmanr(p, g).correlation),
            "gate_80pct": bool(big.any() and (np.sign(p[big]) == np.sign(g[big])).mean() >= 0.8),
        }
    out = {"cells": cells, "summary": summ}
    json.dump(out, open(os.path.join(HERE, "e02b_cpu.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
