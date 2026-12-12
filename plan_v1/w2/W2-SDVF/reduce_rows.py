"""Reduce sdv_falsifier_rows.jsonl (per-query arrays, ~125 MB) to a per-(model,task,layer,bits) CSV.
Usage: python3 reduce_rows.py <rows.jsonl> <out.csv>"""
import csv, json, sys
import numpy as np

def main(src, dst):
    out = []
    for line in open(src):
        r = json.loads(line)
        e_rtn, e_sd, e_sdb = (np.asarray(r[k], dtype=np.float64).ravel() for k in ("err_rtn", "err_sd", "err_sdb"))
        rho = np.asarray(r["rho1"], dtype=np.float64).ravel()
        m2 = e_rtn ** 2
        win = e_sd <= 0.8 * e_rtn
        out.append(dict(model=r["model"], task=r["task"], doc=r["doc"], layer=r["layer"], bits=r["bits"],
                        n=e_rtn.size, rho1_mean=round(float(rho.mean()), 4),
                        ratio_sd=round(float(np.sqrt((e_sd ** 2).sum() / m2.sum())), 4),
                        ratio_sdb=round(float(np.sqrt((e_sdb ** 2).sum() / m2.sum())), 4),
                        mass_share_sd_le_0p8=round(float(m2[win].sum() / m2.sum()), 4),
                        beta_mean=round(float(np.mean(r["betas"])), 4), nsat=r["nsat"]))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(len(out), "rows ->", dst)

if __name__ == "__main__":
    main(*sys.argv[1:3])
