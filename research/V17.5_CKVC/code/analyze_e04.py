"""E04 paired end-to-end dNLL (closed positions) per method vs RTN, doc bootstrap. Usage: python analyze_e04.py <dirs>"""
import sys, glob, os
import numpy as np, pandas as pd
r = pd.concat([pd.read_parquet(f).assign(run=os.path.basename(os.path.dirname(os.path.dirname(f))))
               for d in sys.argv[1:] for f in glob.glob(os.path.join(d, "**", "e04_records.parquet"), recursive=True)])
rng = np.random.default_rng(0)
p = r[r.method != "bf16"].pivot_table(index=["run", "doc", "bp"], columns="method", values="dnll_closed").reset_index()
print("docs", r.groupby("run").doc.nunique().to_dict())
for bp, g in p.groupby("bp"):
    for m in [c for c in ["ckvc_prefix", "vonly_prefix", "ckvc_mix"] if c in g]:
        dd = (g[m] - g["rtn"]).values
        bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
        print(f"{bp} {m:12} rtn={g['rtn'].mean():+.4f} m={g[m].mean():+.4f} diff={dd.mean():+.4f} "
              f"[{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}] gap_ratio={g[m].sum() / g['rtn'].sum():.3f}")
