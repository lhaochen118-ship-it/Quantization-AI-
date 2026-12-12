"""Phân tích E01 V17.6: tỉ lệ loss so với identity trên fit/holdout, độ lạc quan calibration
(holdout ratio - fit ratio) theo fit_size và grid, bootstrap theo (run, layer).
Dùng: python analyze_v176.py <results_dir>... -> in bảng + ghi analysis_v176.json"""
import sys, json, glob, os
import numpy as np, pandas as pd

def load(dirs):
    rows = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "e01_records.json"), recursive=True):
            run = os.path.relpath(os.path.dirname(f))
            for r in json.load(open(f)):
                r = dict(r); r["run"] = run; rows.append(r)
    return pd.DataFrame(rows)

def boot_mean(x, units, B=2000, seed=0):
    df = pd.DataFrame({"x": x, "u": units}).groupby("u")["x"].mean().values
    rng = np.random.default_rng(seed); n = len(df)
    bs = [df[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(df.mean()), *map(float, np.percentile(bs, [2.5, 97.5])), n

def main(dirs):
    df = load(dirs)
    if df.empty: print("no e01_records"); return
    df["_u"] = df["run"] + "/" + df["layer"].astype(str)
    key = ["run", "layer", "bits", "n_fit", "method", "mode"]
    fit = df[df.set == "fit"][key + ["ratio"]].rename(columns={"ratio": "ratio_fit"})
    m = df.merge(fit, on=key); m["optimism"] = m["ratio"] - m["ratio_fit"]
    rows = []
    for (bits, n, meth, setn, mode), g in m.groupby(["bits", "n_fit", "method", "set", "mode"]):
        if meth == "identity": continue
        r = boot_mean(g["ratio"].values, g["_u"].values)
        o = boot_mean(g["optimism"].values, g["_u"].values)
        rows.append(dict(bits=bits, n_fit=n, method=meth, set=setn, mode=mode, ratio=r[0], r_lo=r[1], r_hi=r[2],
                         optimism=o[0], o_lo=o[1], o_hi=o[2], units=r[3],
                         frac_box=g.frac_box.mean(), near_bd=g.near_bd.mean(), logd_sd=g.logd_sd.mean()))
    tab = pd.DataFrame(rows)
    with pd.option_context("display.max_rows", 1000, "display.width", 250):
        print(tab.to_string(index=False, float_format="%.4f"))
    json.dump({"rows": rows}, open("analysis_v176.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main(sys.argv[1:] or ["../results"])
