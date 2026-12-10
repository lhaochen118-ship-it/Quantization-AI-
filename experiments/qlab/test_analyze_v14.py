# Synthetic end-to-end test of analyze_v14.py: fake V13/V14 result dirs with known effects. Run: python3 test_analyze_v14.py
import json, os, sys, tempfile, importlib
import numpy as np, torch
R = tempfile.mkdtemp(); os.environ["QLAB_RESULTS"] = R
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
rng = np.random.default_rng(0)
BASE = {c: rng.normal(2.0, 0.3, 40) for c in ("w2g64", "w3g128")}
EFF = {"slim": 0.0, "gptq": 0.05, "tier_row_fisher_234": 0.02, "tier_slim_tg64": -0.03, "tier_slim_tg128": -0.02}


def write(jid, rows, sub=None, prov=None):
    d = os.path.join(R, jid, sub) if sub else os.path.join(R, jid); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "results.jsonl"), "a") as fh:
        for tag, n, extra in rows:
            fh.write(json.dumps({"tag": tag, "ppl_wikitext2": float(np.exp(n.mean())), "ppl_c4": float(np.exp(n.mean() + .1)),
                                 "bpw": 3.25, **extra}) + "\n")
            torch.save({"wikitext2": n.tolist(), "c4": (n + .1).tolist()}, os.path.join(d, f"nll_{tag}.pt"))
    json.dump(prov or {"calib_sha256": "x", "eval_sha256": {"a": 1}}, open(os.path.join(d, "provenance.json"), "w"))


def n(cell, meth, seed):
    return BASE[cell] + EFF[meth] + np.random.default_rng(hash((cell, meth, seed)) % 2**32).normal(0, 0.002, 40)


for short in ("q25", "l3b8"):
    for cell in BASE:
        for s in (0, 1, 2):
            if short == "q25" or s == 0:
                write(f"v13-{short}-{cell}-slim-s{s}", [(f"{m}_{cell}" if m in ("slim", "gptq") else f"{m}_at_{cell}", n(cell, m, s), {})
                                                        for m in ("slim", "gptq", "tier_row_fisher_234")])
                j = f"v14-q25-2d-s{s}" if short == "q25" else f"v14-l3b8-2d-{cell}-s{s}"
                write(j, [(f"gptq_{cell}", n(cell, "gptq", s), {})] + [(f"{m}_at_{cell}", n(cell, m, s), {}) for m in ("tier_slim_tg64", "tier_slim_tg128")],
                      sub=cell if short == "q25" else None)
            else:
                write(f"v14-l3b8-2d-{cell}-s{s}", [(f"{m}_{cell}" if m in ("slim", "gptq") else f"{m}_at_{cell}", n(cell, m, s), {})
                                                   for m in EFF])
c = "w3g128"; b = BASE[c] + 0.7
_r = np.random.default_rng(7)
_b = b
b = type("B", (), {"__add__": lambda self, x: _b + x + _r.normal(0, 0.002, 40), "__sub__": lambda self, x: _b - x + _r.normal(0, 0.002, 40)})()
zs = lambda p: {t: {"correct": (rng.random(200) < p).astype(int).tolist(), "correct_norm": (rng.random(200) < p).astype(int).tolist()}
                for t in ("arc_easy", "piqa", "winogrande")}
write("v14-l70-b", [("bf16", b - 0.6, {})])
write("v14-l70-g", [(f"gptq_{c}", b + .05, {}), (f"tier_row_fisher_234_at_{c}", b + 0, {})])
for tag in (f"gptq_{c}", f"tier_row_fisher_234_at_{c}"):
    torch.save(zs(0.7), os.path.join(R, "v14-l70-g", f"zs_{tag}.pt"))
write("v14-l70-a", [(f"awq_rtn_{c}_awq", b + .04, {}), (f"tier_row_fisher_234_rtnq_at_{c}_awq", b + .01, {}),
                    (f"gptq_{c}_awq", b + .03, {}), (f"tier_row_fisher_234_at_{c}_awq", b + .06, {})])
write("v14-l70-r", [(f"gptq_{c}_rot", b + .02, {}), (f"tier_row_fisher_234_at_{c}_rot", b + 0, {})])
import analyze, analyze_v11
importlib.reload(analyze); importlib.reload(analyze_v11)
import analyze_v14 as A
A.OUTMD = os.path.join(R, "R.md"); A.OUTJS = os.path.join(R, "r.json")
A.main()
res = json.load(open(A.OUTJS))
assert all(a["identical"] for a in res["S3-anchors"]) and len(res["S3-anchors"]) == 8, res["S3-anchors"]
assert res["H-2D"]["wins"] == 4 and res["H-2D"]["holds"] and res["H-2D"]["complete"], res["H-2D"]
assert res["H-SEED8B"]["holds"] is True                        # tier (+0.02) beats gptq (+0.05) in both 8B cells
h = res["H-70B"]
assert (h["wins"], h["losses"], h["holds"], h["missing"]) == (3, 1, False, []), h      # tier(awq) loses by construction
assert res["H-70B-ZS"]["cmp"]["n_tasks"] == 3 and len(res["VAL-70B"]) == 3, res["H-70B-ZS"]
print("ANALYZE V14 TEST OK")
