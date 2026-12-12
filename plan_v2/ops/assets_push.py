"""Clone V1 asset kernels (prebuilt scripts in $QV1_WORK/k/<slug>/) onto other accounts, respecting dependencies.
Idempotent; one line per step. python3 assets_push.py"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plan_v1" / "ops"))
import kag
PLAN = {"v1acc6": [("qv1-asset-data", []), ("qv1-w101-splits", ["qv1-asset-data"])],
        "v1acc5": [("qv1-asset-data", []), ("qv1-w101-splits", ["qv1-asset-data"]), ("qv1-asset-qwen3-17b", []),
                   ("qv1-asset-llama32-3b", []), ("qv1-asset-qwen35-4b", [])]}
SP = Path(os.environ["QV1_WORK"]) / "assets_state.json"
st = json.load(open(SP)) if SP.exists() else {}
for acc, steps in PLAN.items():
    for slug, deps in steps:
        k = f"{acc}/{slug}"
        if st.get(k) == "pushed": continue
        if any(kag.status(f"{acc}/{d}") != "COMPLETE" for d in deps):
            print(k, "waiting deps"); continue
        src = (kag.WORK / "k" / slug / f"{slug}.py").read_text()
        c, out = kag.push(acc, kag.build(acc, slug, src, "cpu", kernel_sources=[f"{acc}/{d}" for d in deps]))
        print(k, c, out[-100:] if c != "ok" else "")
        if c == "ok": st[k] = "pushed"; json.dump(st, open(SP, "w"), indent=1)
        elif c in ("cpu_limit", "rate"): break
