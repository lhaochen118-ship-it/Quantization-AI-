"""Idempotent collector: for each tracked kernel print ONE line (status / collected). Downloads COMPLETE outputs once,
copies small result files into the repo. Usage: python3 collect.py"""
import json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "plan_v1" / "ops"))
import kag
W = Path(os.environ["QV1_WORK"]) / "out"
JOBS = [  # (ref, repo_dest, files_to_copy)
    ("v1acc2/qv1-b0-qwen317b", "plan_v2/b0/qwen3-17b", ["b0_summary.json", "b0_acc.json", "run.log"]),
    ("v1acc3/qv1-b0-llama323b", "plan_v2/b0/llama32-3b", ["b0_summary.json", "b0_acc.json", "run.log"]),
    ("v1acc5/qv1-b0-qwen317b-r", "plan_v2/b0/qwen3-17b", ["b0_summary.json", "b0_acc.json", "run.log"]),
    ("v1acc5/qv1-b0-llama323b-r", "plan_v2/b0/llama32-3b", ["b0_summary.json", "b0_acc.json", "run.log"]),
    ("v1acc5/qv1-b0-qwen352b", "plan_v2/b0/qwen35-2b", ["b0_summary.json", "b0_acc.json", "run.log"]),
    ("v1acc4/qv1-b0-qwen354b", "plan_v2/b0/qwen35-4b", ["b0_summary.json", "b0_acc.json", "run.log"]),
    ("v1acc1/qv1-sdvf-qwen35-4b", "plan_v1/w2/W2-SDVF/qwen35-4b", ["summary.json", "run.log"]),
    ("v1acc1/qv1-sdvf-llama32-3b", "plan_v1/w2/W2-SDVF/llama32-3b", ["summary.json", "run.log"]),
    ("v1acc1/qv1-w004-probe-rtx", "plan_v1/w0/W0-04", ["runtime_probe.json", "pip_freeze.txt"]),
    ("v1acc6/qv1-f2-eval", "plan_v2/f2/results", ["f2_results.jsonl", "run.log"]),
    ("v1acc5/qv1-b1r-qwen35", "plan_v2/b1/r1", ["b1_Qwen3.5-2B.json", "b1_Qwen3.5-9B.json", "run.log"]),
    ("v1acc5/qv1-b1-kvppl", "plan_v2/b1", ["b1_Qwen3-1.7B.json", "b1_Llama-3.2-3B.json", "b1_Qwen3.5-4B.json", "run.log"]),
]
only = set(sys.argv[1:])
for ref, dest, files in JOBS:
    if only and not any(o in ref for o in only): continue
    d = ROOT / dest
    if all((d / f).exists() for f in files[:1]):
        print(ref, "collected"); continue
    s = kag.status(ref)
    if s != "COMPLETE":
        print(ref, s); continue
    o = W / ref.split("/")[1]
    kag.output(ref, o)
    d.mkdir(parents=True, exist_ok=True)
    got = []
    for f in files:
        m = list(o.rglob(f))
        if m: shutil.copy(m[0], d / f); got.append(f)
    if "W2-SDVF" in dest and list(o.rglob("sdv_falsifier_rows.jsonl")):
        subprocess.run([sys.executable, str(ROOT / "plan_v1/w2/W2-SDVF/reduce_rows.py"), str(next(o.rglob("sdv_falsifier_rows.jsonl"))), str(d / "per_layer.csv")], check=False)
    print(ref, "COLLECTED", got)
