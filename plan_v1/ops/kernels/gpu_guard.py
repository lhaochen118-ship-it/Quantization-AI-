# GPU guard: first step of every GPU kernel (HMM-OPS-06). Prints GPU_OK/NO_GPU, writes gpu_guard.json.
# Owner rule 2026-12-13: L4 x4 kernels call guard(expect=4, name="L4"); RTX kernels guard(expect=1, name="RTX PRO 6000").
# Kernels must read the GPU count at run time (multi_gpu.py) so one script runs on either tier.
import json, subprocess, sys, time


def guard(expect=1, name=None):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        rows = [x.strip() for x in r.stdout.strip().splitlines() if x.strip()]
    except Exception:
        rows = []
    ok = len(rows) >= expect and (name is None or all(name.lower() in x.lower() for x in rows))
    try:
        mib = sum(int(x.split(",")[1].strip().split()[0]) for x in rows)
    except Exception:
        mib = -1
    json.dump({"gpus": rows, "count": len(rows), "total_mib": mib, "expect": expect, "name": name, "ok": ok,
               "t": time.time()}, open("/kaggle/working/gpu_guard.json", "w"))
    if not ok:
        print("NO_GPU", rows, flush=True); sys.exit(97)
    print("GPU_OK", rows, len(rows), f"total_mib={mib}", flush=True)
    return rows
