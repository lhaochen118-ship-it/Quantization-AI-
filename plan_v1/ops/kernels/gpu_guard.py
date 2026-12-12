# GPU guard: first step of every GPU kernel (HMM-OPS-06). Prints GPU_OK/NO_GPU, writes gpu_guard.json.
import json, subprocess, sys, time
def guard(expect=1):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        rows = [x.strip() for x in r.stdout.strip().splitlines() if x.strip()]
    except Exception:
        rows = []
    json.dump({"gpus": rows, "count": len(rows), "t": time.time()}, open("/kaggle/working/gpu_guard.json", "w"))
    if len(rows) < expect:
        print("NO_GPU", rows, flush=True); sys.exit(97)
    print("GPU_OK", rows, len(rows), flush=True)
    return rows
