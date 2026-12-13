# L4 x4 admission probe (owner rule 2026-12-13). Body only: kag_l4.wrap() prepends gpu_guard + multi_gpu sources.
# Measures per-GPU bf16 TFLOPS with all 4 GPUs busy at once (proves the pool really runs in parallel), P2P access,
# total VRAM, and package versions. Output: /kaggle/working/probe_l4x4.json
import json, os, sys, time


def bench(t):
    import torch
    N = int(os.environ.get("PROBE_N", 8192))
    a = torch.randn(N, N, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize()
    s0 = time.time(); [a @ a for _ in range(20)]; torch.cuda.synchronize(); dt = time.time() - s0
    return {"name": torch.cuda.get_device_name(0), "vram_gib": round(torch.cuda.get_device_properties(0).total_memory
            / 2**30, 1), "bf16_tflops": round(20 * 2 * N**3 / dt / 1e12, 1), "t_start": s0, "t_end": s0 + dt}


if __name__ == "__main__":
    rows = guard(expect=4, name="L4")
    import torch, importlib
    n = torch.cuda.device_count()
    info = {"gpus": rows, "n": n, "p2p": {f"{i}{j}": torch.cuda.can_device_access_peer(i, j)
                                          for i in range(n) for j in range(n) if i != j}}
    for m in ["torch", "transformers", "accelerate", "fla", "causal_conv1d", "flash_attn"]:
        try: info[f"v:{m}"] = getattr(importlib.import_module(m), "__version__", "present")
        except Exception as e: info[f"v:{m}"] = f"absent ({type(e).__name__})"
    r = run_pool([{"id": f"g{i}", "cost": 1} for i in range(n)], bench)
    res = [json.load(open(f"{OUT}/g{i}.json")) for i in range(n)]
    info["bench"] = res
    info["overlap"] = min(x["t_end"] for x in res) > max(x["t_start"] for x in res)
    info["cpu_count"], info["ok"] = os.cpu_count(), all(r.values()) and len(r) == n
    json.dump(info, open("/kaggle/working/probe_l4x4.json", "w"), indent=1)
    print("PROBE_L4X4", json.dumps(info), flush=True)
