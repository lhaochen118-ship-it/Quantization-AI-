import json, os, platform, shutil, subprocess, sys, time
t0 = time.time()
rows = guard(1)
info = {"python": sys.version, "platform": platform.platform(), "gpu": rows}
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e: return f"ERR {e}"
info["nvcc"] = sh("nvcc --version | tail -2")
info["nvidia_smi"] = sh("nvidia-smi | head -4")
info["cpu_count"] = os.cpu_count()
info["mem_total_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
for p in ["/kaggle/working", "/kaggle/tmp", "/tmp"]:
    try: info[f"disk_free_gb:{p}"] = round(shutil.disk_usage(p).free / 2**30, 1)
    except Exception: pass
import importlib
for m in ["torch", "transformers", "accelerate", "datasets", "safetensors", "numpy", "scipy", "pandas", "pyarrow",
          "triton", "flash_attn", "bitsandbytes", "auto_gptq", "gptqmodel", "awq", "optimum", "vllm", "fla", "causal_conv1d"]:
    try: info[f"v:{m}"] = getattr(importlib.import_module(m), "__version__", "present")
    except Exception as e: info[f"v:{m}"] = f"absent ({type(e).__name__})"
import torch
info["cuda_runtime"] = torch.version.cuda
info["cudnn"] = torch.backends.cudnn.version()
info["bf16"] = torch.cuda.is_bf16_supported()
info["capability"] = torch.cuda.get_device_capability(0)
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize()
s = time.time(); [a @ a for _ in range(20)]; torch.cuda.synchronize()
info["bf16_tflops"] = round(20 * 2 * 8192**3 / (time.time() - s) / 1e12, 1)
try:
    import transformers
    info["has_qwen3_5"] = importlib.util.find_spec("transformers.models.qwen3_5") is not None
except Exception: info["has_qwen3_5"] = False
info["inputs"] = sh("ls /kaggle/input 2>&1 | head")
info["write_test"] = open("/kaggle/working/w.txt", "w").write("x") == 1
info["elapsed_s"] = round(time.time() - t0, 1)
json.dump(info, open("/kaggle/working/runtime_probe.json", "w"), indent=1)
open("/kaggle/working/pip_freeze.txt", "w").write(sh("pip freeze"))
print(json.dumps(info, indent=1)); print("] DONE", flush=True)
