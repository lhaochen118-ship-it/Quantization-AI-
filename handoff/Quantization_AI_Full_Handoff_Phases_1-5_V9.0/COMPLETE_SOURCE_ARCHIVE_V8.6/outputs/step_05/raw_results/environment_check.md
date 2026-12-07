# Admission check (2026-12-05)
- `nvidia-smi`: command not found. `torch 2.10.0+cpu`, `torch.cuda.is_available() = False`, `device_count = 0`. CPU count reported 5.
- `transformers` and `kaggle` packages absent. No matching KAGGLE/CUDA/HF_TOKEN/HUGGINGFACE/RUNPOD environment variable names; no Hugging Face or Kaggle cache/config directory observed. No credentials requested or printed. This does not prove the user's accounts do not exist.
- `curl -IL --max-time 8 https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json`: exit 6, could not resolve host. `curl -IL --max-time 8 https://github.com`: exit 6, could not resolve host.
- Provider/SKU/quota/concurrency/reset, remote access and licenses: not verified. No remote GPU action. Public paper pages accessible via browsing, not via runtime cloning. No LLM checkpoint or dataset download. No final test touched.
- First attempt to start the CPU script with streaming session failed (runtime StreamingExecNotEnabledContainerError); reran via synchronous execution. No GPU job created. This is an infrastructure issue, not a scientific failure.
- Actual CPU runs: `src/cpu_diagnostics.py`, stdout.log and rerun_stdout.log. `first_run_summary.json` and `run_summary.json` contain environment and times. CSV rerun comparison empty = identical byte content (same environment, not independent cross-machine reproduction).
