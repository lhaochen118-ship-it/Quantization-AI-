"""E11 (D-176-29): deployment cost of the online input transforms, reference kernels on the job GPU.
For each model's linear shapes (attn_in, o, mlp_in, down) and token counts (decode 1/8/32, prefill 2048) time:
  base_fp16      x W^T                      (fp16 GEMM)
  int8_gemm      torch._int_mm(x8, W8^T)    (W8A8 packed reference; per-tensor/row dequant not included)
  gauge          (x * d) W^T                (d folded into RMSNorm for attn_in / mlp_in -> 0 cost there)
  rot_dense      (x R) W^T                  (random / learned dense rotation: rot, rot_cg, lrot, lrot_cg)
  had_block      (x H_b) W^T                (block-Hadamard 128, QuaRot-style fast online transform proxy)
  kron           (P1^T X P2) W^T            (FlatQuant Kronecker 64 x m: flat, flat_cg)
Median of CUDA-event timings; overhead reported relative to base_fp16. INT4 / NVFP4 native GEMM is not available in
this torch build -> reported as unsupported (plan: report unsupported)."""
import json
import os
import sys
import time

import torch

SHAPES = {   # hidden, intermediate, q heads x head_dim, kv heads x head_dim
    "Qwen3-1.7B": (2048, 6144, 16 * 128, 8 * 128), "Qwen3-4B": (2560, 9728, 32 * 128, 8 * 128),
    "Qwen2.5-3B": (2048, 11008, 16 * 128, 2 * 128), "Llama-3.2-3B": (3072, 8192, 24 * 128, 8 * 128)}


def timeit(f, reps=50, warm=10):
    for _ in range(warm):
        f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def bench(n_in, n_out, T, dev):
    h = torch.float16
    x = torch.randn(T, n_in, device=dev, dtype=h)
    W = torch.randn(n_out, n_in, device=dev, dtype=h) / n_in ** 0.5
    d = torch.rand(n_in, device=dev, dtype=h) + 0.5
    R = torch.linalg.qr(torch.randn(n_in, n_in, device=dev))[0].to(h)
    b = 128 if n_in % 128 == 0 else 64
    Hb = torch.ones(1, 1, device=dev)
    while Hb.shape[0] < b:
        Hb = torch.cat([torch.cat([Hb, Hb], 1), torch.cat([Hb, -Hb], 1)], 0)
    Hb = (Hb / b ** 0.5).to(h)
    n1 = 64
    n2 = n_in // n1
    P1, P2 = torch.randn(n1, n1, device=dev, dtype=h) / 8, torch.randn(n2, n2, device=dev, dtype=h) / n2 ** 0.5
    r = {"base_fp16": timeit(lambda: x @ W.T),
         "gauge": timeit(lambda: (x * d) @ W.T),
         "rot_dense": timeit(lambda: (x @ R) @ W.T),
         "had_block": timeit(lambda: (x.view(T, -1, b) @ Hb).view(T, n_in) @ W.T),
         "kron": timeit(lambda: (P1.T @ x.view(T, n1, n2) @ P2).reshape(T, n_in) @ W.T)}
    try:
        Tp = max(T, 32)          # _int_mm needs M > 16
        x8 = torch.randint(-127, 127, (Tp, n_in), device=dev, dtype=torch.int8)
        W8t = torch.randint(-127, 127, (n_in, n_out), device=dev, dtype=torch.int8)
        r["int8_gemm"] = timeit(lambda: torch._int_mm(x8, W8t)) * (1.0 if Tp == T else float("nan"))
    except Exception as e:  # noqa: BLE001
        r["int8_gemm"] = f"unsupported: {type(e).__name__}"
    r["int4_native"] = "unsupported (no INT4/NVFP4 GEMM in this torch build)"
    return r


def main(cfg):
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    meta = {"cfg": cfg, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    recs = []
    for mname, (hd, inter, qd, kvd) in SHAPES.items():
        groups = {"attn_in": (hd, qd + 2 * kvd), "o": (qd, hd), "mlp_in": (hd, 2 * inter), "down": (inter, hd)}
        for g, (n_in, n_out) in groups.items():
            for T in cfg["tokens"]:
                r = bench(n_in, n_out, T, dev)
                recs.append({"model": mname, "group": g, "n_in": n_in, "n_out": n_out, "tokens": T, **r})
                print(mname, g, T, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(recs, open(os.path.join(out, "e11_records.json"), "w"), indent=1)
    meta["elapsed_s"] = round(time.time() - time.mktime(time.strptime(meta["started"], "%Y-%m-%dT%H:%M:%SZ")), 1)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    c = {"tokens": [1, 8, 32, 2048]}
    c.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    main(c)
