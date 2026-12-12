# Plan V2 — decision log (append-only)

| ID | Date (UTC) | Decision | Evidence |
|---|---|---|---|
| D-V2-01 | 2026-12-12 15:55 | Plan V2 = A (byte-exact Pareto, F2) ‖ B (KV token-correlation law: C1+C4+C5a). C2, C3 killed by the novelty screen. Total GPU cap 36 GPU-h (V1: 120). | `PLAN_V2.md`, `novelty_screen_v2.md`, `f1/F1_REPORT.md` |
| D-V2-02 | 2026-12-12 15:55 | A0 PASS: format-agnostic dequantizers verified on real layer-0 tensors for 13 formats; AQLM accepted on code equivalence with `aqlm.utils._dequantize_weight`/`unpack_int_data` (high rel error is a property of the PV-tuned checkpoints, to be judged by PPL); MXFP4 (FP-Quant) divides by 3 (fp_quant 0.3.2 linear.py: "abs_max quantization implicitly multiplies by 3.0"). EXL2/QTIP not admitted (no verified dequantizer). | `f2/dequant_check_o_proj.json`, `tests/smoke_f2_eval.py` |
| D-V2-03 | 2026-12-12 15:55 | B0 pushed as self-contained CPU kernels (HF download in-kernel, LongBench-dev docs embedded) on v1acc2/3/4, one model each, so the shared CPU slots of v1acc1 stay free for F2 staging. B0 self-checks on a tiny model: dither ρ_eff = 1.004 (theory 1), K linearisation/exact = 0.998 at 4 bits. | `kernels/b0_rho_eff.py` |
| D-V2-04 | 2026-12-12 15:55 | Owner (~15:50): run 8 h autonomously, minimise tokens without hurting quality. Ops: wake-ups every ~45–60 min via send_later, no polling; idempotent driver `ops/f2_push.py`. | owner message |
| D-V2-05 | 2026-12-12 15:59 | Fault (fixed): B0 v1 failed with E2BIG: the 150 KB docs env var was inherited by the `pip` child process. Fix: pop it from os.environ before any subprocess; re-pushed all 3. Rule for later kernels: never keep payloads > 100 KB in os.environ. | `kernels/b0_rho_eff.py` |
