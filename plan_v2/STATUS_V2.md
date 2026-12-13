# Plan V2 — status at end of the 8-h autonomous run (2026-12-13 01:20 UTC)

GPU used: ≈ 6.3 GPU-h of the 36 GPU-h cap (F2 5.1 h, B1 0.6 h, R1 0.5 h, probe/failed starts minutes). CPU-only jobs: F1, B0 ×5, falsifiers ×3, staging.

| Item | Result | Where |
|---|---|---|
| SDV-KV falsifier (V1) | revival rule fails on all 3 models → killed | `plan_v1/w2/W2-SDVF/` |
| F1 bytes audit | "4-bit" labels span 3.999–4.798 linear bpw, 4.42–6.00 whole bpw | `f1/F1_REPORT.md` |
| A: F2 byte-exact Pareto | GGUF k/i-quants dominate; algorithm flips small (1–2%) → protocol section + tool | `f2/F2_REPORT.md` |
| B0 ρ_eff (5 models) | V-error token correlation only in Qwen3.5 hybrids (ρ 1.74–2.01); K never | `b0/B0_REPORT.md` |
| B1 (general law) | G-B1 FAILS (1/3 models; Spearman 0.17) → B2, B3 not run | `b1/B1_REPORT.md` |
| R1 replication (prereg.) | **PASS**: zero-storage dither closes 20–46% of the 2-bit-V PPL gap on Qwen3.5-2B/4B/9B; none on dense | `b1/r1/R1_REPORT.md` |
| Prior art for R1 lead | ~15% overlap (closest 2609.39185, recurrent state only) | `b1/r1/prior_art_check.md` |

## Recommended next (plan V3 candidates)
1. Hybrid-KV dither lead:
   - verify on a real KV cache (full-precision residual window, counter RNG on read, latency);
   - test other hybrids (Qwen3-Next, Kimi-Linear, Nemotron-H, Jamba);
   - explain why the hybrid's attention V errors are token-correlated;
   - read the closest works in full.
2. Direction A: fix the AutoRound-2bit dequantizer, add EXL2/QTIP, release the byte-accounting tool and table.

## Follow-up
Plan V3 (hybrid-KV dither) and the full session knowledge base: [`../plan_v3/`](../plan_v3/README.md).
