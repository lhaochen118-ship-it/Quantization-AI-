# PROTOCOL V11: calibration seeds and confirmation on unseen models (pre-registered)

This file is committed **before** any V11 job runs. The commit that adds it is the lock. Any later change is a
deviation and must be listed under "Deviations" at the end, with the reason and the date.

## Question

V10 (see `RESULTS_V10_INTERPRETATION.md`) showed that tiered row-wise water-filling with a Fisher proxy beats the
stronger of two GPTQ baselines at an equal byte budget:

- Qwen3-1.7B: 7/7 cells.
- Qwen3-4B: 5/7 cells, 2 ties.
- SmolLM2-1.7B: 3/7 cells, with 2 losses.

V10 had **one calibration seed**, and **the method was developed on the same 3 models**. V11 tests two things:

1. Whether the effect survives calibration resampling.
2. Whether it transfers to 3 models that played no part in developing the method.

## Fixed method (no tuning allowed in V11)

- **Primary variant:** `tier_row_fisher_234`, with tiers {2, 3, 4} bits at group 128 (PGRE) and output-Fisher row
  importance. Byte budget = the uniform W*b*g*g budget of the cell.
- **Fallback:** `tier_row_fisher` (tiers incl. 1/5/8 bits). It is used only for a cell where `_234` is infeasible,
  that is, where the budget lies outside the range of {2,3,4} tiers. The choice depends only on the budget and is
  fixed before any result is seen.
- **Hyperparameters:**
  - The V10 defaults in `qlab.py` and `jobs.py` at the commit of this file.
  - Calibration: 128 × 2048 C4 train samples (`nsamples=128`, `seqlen=2048`).
  - Fisher samples: the default.
  - `tier_group` = 128 (primary).
- **Baseline: best-GPTQ.**
  - The candidates are GPTQ at the target W*b*g*g, with act_order on and with act_order off (`gptq`,
    `gptq_noact`).
  - Both use the same calibration and seed, in the same job.
  - **The better of the two is chosen on the wt2 test set.** This is deliberately conservative: it favours the
    baseline.
- RTN is reported but is not a comparison target.

## Models, cells and seeds

| Arm | Models | Cells | Seeds | Hardware / dtype |
|---|---|---|---|---|
| Seeds (V10 models) | Qwen3-1.7B-Base, SmolLM2-1.7B | W2g32, W2g64, W3g128, W3g64 | 1, 2 (+ V10 seed 0) | T4, fp16, as seed 0 |
| Seeds (V10 models) | Qwen3-4B-Base | same 4 cells | 1, 2 (+ V10 `-rtx` seed 0) | RTX/L4, fp16, as seed 0 |
| **Confirmation** | Llama-3.2-3B, Qwen2.5-3B, Phi-3.5-mini-instruct | W2g32, W2g64, W3g128, W3g64, W3g32, W4g128 | 0, 1, 2 | RTX/L4, bf16 |
| Secondary | the 3 confirmation models | W2g32, W2g64, W3g64, W3g32 | 0 | RTX/L4, bf16, `tier_group = g` |

Notes on the models:

- Llama-3.2-3B weights come from `unsloth/Llama-3.2-3B`. Its safetensors sha256 are identical to
  `meta-llama/Llama-3.2-3B` (verified):
  - 584d8d3e…e002
  - 4719a045…cefb
- Phi-3.5-mini has no base release, so the instruct model is used, evaluated on raw text like the others. Its fused
  `qkv_proj` and `gate_up_proj` are quantized as single matrices (`configure_arch`).
- The seed changes **only** the C4 calibration draw (`calib_c4(..., seed)`). The eval windows are fixed.

## Metric and decision rule

- **Primary metric:** per-cell ΔNLL = NLL(tier) − NLL(best-GPTQ) on wikitext-2 test, using paired windows.
  ΔNLL < 0 means the tier method wins.
- **Per cell and per seed:**
  - Paired bootstrap over eval windows: 10,000 resamples, 95% CI.
  - The seed-specific best-GPTQ is the reference.
- **Per cell, pooled over seeds:**
  - Inverse-variance random-effects pooling (DerSimonian–Laird) of the per-seed ΔNLL, using the bootstrap SEs.
  - Two-sided p from the pooled z.
- **Multiplicity:** Holm–Bonferroni at α = 0.05 over all confirmation cells (3 models × 6 = 18 tests).
- **Confirmatory claims:**
  - **(C1)** For each new model, the tier method wins (Holm-adjusted p < 0.05, pooled ΔNLL < 0) in at least 4 of 6
    cells, **and** loses significantly in none.
  - **(C2)** Across the 18 confirmation cells, the median pooled ΔNLL is < 0. Tested with a sign test.
- **Seed arm on the V10 models:** this arm is a robustness report, not a confirmation. For each cell it reports:
  - the seed-pooled ΔNLL and its CI;
  - whether the sign agrees across all 3 seeds.
- **C4 validation NLL:** reported as a secondary metric with the same machinery, and no claims rest on it.
- **Failures:** a job that fails twice for a code-independent reason is reported as missing. It is not imputed.
  A cell with fewer than 2 seeds is excluded from pooling and the exclusion is reported.

## Secondary arm (exploratory, no confirmatory claims)

- `tier_group = g`: the tier variants are evaluated at the target group size instead of 128. The result is
  compared with the primary (`tier_group = 128`) result of the same cell and seed 0.
- The question is whether the V10 SmolLM2 losses in fine-group cells came from fixing group 128.
- This arm is reported as exploratory whatever it shows.

## Software lock

- **Code:** `experiments/qlab/release/` built by `release.py` from the commit of this file.
  - The release runs `test_qlab.py` and `test_jobs_smoke.py` (qwen3, llama, qwen2 and phi3 tiny models).
  - The orchestrator records the `release_sha` of every job.
- **Jobs:** the plan is `experiments/qlab/make_plan.py` at this commit, in the V11 block.
- **Analysis:** the analysis code is written after the lock, but it must implement exactly the rule above.

## Deviations



1. **2026-12-08, exploratory arm added after the lock (primary method and confirmatory rule unchanged).**
   - Cause: the offline diagnosis (`experiments/analysis/SMOL_DIAGNOSIS.md`) found that the tier path always runs
     GPTQ with act_order on, while the baseline is the better of act on/off. On SmolLM2, act_order costs
     +0.54 to +2.28 nats, and that fully explains the 2 V10 losses: against act-on GPTQ, tier wins every SmolLM2
     cell.
   - Added: `tier_act_order=False` (jobs `wq-*-tnoact`).
     - Variant `tier_row_fisher_234` with act_order off in both the E curves and the final quantize.
     - Seed 0.
     - Cells: the 7 SmolLM2 cells and the 18 confirmation cells.
   - Reported in a separate section of `RESULTS_V11.md`, together with the matched-quantizer comparisons:
     - tier(act on) − GPTQ(act on);
     - tier(act off) − GPTQ(act off).
   - No confirmatory claim rests on this arm. C1 and C2 use only the locked primary (`tier_act_order` = on).
