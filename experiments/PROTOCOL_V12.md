# PROTOCOL V12 — scale-up to Llama-3-8B + downstream zero-shot (LOCKED before any V12 job ran, 09/12)

Scope, chosen to save GPU (user decision): no AWQ/QuIP#/OmniQuant runs (published numbers are cited as context
only), no extra Llama-3.2 seeds. 10 GPU jobs, seed 0, bf16, offline kernels.

## Jobs
| arm | model | cells | variants | zero-shot |
|---|---|---|---|---|
| ZS | Llama-3.2-3B, Qwen2.5-3B, Phi-3.5-mini | W2g64, W3g128 | gptq, gptq_noact, tier_row_fisher_234 (+ bf16 reference) | yes |
| 8B | Llama-3-8B (`unsloth/llama-3-8b`, ungated mirror of Meta-Llama-3-8B) | W2g64, W2g128, W3g128, W4g128 | same | W2g64, W3g128 only |

Same pipeline as V11: C4-train calibration 128 × 2048 (seed 0), WikiText2-test and C4-val PPL at 2048,
tier_group 128, tier act_order on, equal-bytes budget. 8B jobs run on RTX PRO 6000 only (`rtx_only`), so the Fisher
context stays 2048. The ZS arm re-quantizes seed 0 of the 3B models; its PPL must reproduce V11 seed 0
(sanity check, reported).

## Zero-shot scorer
Own implementation (`jobs.py: zeroshot_eval`), lm-evaluation-harness v0.4 conventions: ARC-e/ARC-c (test),
HellaSwag (val), PIQA (val), WinoGrande-xl (val, partial scoring), LAMBADA-openai (test, greedy last word).
Before locking it was verified against lm-eval 0.4.13: SmolLM2-135M, 150 documents per task, **0 per-document
mismatches** in acc and acc_norm, identical LAMBADA perplexity (`analysis/ZS_CHECK.md`).
Reported metric per task: acc_norm for ARC-e, ARC-c, HellaSwag and PIQA; acc for WinoGrande and LAMBADA.
Mean = unweighted mean of the 6.

## Decision rules (fixed now)
Reference = best GPTQ of {act on, act off}, **chosen on WikiText2 PPL** (as in V11), never on zero-shot.

- **H8 (Llama-3-8B, PPL):** per cell, paired bootstrap over WikiText2 windows (10k) of ΔNLL = tier − reference,
  Holm over the 4 cells. **Holds** if there are ≥3/4 significant wins and no significant loss.
- **HZ (zero-shot):** per model × cell (8 cells: 3 × 2 for 3B, 2 for 8B), Δacc = mean-of-6 (tier) − mean-of-6
  (reference). Paired bootstrap that resamples documents within each task (10k), Holm over the 8 cells.
  **Holds** if no cell has a significant loss and Δacc > 0 in ≥6/8 cells. We do not expect the zero-shot
  differences to be significant at W3 (expected effects < 1 point); HZ is mainly a non-inferiority check.
- **Costs (report only):** quantization time (`quant_s`), peak GPU memory (`peak_mem_gb`, peak during
  quantization + evaluation), and exact bits per weight of tier vs the uniform budget, for all V11/V12 jobs.

## Context table (no test)
Published Llama-3-8B WikiText2 PPL (Huang et al. 2024, arXiv 2404.14047, Table 1, g128): FP16 6.1; GPTQ
W4 6.5 / W3 8.2 / W2 210; AWQ W4 6.6 / W3 8.2 / W2 1.7e6; QuIP (no group) W4 6.5 / W3 7.5 / W2 85.1;
SliM-LLM W4 6.4 / W3 7.7 / W2 39.7; DB-LLM W2 13.6; PB-LLM W2 24.7.
**Caveat, to be printed with the table:** they calibrate on WikiText2, we calibrate on C4. Calibrating on WikiText2
lowers WikiText2 PPL, so this table is context only. The controlled comparison is our own GPTQ under the same
pipeline. Their zero-shot table is not used (the extracted layout is ambiguous).

## Analysis
`qlab/analyze_v12.py` → `RESULTS_V12.md`. Any change to these rules after seeing V12 results is reported as a
deviation.

## Deviation 1 (09/12, after the V12 results; user decision)
W2g128 turned out infeasible for tier {2,3,4} (LESSONS A34), so H8 had only 3 cells and is **not met as locked**
(2 wins, 1 tie). Added one job: Llama-3-8B W2g128 with the V11 fallback variant `tier_row_fisher` (tier set
{0,2,3,4,8,16}), seed 0, reference = best GPTQ from `wq-l3b8-w2g128` (GPTQ reproduces exactly across runs, A35).
Reported separately as exploratory; it does not change the locked H8 verdict.
