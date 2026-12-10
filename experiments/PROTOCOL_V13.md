# PROTOCOL V13 — orthogonality, SliM-LLM head-to-head, real speed, 13B, deterministic Fisher (LOCKED before any V13 job ran, 09/12)

Goal (user request): reposition tier allocation as an add-on layer that is orthogonal to the quantizer, and close
the four reviewer gaps:
1. tier on top of AWQ and of rotation, not only GPTQ;
2. SliM-LLM run by us in the same pipeline;
3. measured speed;
4. a 13B model, plus a deterministic Fisher.

GPU is saved by:
- PPL only, no zero-shot;
- 3 seeds only on the 3B model, seed 0 on 8B/13B;
- several methods sharing one job (one calibration, one Fisher pass, one eval set);
- no T4.

## Implementations (all verified before locking)
| method | code | check |
|---|---|---|
| AWQ (scale search, 20-point grid over x_max^r, folding into RMSNorm / v_proj / up_proj, then clip search) | `qlab.py: awq_transform, _awq_clip_layer, awq_pseudo_quantize` | **bit-identical** to mit-han-lab/llm-awq `run_awq` + `apply_awq` on tiny Llama (MHA) and Qwen2 (GQA) models: max parameter difference 0.0 (reference patched only to run on CPU and on transformers ≥ 4.48 layer outputs) |
| SliM-LLM (salience-determined bit allocation with KL search over the number of b±1 groups, salience-weighted quantizer calibration, GPTQ inside) | `qlab.py: slim_quantize, slim_sequential` | against aaronhuang-778/SliM-LLM `SliMGPTQ` on random 48×512 matrices: identical group bits, relative weight difference ≤ 3e-6. The driver follows the reference `quant_sequential`: statistics for all sublayers come from one pass over the not-yet-quantised layer. |
| Rotation ("rot", QuIP-style incoherence processing) | `qlab.py: rot_matrix, gptq_quantize` | U = A⊗B with seeded random orthogonal A, B (QuIP, Chee et al. 2023); GPTQ runs on W·U with Uᵀ H U, and the result is rotated back. Unit test: U orthogonal, 16-bit rows exact, incoherence lowered. **This is QuIP-style incoherence, not QuIP#** (no Hadamard/E8P lattice codebook); the paper must call it that. |
| Deterministic Fisher | `output_fisher` under `torch.use_deterministic_algorithms(warn_only)`, math SDPA, `CUBLAS_WORKSPACE_CONFIG=:4096:8` | every job recomputes the Fisher twice on 16 samples and stores `fisher_probe.identical` |
| Speed | `speed.py` (Triton mixed-bit GEMV/GEMM: one kernel for uniform and tier, bit-plane packing, b-bit zeros, fp16 scales) | against an fp32 dequantise+matmul reference on CPU (interpreter): max relative error 4e-4. On GPU, every timed configuration is checked again (tolerance 1e-2) before timing. |

## Variants
- `awq_rtn` = official AWQ: AWQ transform followed by AWQ RTN.
- `tier_row_fisher_234_rtnq` = tier {2,3,4} on the same AWQ-transformed weights, using AWQ's RTN quantizer. Its D-R curves are AWQ-RTN per-row errors. Byte budget = AWQ-RTN's own bytes; RTN stores no act-order index, so none is charged.
- `gptq` / `tier_row_fisher_234` with `base=awq` or `base=rot` = GPTQ and tier (GPTQ inside) on the transformed or rotated weights.
- `slim` = SliM-LLM at the target (b, g).

Every comparison below is **within one job**: same calibration samples, same evaluation windows, same hardware.

## Jobs (36; `make_plan.py` V13 block)
All jobs share these settings:
- bf16, offline, RTX PRO 6000 only;
- C4 calibration 128 × 2048 (unless marked wt2);
- WikiText2-test and C4-val PPL at 2048;
- tier group 128 with act-order;
- `fisher_det` on.

| arm | models × cells × seeds | variants per job |
|---|---|---|
| AWQ | Qwen2.5-3B {W2g64, W3g128} × seeds 0,1,2; Llama-3-8B {W2g64, W3g128} × seed 0; Llama-2-13B {W3g128, W4g128} × seed 0 | awq_rtn, tier_rtnq, gptq(awq), tier(awq) |
| ROT | Qwen2.5-3B {W2g64, W3g128} × 0,1,2; Llama-3-8B {W2g64, W3g128} × 0; Llama-2-13B W3g128 × 0 | gptq(rot), tier(rot) |
| SLIM | Qwen2.5-3B {W2g64, W3g128} × 0,1,2; Llama-3-8B {W2g64, W3g128} × 0; Llama-2-13B {W2g64, W3g128} × 0 (+ gptq_noact) | gptq, tier, slim |
| VAL | Llama-3-8B, WikiText2 calibration: W2g128 and W3g128 {gptq, slim}; W3g128 awq_rtn | — |
| DET | Llama-3.2-3B W2g64 seed 0, two identical jobs | tier |
| SPEED | Llama-3-8B linear shapes, M ∈ {1, 8, 32}, on RTX PRO 6000 and on L4 | fp16, uniform W2g64/W3g128/W4g128, tier at the W2g64 and W3g128 budgets (row bit fractions = measured Llama-3-8B tier allocations) |

## Decision rules (fixed now)
Statistic: ΔNLL on WikiText2 windows, paired bootstrap (10k).
- Multi-seed cells (Qwen2.5-3B): windows are resampled **jointly** across seeds, and Δ is averaged over seeds (correlation-aware pooling, A33).
- "Significant" = the Holm-adjusted p < 0.05 within the hypothesis family.
- C4 PPL is reported but not tested.

- **H-ORTH-AWQ (primary).** 6 cells (Q2.5-3B ×2, L3-8B ×2, L2-13B ×2).
  - Tier = `tier_row_fisher_234` on AWQ weights.
  - Reference = the better on WikiText2 (per cell, pooled over seeds) of `awq_rtn` and `gptq(awq)`.
  - **Holds** if there are ≥ 4/6 significant wins and no significant loss.
- **H-ORTH-ROT (primary).** 5 cells (Q2.5-3B ×2, L3-8B ×2, L2-13B W3g128).
  - Tier = `tier(rot)`; reference = `gptq(rot)`.
  - **Holds** if there are ≥ 3/5 significant wins and no significant loss.
- **H-ORTH-RTN (secondary).** Same 6 AWQ cells: `tier_rtnq` vs `awq_rtn`, i.e. the allocator with no GPTQ at all. Same rule as H-ORTH-AWQ.
- **H-SLIM.** 6 cells (Q2.5-3B ×2, L3-8B ×2, L2-13B ×2), Δ = tier − slim.
  - **Non-inferior** if no significant loss.
  - **Superior** if, in addition, there are ≥ 4/6 significant wins.
  - Both bpw values are printed. If SliM uses fewer bytes than tier's budget in a cell by > 0.01 bpw, that cell is flagged.
- **H-13B.** Llama-2-13B W2g64 and W3g128: tier vs the best GPTQ of {act on, act off} (chosen on WikiText2), Holm over 2.
  - **Holds** if both are significant wins.
- **H-DET.** Holds if:
  - every job reports `fisher_probe.identical = true`, **and**
  - the two DET jobs give bit-identical tier WikiText2 and C4 PPL.
- **VAL (fidelity, not a hypothesis).** Our numbers are compared with the published Llama-3-8B WikiText2 numbers (Huang et al. 2024, 2404.14047, g128, WikiText2 calibration):

  | method | cell | published | our value counts as reproduced if |
  |---|---|---|---|
  | SliM-LLM | W3g128 | 7.7 | \|ours − 7.7\| ≤ 0.4 |
  | SliM-LLM | W2g128 | 39.7 | ours ∈ [24, 64] |
  | GPTQ | W3g128 | 8.2 | \|ours − 8.2\| ≤ 0.4 |
  | AWQ | W3g128 | 8.2 | \|ours − 8.2\| ≤ 0.4 |

  A miss is reported, not hidden, and the corresponding head-to-head is labelled "our reproduction".
- **SPEED (descriptive).**
  - Per GPU and M, report the layer time of tier vs uniform at the same budget (CUDA graph, cold L2) and the GB/s against the spec peak.
  - The paper may state "tier adds at most X% latency" only with the measured X, using the best tier variant chosen **per GPU at M = 1 before** looking at M = 8/32.
  - If the Triton probe fails and the job falls back to the torch backend, no speed claim is made.

## Notes fixed in advance
- V13 tier numbers use the deterministic Fisher, so they are not pooled with V11/V12 tier numbers (another Fisher realisation, A35). V11/V12 conclusions stay as reported.
- AWQ and SliM use **our** C4 calibration in the head-to-head arms (same as tier); their papers use Pile / WikiText2. The VAL arm isolates that effect for SliM, GPTQ and AWQ on Llama-3-8B.
- Llama-2-13B = `unsloth/llama-2-13b` (ungated mirror of meta-llama/Llama-2-13b-hf), kept in private per-account kernels (licence), split into 3 kernels (Kaggle output limit).

## Analysis
`qlab/analyze_v13.py` → `RESULTS_V13.md`. Any change after seeing V13 results is reported as a deviation.

## Deviation 1 (09/12, after the H-SLIM W2g64 results; user decision) — exploratory, does not change any verdict
Observed:
- At W2g64, SliM stores more bytes than the equal-bytes budget: 2.320–2.323 bpw on Qwen2.5-3B and 2.339 bpw on Llama-3-8B, against a 2.29 bpw budget. Its 1-bit groups need an fp16 (scale, mean) pair.
- SliM also uses g64, while tier used g128.
- Tier at g64 is infeasible at the GPTQ budget (minimum 2.298 bpw > 2.291 on Qwen2.5-3B), so the locked design could not separate the two effects.

Added 8 jobs (`v13d1-*`), on the same 4 W2g64 cells (Qwen2.5-3B, seeds 0–2; Llama-3-8B, seed 0) with the same calibration, windows and deterministic Fisher:
- `tier_row_fisher_234` at **SliM's measured bpw of the same seed**;
- `tier_group` 64 (same grouping as SliM), plus `tier_group` 128 as a bytes-only control.

Comparison and test:
- Each tier is compared with the `slim_w2g64` row of the matching V13 SliM job: same seed, same calibration samples and identical evaluation windows, so the per-window pairing is valid.
- Same statistics as H-SLIM: joint-window pooling over seeds; Holm over the 2 models × 2 tier groups.
- Reported as exploratory, next to the locked H-SLIM verdict, which stays as computed.
