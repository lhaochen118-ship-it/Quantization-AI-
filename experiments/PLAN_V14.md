# PLAN V14 — kernel parity, Llama-3-70B, theory, 2-D allocation (tier × SliM)  (DRAFT, 09/12)

This is a plan, not a locked protocol. `PROTOCOL_V14.md` is written and locked after Phase 0 (feasibility probes)
and after every new code path passes its equivalence gate, and **before any V14 measurement job runs**.

Goal: move the paper from "useful heuristic with caveats" to an A*-level submission by closing the four gaps of
the V13 review, in priority order:
1. tier is 6–23 % slower than uniform in the V13 kernel;
2. there is no 70B model;
3. there is no theory;
4. tier loses to SliM-LLM at W2 on small models.

## GPU-saving rules (no loss of accuracy or of evidence)
| rule | saving |
|---|---|
| Theory is computed on CPU from the 156 `dr_curves.pt` already stored (E per row per bit, output Fisher F; V10–V13, 7.8 GB) | ~0 GPU h for 3 of 4 theory results |
| One 15-minute RTX probe and one CPU mount probe **before** staging 141 GB of 70B weights on several accounts | avoids building assets that cannot run |
| 70B: one seed, W3g128 only (the regime the user asked for); zero-shot only for fp16, best GPTQ, and tier | zero-shot is ~80 % of 70B time |
| No SliM at 70B (≈ 20 h per job, over the 12 h session limit); the 2-D study runs at 3B/8B where SliM was already run | ~40 GPU h |
| Several methods per job (one calibration, one Fisher, one eval cache), as in V13 | — |
| Kernel development runs in the Triton CPU interpreter (correctness); GPU is used only for timing | — |
| Deterministic Fisher (H-DET held in V13): tier jobs that need the same Fisher recompute it; no job chaining | robustness, ~15 min/job |

Estimated GPU, including about 30 % retries:

| block | GPU h |
|---|---|
| 70B | ≈ 30 RTX |
| 2-D | ≈ 16 RTX |
| 8B seeds | ≈ 2 RTX |
| kernel | ≈ 2 (L4 + RTX) |
| theory check | ≈ 1 (L4) |
| **total** | **≈ 50–65 GPU h** |

About 2 accounts' weekly quota; 13 asset-holding accounts are available.

---

## WP1 — Kernel that is not slower than uniform (priority 1)

**Diagnosis of V13.**
- `fused`: one launch, but the planes for 3-bit and 4-bit are constexpr-enabled for the whole grid. Every program therefore issues masked loads and unpack code for all three planes.
- `seg`: one launch per bit width, so there are small grids, tail effects and 3 launches.

The data volume equals uniform, so the 6–23 % is overhead, not bandwidth.

**Design v2 (`tier_dispatch`).**
- Rows are stored sorted by bit width (as now). A per-program **block table** (`row_start`, `n_rows`, `bits`) is built offline. Every BLOCK_N tile of output rows is uniform in bit width; at most 2 boundary tiles per matrix are split.
- One launch. Each program reads its table entry and takes a **runtime scalar branch** to the specialised 2-, 3- or 4-bit body, which is the *same* code path as the uniform kernel. So a tile costs exactly what a uniform tile of that width costs.
- The epilogue writes `y[:, perm[j]]` (in-kernel scatter, already measured at +2 % in V13 `fused_perm`). This removes any need to fold permutations into the next layer, which is impossible for o/down (residual stream), q/k (RoPE pairs), and gate/up (elementwise product).
- Same split-K and autotune space as uniform. The tile config is chosen per (shape, M) by the same autotuner for both methods, so the comparison is fair.
- Optional `tile_align` allocation: round each tier's row count to a multiple of BLOCK_N by moving the marginal rows in Lagrangian order. The proxy-loss cost is reported on CPU from the stored curves; it is expected to be < 0.1 %.

**Measurements.**
- Layer = the 7 Llama-3-8B linears; plus Llama-2-13B and Llama-3-70B shapes.
- M ∈ {1, 8, 32}, CUDA graph, cold L2, median of 200, on L4 and RTX PRO 6000.
- Report GB/s against the peak.
- New: **end-to-end decode step**. All 32 Llama-3-8B layers run in one CUDA graph: linears through the kernel, plus RMSNorm, RoPE, SDPA with a 1024-token KV cache, and the LM head in fp16. Reported as tokens/s for fp16, uniform, and tier at the same bytes.

**Pre-registered criterion (H-SPEED).**
- tier_dispatch / uniform layer time ≤ 1.05 at M = 1, in all 4 combinations of {L4, RTX} × {W3g128, W2g64}.
- Secondary:
  - the same ratio at M = 8 and 32;
  - E2E tokens/s ratio ≥ 0.95.

**Fallback if not met.**
- The paper states the measured overhead and frames tier as "free with a mixed-precision kernel".
- The storage format (≤ 3 uniform sub-matrices per linear) runs on any uniform kernel with ≤ 3 launches; the E2E number under CUDA graphs is reported.

Code: `speed.py` v2 (background agent, as in V13), `test_speed.py` extended (interpreter, bit-exact against the fp32 reference).

## WP2 — Llama-3-70B at 3 bits, with zero-shot (priority 2)

**Model.**
- `NousResearch/Meta-Llama-3-70B`: an ungated mirror of meta-llama/Meta-Llama-3-70B, 30 safetensors shards, 141.1 GB bf16, revision pinned.
- Licence: kept in PRIVATE per-account kernels only, as for 13B.
- Split into 8 kernels of ≤ 18 GB (Kaggle output limit ~20 GB), built by `assets_kernel.py` with `QLAB_ASSET_FILES`, on as few accounts as the jobs need (planned: 4).

**Why the current code cannot run it.** `load_model` puts the whole model on the GPU; 141 GB > 96 GB.

**New streaming engine (`qlab.py`, used only when the model does not fit).**
- **Weights.** The model is built on the meta device. Each decoder layer is materialised from the mounted safetensors (`safe_open`), kept in host RAM if it fits (pinned when possible), and moved to the GPU only while it runs. Embedding, final norm and LM head stay on the GPU.
- **Pass 1 (H, D-R curves).** Layer by layer, as now. The calibration cache is 128 × 2048 × 8192 × 2 B = 4.3 GB on the GPU.
- **Fisher.** Exact, layered backprop:
  - Forward over a chunk of samples, storing only the 81 layer-boundary states.
  - Backward layer by layer: reload the layer, recompute it with grad, apply `backward(grad_out)`, and collect ∂L/∂y² of every linear through the same hooks.
  - Pass ∂L/∂h_in down.
  - Same deterministic settings. Chunk size is chosen from free memory.
  - The result is identical in exact arithmetic to the resident `output_fisher`.
- **Quantization and PPL.** True-sequential, one pass. After layer ℓ is quantized, the calibration cache **and the WikiText2/C4 eval caches** (4.7 + 8.6 GB) are pushed through the quantized layer. PPL is therefore obtained without ever holding the whole quantized model.
- **Zero-shot.**
  - The quantized layer is kept in host RAM as dequantized bf16. It overwrites the fp weights; a second variant re-reads the fp weights from disk.
  - Zero-shot sequences are run in chunks of ~256k tokens per weight pass.
  - HellaSwag uses **shared-context scoring**: the context is encoded once and the 4 endings are scored with its KV states. This is bit-identical to lm-eval's per-choice scoring up to fp reduction order; checked on 8B (V12 numbers) before use. It cuts zero-shot tokens from ~5.6 M to ~3.4 M.
- **Equivalence gate (before any 70B job).** On Qwen2.5-3B and Llama-3-8B, the streaming engine forced on must reproduce the resident engine:
  - Fisher max relative difference ≤ 1e-6;
  - identical allocation;
  - PPL difference ≤ 1e-4.

**Phase 0 probes (go/no-go, before staging the 70B assets on more than 1 account).**
1. RTX probe kernel (15 min), logged and stored. It records:
   - `/proc/meminfo` and the cgroup memory limit;
   - `nproc`;
   - `df` of `/kaggle/working` and `/tmp`;
   - read GB/s from `/kaggle/input` (on the mounted 13B parts);
   - pinned-memory H2D GB/s;
   - bf16 GEMM TFLOP/s.
2. One account builds the 8 parts, then a CPU kernel mounts all 8 and sha256-checks them. This tests the total-input size limit.

**Decision.**
| host RAM | plan |
|---|---|
| ≥ 160 GB | all weights in RAM |
| 80–160 GB | GPU keeps ~40 layers resident, RAM the rest |
| < 80 GB | disk streaming with page cache; Fisher chunk = 8 samples. If the estimated time exceeds 10 h per job, fall back to Qwen2.5-32B (65 GB, 4 parts), stated as a deviation. |

If the 8-part mount fails, the same fallback applies.

**Jobs (seed 0; W3g128; C4 calibration 128 × 2048; WikiText2 + C4 PPL at 2048; `fisher_det`; RTX only).** Each job stays ≤ 8 h by estimate from the probe and the 13B timings (×5.4 compute).

| job | methods | zero-shot |
|---|---|---|
| L70-G | gptq (act), gptq (noact) | fp16, best GPTQ (chosen on wt2) |
| L70-T | tier_row_fisher_234 (GPTQ) | tier |
| L70-A1 | awq_rtn, tier_rtnq (AWQ) | — |
| L70-A2 | gptq (awq), tier (awq) | — |
| L70-R | gptq (rot), tier (rot) | — |

**H-70B (primary).** 4 paired comparisons, Holm:
- tier vs best GPTQ;
- tier_rtnq vs awq_rtn;
- tier(awq) vs gptq(awq);
- tier(rot) vs gptq(rot).

HOLDS if ≥ 3 significant wins and 0 significant losses.

**H-70B-ZS (secondary).**
- Mean accuracy over 6 tasks: tier vs best GPTQ.
- Paired bootstrap over items, pooled per task. Reported with CI.
- Claim "non-inferior" only if the lower CI bound is > −0.5 pt.

**VAL-70B.**
- fp16 WikiText2 PPL (2048) within ±0.05 of the published 2.86.
- GPTQ and AWQ W3g128 within the ranges of Huang et al. 2024. The table is copied into the protocol before locking.

## WP3 — Theory: why output-Fisher × row D-R, and how good the allocation is (priority 3)

Four results. Each has a statement for the paper and a pre-registered empirical check.

**T1 — the objective is a second-order bound.**
- Under the K-FAC (Kronecker) approximation of the Fisher of a linear layer, F ≈ G ⊗ H, with G = E[g gᵀ] over outputs and H = E[x xᵀ] over inputs.
- The expected loss increase of a weight perturbation Δ is ½ Σ_{r,s} G_rs Δ_r H Δ_sᵀ.
- If quantization errors of different rows are uncorrelated (independent rounding), the cross terms vanish in expectation. Then ΔL ≈ ½ Σ_r G_rr · Δ_r H Δ_rᵀ = ½ Σ_r f_r E_r(b_r), which is exactly the tier score (output Fisher f_r = G_rr, per-row output error E_r).
- Check: a small GPU job (L4, ≈ 1 h; Qwen2.5-3B and Llama-3.2-3B). For each of 7 module types × 4 layers, apply the real tier/uniform quantization error to one matrix at a time and measure the actual ΔL on 32 held-out C4 sequences, versus ½ Σ f_r E_r.
- Pre-registered:
  - Spearman ρ(pred, actual) ≥ 0.8 across matrices;
  - measured cross-row share |Σ_{r≠s}| / Σ_r ≤ 0.2 (median).

**T2 — the allocator is certifiably optimal for that objective.**
- The allocation is a multiple-choice knapsack.
- For every λ, the Lagrangian dual g(λ) = Σ_i min_k (D_ik + λ C_ik) − λB is a lower bound on the optimum, for *any* row-wise allocation with the same bit set and byte ledger.
- Our solution is within a gap that we certify per instance.
- Proposition: the gap ≤ max_i (one item's step), i.e. O(1/N_rows) relative.
- Check (CPU, all stored instances): the relative duality gap ≤ 1e-4 in every cell. If it holds, any remaining sub-optimality comes from the proxy, not the optimiser.

**T3 — closed-form gain and when it vanishes.**
- With the high-rate model D_r(b) ≈ c_r 2^{-2b} and weights w_r = f_r c_r, continuous reverse water-filling gives b_r = b̄ + ½ log2(w_r / GM(w)). The proxy loss ratio tier/uniform is GM(w)/AM(w).
- Clipping to {2, 3, 4} gives a computable bound.
- Predictions:
  - the gain grows with the dispersion of log w across rows;
  - at W4 the set {2,3,4} can only move down, so the gain shrinks (matches 13B W4).
- Check (CPU plus stored results):
  - Spearman ρ between the predicted log-gain (from E, F of each job) and the measured ΔNLL across all ~60 stored cells (V10–V13): ρ ≥ 0.5, p < 0.01.
  - Also report how much of the variance the proxy ratio stored in `summary.json` explains.

**T4 — orthogonality explained.**
- Rotation and AWQ act on the input side (columns). They change c_r (row error constants) but not the output Fisher f_r, which depends only on the gradient w.r.t. outputs.
- Prediction: under rotation the dispersion of log f across rows is unchanged (± 10 %), while the dispersion of log c changes. The tier gain remains because f dispersion remains.
- SliM's column-group allocation exploits the column dispersion; tier exploits the row dispersion. For a separable w_{r,g} ≈ a_r · b_g the log-gains add, which motivates WP4.
- Check (CPU): from the V13 base/rot/awq `dr_curves.pt` of the same model, seed, and calibration.

Output: `analysis/theory_v14.py` → `RESULTS_V14.md` section THEORY. Proofs go to `paper/theory.md`, formal statements plus assumptions.

## WP4 — 2-D allocation: tier rows × SliM column groups (priority 4)

**Method `tier_slim`.**
- The base quantizer is SliM-LLM at mean bit t: SBA KL search for its column-group pattern at mean t, plus SQC/GPTQ inside.
- The tier D-R curves are SliM's per-row output errors at t ∈ {2, 3, 4}. Each row r is quantized by SliM at mean t_r, with the group pattern of that tier.
- Ledger (exact):
  - 3 group-bit patterns per matrix;
  - per-row tier ids;
  - SliM's (scale, mean) charges at fp16;
  - no act-order index unless SliM stores one.
- At W2 the {2,3,4} set has no room at SliM's own group size (as in V13 Deviation 1). So two tier group sizes are pre-registered, tg ∈ {64, 128}; tg128 frees scale bytes for upgrades.
- Budget = SliM's measured bytes in the same job (tolerance + 0.0005 bpw, reported).

**Equivalence gate.** With all rows forced to tier b, `tier_slim` must reproduce `slim` bit-exactly.

**Jobs.**
- Qwen2.5-3B and Llama-3-8B, each at {W2g64, W3g128}, seeds {0, 1, 2}: 12 jobs.
- Each job runs slim, gptq, tier (GPTQ), and tier_slim.
- Llama-3-8B seeds 1 and 2 also answer the "one seed at 8B" critique.

**H-2D (primary).**
- tier_slim vs slim, 4 cells (pooled over 3 seeds); at W2 the better of tg64 and tg128 counts only if both are included in the Holm family (6 tests).
- HOLDS if ≥ 3 of the 4 cells show a significant win and 0 cells a significant loss.

**H-2D-b (secondary).** tier_slim vs tier (GPTQ), same 4 cells. This tests whether the column dimension adds on top of rows.

**H-SEED8B (secondary, robustness).**
- tier vs best GPTQ at Llama-3-8B W2g64 and W3g128, pooled over 3 seeds.
- Must keep the V11/V12 sign, and be significant.

---

## Order of work and duration
| phase | content | GPU | wall time |
|---|---|---|---|
| 0 | RTX probe; build 8 parts on 1 account; mount probe; WP3 T2–T4 on CPU (runs while waiting) | ≈ 0.3 h | ~0.5 day |
| 1 | Code: streaming engine and its equivalence gate (main session); kernel v2 (1 background agent); tier_slim and its gate; theory scripts. All tests on CPU, then 1 GPU smoke per new path. Lock `PROTOCOL_V14.md`. | ≈ 2 h | ~1 day |
| 2 | 70B parts on the job accounts (CPU kernels); release; run all jobs (orchestrator with `rtx_only`; kernel on L4 and RTX) | ≈ 50 h | ~1.5–2 days (70B jobs are the long pole) |
| 3 | `analyze_v14.py` → `RESULTS_V14.md`; lessons; update the paper claims | 0 | ~0.5 day |

Total ≈ 3–4 days of wall time if the probe says RAM ≥ 80 GB.

## Risks and pre-planned answers
| risk | answer |
|---|---|
| 70B does not fit in RAM / input mount limit | fallback order: GPU+RAM split → disk streaming → Qwen2.5-32B (stated deviation) |
| A 70B job exceeds the 12 h session limit | the job splits by method (as in the table); if pass 1 + Fisher alone exceed 6 h, the curves and Fisher are saved as the job's output (< 1 GB) and a chained job mounts them (orchestrator `deps`) |
| Kernel v2 still > 1.05× | fallback framing (WP1) with E2E numbers; no claim of parity |
| T1/T3 correlations fail | reported as a negative result; the paper then presents the objective as a heuristic motivated by T1 and keeps T2 (the certificate holds regardless) |
| tier_slim loses to slim at W2 | reported; the paper's position becomes "orthogonal to quantizers (H-ORTH), complementary at W3" |
| Licence / public repo | 70B weights only in private kernels; account names anonymised by the pre-commit hook; no tokens in the repo |

## What will NOT be done (to save GPU)
- No 70B at W2, W4, more seeds, or SliM.
- No zero-shot for AWQ/rot at 70B.
- No new 3B/8B zero-shot beyond V12.
