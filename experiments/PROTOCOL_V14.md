# PROTOCOL V14 — 70B, 2-D allocation (tier × SliM), kernel parity, theory checks (LOCKED 09/12 before any result job)

Plan: `PLAN_V14.md` (rev. 3). This protocol fixes the jobs, the variants, the statistics and the decision rules
**before** any job that produces a tested number runs. The gate sessions (offload gate, 70B dry run, kernel bench
sweep) produce no tested number; they only decide whether the code may be used.

LOCK: 2026-12-09, this commit. Gate results before lock (no tested number among them):
- Offload gate (Qwen2.5-3B, RTX): Fisher, H, GPTQ weights, NLL bs1/bs4, restored weights, zero-shot loglik all
  **bit-identical** resident vs offloaded. S10 fast-search gate on GPU (4 layers, both cells): identical patterns.
- 70B dry run v1: load 141.1 GB in 128 s (1.10 GB/s), eval 1.1 s/window, Fisher 6.0 s/sample, HellaSwag 0.16 s/doc,
  then **OOM** in the per-layer GPTQ step with 34/80 layers GPU-resident. Fix (memory only, no numeric change):
  reserve 44 GB (fewer resident layers) + `expandable_segments`. Dry run v2 must pass before the 70B jobs start.
- H-SPEED is measured by the gate bench sessions (criterion pre-registered in PLAN_V14 WP1, unchanged); its result is
  reported in RESULTS_V14 as measured there (W3g128 and W2g64, L4 and RTX).
- 70B dry run v2: per-layer GPTQ passed; **OOM in AWQ** (28 GB feature buffers + full-size temporaries on GPU).
  Fix: offloaded models keep AWQ features in pinned host RAM and compute the activation scale as a chunked fp32 sum
  (differs from the one-shot mean only by fp32 summation order; resident models unchanged). See LESSONS A43.
- 70B dry run v3: **DRY70B_PASS**. Per layer: pass-1 D-R 36 s, GPTQ 23 s, AWQ 77 s, rot+GPTQ 25 s; Fisher 6.0 s/sample;
  eval 1.33 s/window; peak GPU 95.7 GB of 102 GB, max RSS 138 GB of 177 GB. Because an offloaded layer being
  quantised (+ one prefetched) adds ~3.4 GB on top of that peak, the real 70B jobs use reserve 50 GB (memory only).

## Implementations and their checks
| item | code | check before use |
|---|---|---|
| Offload engine (models larger than the GPU) | `qlab.py`: `OffloadEngine`, `_LayerOffload`, `resident`, `layer_checkpointing`, `load_model_layered`, disk `snapshot_weights` | CPU: `test_offload.py` (forward, PPL, Fisher, stats, GPTQ, AWQ, SliM, zero-shot, restore, loader + sha) and `test_jobs_smoke.py` (all four 70B job shapes through `job_wq`) **bit-identical** to resident. GPU gate (Qwen2.5-3B, 18/36 layers offloaded): Fisher, H, GPTQ weights, per-window NLL (bs 1 and 4), restored weights, zero-shot loglik must all be **bit-identical**; otherwise no 70B job runs |
| 70B per-layer checkpoint | `reshard_kernel.py` (10 private CPU kernels per account) | sha256 of every file checked at every load; re-sharding bit-exact on Qwen2.5-3B (98/98 tensors) |
| `tier_slim` + fast SliM search | `tier_slim.py`, `jobs.py: run_tier_slim` | CPU: `test_tier_slim.py` (fast ≡ reference patterns on adversarial cases; forced tier b ≡ slim bit-exact; ledger by hand). In every job: S10 gate (fast-search patterns ≡ reference patterns on every matrix; on mismatch the reference search is used and logged) and layer-0 forced-tier gate |
| kernel v2 `tier_dispatch` | `speed.py` | interpreter tests bit-exact vs fp32 reference (22 configurations); on GPU every timed configuration re-checked (tol 1e-2) |
| T1 check | `jobs.py: t1_check` | CPU smoke: runs, restores weights exactly (later results unchanged) |

## Common settings (as V13 unless stated)
bf16; offline; RTX PRO 6000 only for every PPL job (S14); C4 calibration 128 × 2048 (seed = job seed); WikiText2-test
and C4-val PPL at 2048; GPTQ act-order, percdamp 0.01; tier group 128 with act-order; `fisher_det` on; tier set
{2,3,4} (`tier_row_fisher_234`); byte ledger as V13 (mixed-row matrix: +16 bits/row permutation + 4 bits/row tier id).

## A. Llama-3-70B (`NousResearch/Meta-Llama-3-70B`, revision pinned in the manifests), W3g128, seed 0
70B-only settings: offload engine (`layered`), `eval_bs` 16, `zs_tok_budget` 65 536 (amended before any 70B result: 262 144 OOMed the GPU in the L70-B zero-shot; memory only) (same for every 70B
configuration, so all paired comparisons are unaffected), V12 zero-shot scorer (per choice, lm-eval semantics),
tasks as V12. Fisher on 128 samples in every job (no import between jobs).

| job | variants |
|---|---|
| L70-B | bf16 PPL + bf16 zero-shot |
| L70-G | gptq (act-order), tier_row_fisher_234; PPL + zero-shot for both |
| L70-A | base=awq: awq_rtn, tier_row_fisher_234_rtnq, gptq(awq), tier_row_fisher_234(awq); PPL only |
| L70-R | base=rot: gptq(rot), tier_row_fisher_234(rot); PPL only |

- **H-70B (primary).** 4 paired comparisons on WikiText2 ΔNLL (paired bootstrap over windows, 10k), Holm:
  tier vs gptq; tier_rtnq vs awq_rtn; tier(awq) vs gptq(awq); tier(rot) vs gptq(rot).
  **Holds** if ≥ 3 significant wins and 0 significant losses.
- **H-70B-ZS (secondary).** Mean accuracy over the V12 tasks (acc_norm where defined), tier vs gptq, paired bootstrap
  over items pooled per task, 95 % CI. "Non-inferior" only if the CI lower bound > −0.5 pt.
- **VAL-70B (sanity, not a hypothesis).** bf16 WikiText2 PPL in [2.80, 2.95] (Huang et al. 2024, arXiv:2404.14047v1,
  Table 2: 2.9). GPTQ W3g128 WikiText2 PPL ≤ 6.5 and AWQ (awq_rtn) ≤ 6.0 (Table 2: 5.2 and 4.8 with WikiText2
  calibration; ours is C4, which raises WikiText2 PPL; bound = published × 1.25). A violation stops the 70B claims
  until explained.
- Fisher consistency (reported): per-row Fisher of L70-A vs L70-G (AWQ: f_A = s² f_G on v/up rows, equal elsewhere
  up to fp reduction order); of L70-R vs L70-G on q/k/v/gate/up.

## B. 2-D allocation (tier × SliM), Qwen2.5-3B and Llama-3-8B, cells W2g64 and W3g128, seeds 0, 1, 2
- Reuse (S3): Qwen2.5-3B seeds 0–2 and Llama-3-8B seed 0 reuse the V13 per-window NLL of slim, gptq and tier.
  These jobs run `gptq` (anchor) + `tier_slim`, with `slim_ref_alloc` = the V13 `alloc_slim.pt` of the same cell
  and seed. Reuse is valid only if the anchor's per-window NLL, the calibration sha256 and the eval sha256 equal V13;
  otherwise the cell is rerun in full.
- Full jobs: Llama-3-8B seeds 1, 2: `slim`, `gptq`, `tier_row_fisher_234`, `tier_slim`.
- `tier_slim`: both tier group sizes tg ∈ {64, 128}; budget = SliM's ledger from the reference patterns of the same
  cell, tolerance +0.0005 bpw; final pass with the budget tracker (moves rows one tier, carries the difference).
- **H-2D (primary).** 4 cells (model × cell), seeds pooled with joint window resampling (A33); per cell 2 tests
  (tg64, tg128) → Holm over 8. A cell is a win if at least one tg is a significant win and none a significant loss.
  **Holds** if ≥ 3 of 4 cells are wins and no cell has a significant loss.
- **H-2D-b (secondary).** tier_slim (better tg, chosen by the same rule) vs tier_row_fisher_234 (GPTQ), same cells.
- **H-SEED8B (secondary).** tier_row_fisher_234 vs gptq at Llama-3-8B W2g64 and W3g128, seeds 0–2 pooled: same
  sign as V11/V12 and significant (Holm over 2).

## C. Kernel parity (H-SPEED)
`speed.py bench_v14`, one session per GPU type (L4, RTX PRO 6000), random weights, CUDA graph, cold L2, median of
200. Tier row fractions = measured Llama-3-8B tier allocations; tier bytes = smallest value ≥ uniform bytes.
- **H-SPEED (primary).** tier_dispatch / best uniform (faster of V13 uniform and v2-on-uniform) ≤ 1.05 at M = 1 on
  the Llama-3-8B layer, in all 4 of {L4, RTX} × {W3g128, W2g64}.
- Secondary: the ratio at M = 8, 32; 13B and 70B shapes; end-to-end decode tokens/s ratio ≥ 0.95.
- Fallback if not met: the paper reports the measured overhead and frames tier as "free with a mixed-precision
  kernel" (PLAN WP1).

## D. Theory checks
- **T1** inside the Llama-3-8B seed-1 W3g128 full job (`t1_check`): 7 module types × 4 layers × RTN b ∈ {2,3,4},
  one matrix at a time, 32 held-out C4-val windows. Pass: Spearman ρ(pred, ΔL) ≥ 0.8 and median cross-row share ≤ 0.2.
- **T2** (certificate): relative duality gap ≤ 1e-4 in every V14 job (CPU, from stored curves).
- **T3 (out of sample)**: the discrete proxy ratio (selected on V10–V13 data, ρ = 0.60) must predict the V14 measured
  ΔNLL (tier vs its own base, all V14 cells): Spearman ρ ≥ 0.5, p < 0.01. Closed form is reported, not tested.
- **T4**: sd of log f unchanged under rotation (± 10 %) on the 70B G/R jobs.

## Deviations already known
- 70B: zero-shot uses the V12 per-choice scorer, not the shared-context scorer of the plan (PLAN W4).
- 70B: no S12 Fisher import; every job computes its own Fisher (PLAN W2).
- 70B batching differs from small models (eval bs 16, zero-shot token budget 262 144); within-70B comparisons only.
