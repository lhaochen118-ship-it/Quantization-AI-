# PLAN V14 — kernel parity, Llama-3-70B, theory, 2-D allocation (tier × SliM)  (DRAFT rev. 3, 09/12)

This is a plan, not a locked protocol. `PROTOCOL_V14.md` is written and locked after Phase 0 (feasibility probes)
and after every new code path passes its equivalence gate, and **before any V14 measurement job runs**.

Goal: move the paper from "useful heuristic with caveats" to an A*-level submission by closing the four gaps of
the V13 review, in priority order:
1. tier is 6–23 % slower than uniform in the V13 kernel;
2. there is no 70B model;
3. there is no theory;
4. tier loses to SliM-LLM at W2 on small models.

## GPU-saving rules (no loss of accuracy or of evidence) — revised after auditing the V13 logs

Audit of the 42 V13 kernel logs (`kaggle_log.txt`, time from boot to `model=` versus `DONE`) shows that most GPU
time was spent on things other than computation.

**S1. Model loading cost 38.5 % of all V13 GPU hours (8.9 of 23.2 GPU h).** The GPU sat idle meanwhile.

| model | load time | share of job |
|---|---|---|
| Llama-2-13B (3 mounted parts) | 4 715 s, ≈ 5.5 MB/s | 62 % |
| Llama-3-8B | 187 s | 12 % |
| Qwen2.5-3B | 100 s | 15 % |

At the 13B rate, 141 GB of 70B weights would take ~7 h *per job*.

The cause is `from_pretrained` doing random, lazy (mmap) access to safetensors on the mounted `/kaggle/input`
filesystem. Fix:
1. Read every shard **sequentially, with large blocks and several threads**, into host RAM, or into local disk if RAM is short.
2. Then load from there.
3. For 70B, re-shard the weights **on the free CPU asset kernels** into one file per decoder layer, so streaming reads each layer exactly once, sequentially. While the GPU computes layer ℓ, a background thread prefetches layer ℓ+1 (double buffering).

The Phase-0 probe measures the sequential throughput and the time saved on 13B before anything else is built. This is lesson A40.

**S2. Merge per-model work into few jobs, and share the FP pass.** A 70B job set of 3 instead of 5, with no method dropped:
- One full-precision pass already produces everything that does not depend on a quantized model:
  - bf16 PPL and bf16 zero-shot;
  - H (input Gram) and the D-R curves for the GPTQ base;
  - the output Fisher.
- Each quantized variant still gets its own true-sequential pass. That is the method, and it is not shortcut.

**S3. Reuse V13 results instead of rerunning them, but only with a bit-exact reproduction check.**
- V13 already holds, for Qwen2.5-3B seeds 0–2 and Llama-3-8B seed 0, the per-window NLL of:
  - slim, gptq, and tier (GPTQ) at W2g64 and W3g128;
  - Deviation-1 tier at SliM's bytes.
- These come from the same calibration seed (sha recorded), the same eval windows, the same RTX hardware, and deterministic code (GPTQ reproduces exactly; Fisher shown deterministic in H-DET).
- The V14 2-D jobs on those cells compute only `tier_slim`, plus one **anchor**: gptq, recomputed.
- The analysis requires all of these to be identical before it reuses the V13 numbers:
  - the anchor's per-window NLL vs V13;
  - the calibration sha256;
  - the bf16 per-window NLL.
- If any differs, that cell falls back to a full in-job comparison (the job config already carries the full method list behind a flag).

Only Llama-3-8B seeds 1–2 need full jobs.

**S4. 70B baseline pruning backed by data.**
- GPTQ without act-order is dropped at 70B W3g128.
- In all 9 Llama-family W3g128 runs of V11–V13, act-order was better (noact/act PPL ratio):
  - Llama-3-8B: 1.285;
  - Llama-2-13B: 1.005;
  - Llama-3.2-3B: 63–139.
- Noact was ahead only on Phi-3.5 (0.97). This saves one 70B sequential pass (~36 min).
- Stated in the protocol, with this table.

**S5. Zero-shot is the 70B cost driver: HellaSwag is 69 % of zero-shot time (105 of 152 s on 3B).** *(Superseded in rev. 3 by W4: the V12 scorer is kept. This costs ≈ +1 GPU h but no wall time, and saves ~1 h of code and one verification on the critical path.)*
- Shared-context scoring of HellaSwag encodes the context once for the 4 endings. It is mathematically identical to per-choice scoring, and is checked against the V12 8B/3B numbers before use.
- This roughly halves zero-shot time.
- Zero-shot runs only for fp16, GPTQ, and tier.

**S6. Move every non-GPU step to free CPU kernels or to this container.**
- On CPU kernels: re-sharding, tokenisation of eval/zero-shot sets, and sha checks.
- In this container:
  - theory T2–T4, from the 156 stored `dr_curves.pt` (7.8 GB);
  - kernel correctness, in the Triton interpreter.
- The T1 proxy-fidelity check runs **inside** the Llama-3-8B seed-1 job, which has the model, Fisher and curves loaded already: ~10 extra minutes instead of a separate job.

**S7. Fail fast instead of failing after 8 h.**
1. A **Llama-3-70B dry run** (rev. 3, W3). All 80 layers are loaded, which tests IO, RAM and offload at full scale. Every full-depth path then runs on a few samples: Fisher on 2 samples, PPL on 2 windows, zero-shot on 20 items. Every per-layer path (AWQ, rot, GPTQ, tier) runs on 2 layers. Each phase is timed, and the times fix the final job split. About 25 min on RTX.
2. CPU tests on tiny random Llamas with 70B-like GQA ratios.
3. A peak-memory estimator checked against the dry run.
4. Each job saves results per variant as soon as it has them (already done), and each 70B job is estimated at ≤ 6 h.

**S8. Hardware choice.** Kaggle quota is counted in hours whatever the GPU, so everything heavy runs on RTX PRO 6000, the fastest. L4 is used only for the L4 speed timing. No T4.

**S9. One shared public dataset, mounted by every kernel: `qlab-shared-v14`.** Created 09/12 on acc21, public, 27 MB, next to `qlab-assets`, which is unchanged. It contains:
1. **Zero-shot task files** at the V12/V13 pinned revisions, sha256 equal to the V12 provenance. Licences are listed in the dataset description: ARC (CC BY-SA), HellaSwag (MIT), PIQA (AFL-3.0), WinoGrande (CC-BY), LAMBADA (CC BY), WikiText-2 train (CC BY-SA). New accounts no longer need a private per-account zero-shot kernel. The files use the qlab asset layout and manifest, so the existing `local_asset` lookup finds them with no code change.
2. **`pretok/`:** token ids of the WikiText-2 test windows, the C4 validation windows, and the C4 calibration samples (seeds 0–2), for the Qwen2.5 and Llama-3 tokenizers.
   - The sha256 equals the V13 provenance for all 8 tensors that V13 recorded; Llama-3 seeds 1–2 have no V13 run.
   - The Llama-3-70B mirror's `tokenizer.json` is byte-identical to Llama-3-8B's, so the 70B jobs use the same files.
   - Jobs load these instead of parsing the 300 MB C4-train file: −20 to 30 s of GPU time per job, measured here. The tensor sha is still checked and logged.
3. ~~Later: the 70B output Fisher from L70-G~~ (dropped in rev. 3: the 70B jobs run in parallel, W2).

**Model weights stay private** in per-account kernels (licences: Llama 2/3, Qwen research licence). The 70B weights are staged on **2 accounts only**: 3 jobs ≈ 11 GPU h fit in one account's 30 h weekly quota, and the second account is for parallelism and backup.

**S10. Fast SliM group search (the largest remaining lever).**
- In V13, SliM costs 5.6–10× GPTQ, measured on 8B: 1 186 s (W3g128) and 2 093 s (W2g64) against 211 s. About 80–88 % of that is the KL search over the number k of b±1 groups: for each candidate, a full x·W_kᵀ over 128 × 2048 tokens.
- `tier_slim` needs about 6 such searches per matrix: 3 tiers in pass 1 and 3 in the final pass. Run naively, the 2-D block would cost ≈ 25 GPU h.
- Candidates k and k+1 differ in exactly 2 column groups. So y_{k+1} = y_k + x_{G_lo}·ΔW_loᵀ + x_{G_hi}·ΔW_hiᵀ, which costs 2g/K of a full product.
- The KL formula is unchanged (the reference's clamp(1e-6) included), samples are batched, and an estimated 3–10× is saved on the search.
- Same algorithm, different rounding order: the reference runs these products in TF32.
- **Gate:** on Qwen2.5-3B seed 0, both cells, all matrices, the fast search must choose the same k as the reference search on every matrix. If it does not, the fast search is not used. Its cost is one reference SliM run, ≈ 25 min.
- The **SliM baseline** in the new Llama-3-8B seed 1–2 jobs always uses the reference search (baseline fidelity first). Only `tier_slim` uses the fast search, and it passes the gate "all rows at tier b ≡ slim with fast search".

**S11. Several jobs per RTX session (concurrency), measured before use.**
- Kaggle counts quota per session hour, not per unit of GPU utilisation. Small-model jobs are partly CPU- and launch-bound (Python column loops in GPTQ and SQC) and use 24–32 GB (Qwen2.5-3B) or 43–51 GB (Llama-3-8B) of the 96 GB.
- The Phase-0 probe runs the same Qwen pass-1 segment 1×, 2× and 3× concurrently and measures throughput. Results must be **bit-identical** to the solo run.
- Adopted only if 2 concurrent jobs finish in ≤ 1.4× the solo time (≥ 30 % saving).
- Expected use: 3 Qwen seeds in one session; 2 Llama-3-8B jobs per session.

**S12. 70B ordering: L70-G first (fail-fast), then L70-A and L70-R import its Fisher.** *(Superseded in rev. 3 by W2: chaining put ~3.8 h on the critical path to save 0.5 GPU h. The fail-fast role moves to the full-load dry run, W3.)*
- L70-G is the main result and the first full-size test of the streaming engine. If it fails, no other 70B hours have been spent.
- The output Fisher is method-independent:
  - rotation acts on inputs, so f is identical;
  - AWQ scales v/up rows by 1/s, so f_r becomes s_r² f_r, exactly;
  - the deterministic Fisher makes it bit-reproducible.
- L70-A and L70-R therefore load it from `qlab-shared-v14` (−2 × 15 min) and recompute only a 16-sample probe, which must equal the imported values on those samples.

**S13. Merge cells and skip proven re-checks in small-model jobs.**
- One job per (model, seed) runs both cells W2g64 and W3g128. It shares the load, the data, the Fisher (cell-independent), and the anchor.
- The bf16 eval and the 2× Fisher determinism probe are skipped in 3B/8B jobs: the probe was identical in 34/34 V13 jobs, and the bf16 per-window NLL is already stored. Both are kept in the 70B jobs (new engine).
- GPTQ noact is dropped for the Llama-3-8B seed 1–2 jobs too: act-order was better in every 8B cell (noact/act 1.015–2.05).

**S14. No hardware switching for reused cells.** Reused V13 baselines are RTX numbers, so every job that is compared with them runs on RTX only (`rtx_only`), and the anchors check this. L4×4 is used only for the L4 speed timing.

**Estimate (V13 phase timings scaled by parameter count; zero-shot scaled from the 3B log; buffer ≈ 20 %).** The 2-D row of the previous revision missed the ~6 SliM searches per matrix; it is corrected here.

| block | first draft | rev. 1 | rev. 2 (S9–S14) |
|---|---|---|---|
| 70B (3 jobs) | ≈ 30 | ≈ 11 | ≈ 10 |
| 2-D + 8B seeds | ≈ 18 | ≈ 11 (understated; really ≈ 25) | ≈ 10, or ≈ 7 with S11 |
| kernel timing (L4 + RTX) | ≈ 2 | ≈ 1.5 | ≈ 1.5 |
| T1 check | ≈ 1 | ≈ 0.2 | ≈ 0.2 |
| probe + dry run + S10/S11 gates | ≈ 0.3 | ≈ 0.7 | ≈ 1.2 |
| **total** | **≈ 50–65** | **≈ 25–30 (really ≈ 40)** | **≈ 20–23 GPU h** |

Same hypotheses, same models, same cells, same statistics. The only baseline changes are S4 and S13: GPTQ noact is dropped where data show act-order always wins.

---

## Phase 0 results (09/12)

| check | result |
|---|---|
| RTX PRO 6000 machine | 177 GB RAM (cgroup 188 GB), 48 CPUs, `/dev/shm` 87 GB, local disk (`/`) 2.5 TB free, `/kaggle/working` 20 GB. bf16 GEMM 410 TFLOP/s, TF32 212, pinned H2D 53 GB/s. `/kaggle/input` is `fuse.gcsfuse` |
| **Anchor (S3)** | V13 release code, new session and machine: Qwen2.5-3B s0 bf16 and GPTQ W3g128 per-window NLL (wt2 + c4) **bit-identical to V13**, calib sha equal. Reusing V13 baselines is valid |
| **Concurrency (S11)** | same job ×1 / ×2 / ×3 in one session: wall 277 s / 318 s / 446 s, i.e. **2 jobs in 1.15× (−42 % GPU h), 3 jobs in 1.61× (−46 %)**. All 6 runs bit-identical to V13. GPTQ phase 131 → 207 → 289 s (CPU/launch-bound, overlaps well); eval 23 → 47 → 70 s (GPU-bound, no gain) |
| 70B staging | 10 CPU kernels on 1 account (≤ 4 at a time), 15.4 GB each in ~4 min, ~20 min total, 0 GPU h. Re-sharding verified bit-exact against the original shards on Qwen2.5-3B (98/98 tensors) |
| 70B mount | one kernel mounts all 10 parts: 141.2 GB, 141 files, 80/80 layers + top, **sha256 all equal**. CPU-machine sequential read 0.15 GB/s (1 thread), 0.31 GB/s (8 threads, with hashing) |
| RTX weight-loading test | lost to a probe bug (A41); measured instead in the 70B truncated dry run, which needs RTX anyway |
| Theory T2–T4 (CPU, stored jobs) | see `analysis/THEORY_V14_EXPLORATORY.md`: T2 holds (max relative duality gap 1.9e-6 over 146 jobs). T3: the continuous closed form does **not** predict gains (ρ = 0.07); the discrete proxy ratio does (ρ = 0.60, p = 5e-5), so it becomes the pre-registered predictor, tested out of sample. T4: rotation keeps the dispersion of log f across rows, and increases that of log c |

**Decision:**
- 70B is feasible: RAM ≥ 160 GB, mount OK.
- Weights are copied once from gcsfuse to local disk (or read per layer into RAM), then streamed. The plan does not count on the full model fitting in RAM next to the caches (141 + ~20 GB, too tight).
- Concurrency is adopted for 3B/8B jobs (2–3 per session).
- Quota until the 12/12 reset: 13 RTX accounts with 1.9–8.3 h each (≈ 62 h).

## Rev. 3 — time to result (wall clock), with no loss of accuracy or evidence (09/12)

After Phase 0, GPU hours are no longer the bottleneck: ≈ 62 RTX h are free before the 12/12 reset, and the plan needs ≈ 22–24. Wall time is the bottleneck. Rev. 2 needed:
- ~1 day of code;
- 1.5–2 days of runs, because L70-G was chained before L70-A and L70-R;
- ½ day of analysis;

so 3–4 days in all. Rev. 3 targets **≈ 9–10 h from the go-ahead**. Models, cells, seeds, calibration, eval windows, statistics and hypotheses are unchanged.

**W1. Offload engine instead of a custom streaming engine** (WP2). It saves ~4–5 h of code on the critical path, and leaves much less new code to verify. The Fisher, the passes, PPL and zero-shot run through the existing, already-verified functions.

**W2. All four 70B jobs run in parallel, and bf16 eval gets its own job (L70-B).**
- The long pole becomes the longest single job (≈ 4 h), instead of G followed by A (≈ 8 h).
- Cost: +0.5 GPU h (Fisher computed in each job) and +0.25 GPU h (loading in L70-B).
- The Fisher cross-check covers the full Fisher, offline.

**W3. One combined RTX gate session (~40 min wall), with concurrent processes (S11):**
1. Qwen2.5-3B offload ≡ resident, bit-identical (WP2 gate).
2. 70B full-load dry run (S7.1), with phase timings and the RTX gcsfuse read speed.
3. The kernel v2 bench, if it is ready.

**W4. No new code on the 70B critical path that the result does not need.**
- The V12 zero-shot scorer is kept, so S5 is dropped.
- Shared-context HellaSwag would save ≈ 1 GPU h. It would cost ~1 h of code and one verification run *before* the 70B launch, and the long pole (L70-A, which has no zero-shot) would not shrink.
- Per-choice scoring is also exactly the V12/lm-eval semantics.

**W5. Gates inside the jobs instead of separate gate sessions (2-D block).**
- **S10 fast-search gate.** The reference SliM patterns are already stored in V13 (`alloc_slim.pt` for Qwen2.5-3B s0–s2 and Llama-3-8B s0). Each reuse job first runs the slim pass with the fast search and requires **identical patterns on every matrix**. In the 8B s1/s2 jobs, the reference slim pass runs anyway, and the same comparison is made in-job.
  - On a mismatch, that job's `tier_slim` falls back to the reference search. This is logged; the result is correct, only slower.
  - The gate is now checked in 6 jobs instead of 1, and the separate ≈ 25 min reference run disappears.
- **tier_slim gate.** With all rows forced to tier b, `tier_slim` must equal `slim`. This is shown bit-exact on CPU here, and asserted in every job on layer 0.

**W6. Two coding threads, ordered by the critical path.**
- Main session: offload engine → `tier_slim` → T1 hook (S6) → `analyze_v14.py`.
- Background agent: kernel v2, with Triton-interpreter tests here. Each bench session covers every candidate tile config and the E2E graph, and L4 and RTX run in parallel, so one bench iteration is one round-trip.

**W7. GPU waits are filled with CPU work.**
- Work: `PROTOCOL_V14.md`, `analyze_v14.py` and the `RESULTS_V14` table generator.
- These are tested on stored V13 data, and then on outputs as they arrive.
- Phase 3 shrinks from ½ day to ≈ 1 h.

**W8. 70B staging on all 4 job accounts while code is written.** Started 09/12; CPU kernels; 0 GPU h.

**W9. Account assignment fits the quota with ≥ 30 % margin.**
- The 70B jobs go to the 4 accounts with the most RTX hours: 8.3, 8.2, 6.6 and 6.5 h.
- The 2-D block goes to the other 9 accounts, which have 31.8 h. Qwen ×3 share one session, and the 8B jobs run ×2 per session (S11).
- The kernel bench runs on an account that has L4 quota.

**W10. Not done, because it would cost accuracy or evidence:**
- fewer eval windows, a smaller calibration set, or fewer seeds;
- skipping VAL-70B, the anchors or the offload gate;
- a Fisher on a subset of samples;
- a different zero-shot scorer.

**Critical path (h from the go-ahead; no job failures assumed; the coding estimates are the main uncertainty, ±50 %):**

| t | main session | background agent | GPU |
|---|---|---|---|
| 0–3 | offload engine; CPU tests on tiny random Llamas with 70B GQA ratios; 70B job configs | kernel v2 + interpreter tests | — (staging done, W8) |
| 3–3.7 | `PROTOCOL_V14` draft; start `tier_slim` | kernel v2 | gate session W3 (1 RTX account) |
| ≈ 3.7 | lock `PROTOCOL_V14`, release v14, launch L70-B/G/A/R | | 70B ×4 (≈ 4 h) |
| 3.7–6.5 | `tier_slim` + in-job gates (CPU bit-exact), T1 hook, `analyze_v14` | kernel bench L4 + RTX (1 round-trip, +1 if a fix is needed) | 70B running |
| ≈ 6.5 | launch the 2-D block (6 jobs, S3/S11/S13) | | ≈ 2 h |
| ≈ 7.7–8.7 | 70B results → analysis | | |
| ≈ 8.5–9.5 | 2-D results → `RESULTS_V14.md` | | |

A failed 70B job adds ≈ 4 h. A failed 2-D job adds ≈ 2 h.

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
- Re-sharded per layer into 10 private CPU-kernel outputs of ~15.4 GB (`reshard_kernel.py`, Phase 0): `layers/L###.safetensors` plus `top.safetensors`, a manifest with sha256 per file. Staged on the 4 accounts that run 70B jobs.

**Why the current code cannot run it.** `load_model` puts the whole model on the GPU; 141 GB > 96 GB.

**Offload engine (rev. 3; replaces the custom streaming engine of rev. 2).** Every existing code path (Fisher, GPTQ/AWQ/rot pass, PPL, zero-shot) runs unchanged; only weight placement changes.
- **Load.** The per-layer files are copied from `/kaggle/input` (gcsfuse) to local disk (`/`, 2.5 TB) with sequential multi-threaded reads (S1), and verified against the manifest sha256. A generated `model.safetensors.index.json` lets `from_pretrained` read them.
- **Placement.** Embedding, final norm, LM head and the first N decoder layers stay on the GPU. N is computed at runtime from free memory after a fixed working reserve (≈ 38 of 80 layers). The other layers live in pinned host RAM (≈ 72 GB, which leaves room for the caches; the Phase-0 decision ruled out holding all 141 GB in RAM).
- **Streaming.** A forward pre-hook on each offloaded layer installs GPU copies of its parameters, and a post-hook puts the host tensors back. The Parameter *objects* are replaced, not `.data`, so autograd keeps the GPU copy alive until that layer's backward. The next layer is prefetched on a side stream. At ≥ 16 k tokens per pass the copy (1.7 GB per layer at 53 GB/s, 32 ms) hides under compute (≈ 0.2 s per layer).
- **Fisher.** Layer-level `torch.utils.checkpoint` (non-reentrant). The recompute in backward triggers the same hooks. Recomputation is deterministic, so the numbers do not change.
- **Per-layer drivers.** A `resident(layer)` context in `sequential_quantize`, `collect_fp_layer_stats`, `awq_transform` and `slim_sequential`. It is a no-op when the model fits, so 3B/8B jobs stay bit-identical to V13 (re-checked by the anchors).
- **Restore between variants.** Weights are reloaded from the local-disk copy (~1 min), instead of a 141 GB snapshot.
- **Batching (70B only, fixed in the protocol).** PPL with bs = 16 windows; zero-shot with `tok_budget` = 262 144. All 70B configurations use the same batching, so the paired comparisons are unaffected. The Fisher keeps the per-sample loop.
- **Zero-shot.** The V12 scorer (`zs_loglik`, per-choice, lm-eval semantics) unchanged. The shared-context HellaSwag of S5 is **dropped**: see W4.
- **Equivalence gate (before any 70B job).** On Qwen2.5-3B with offload forced on (N = 18 of 36 layers on the GPU), the following must be **bit-identical** to resident: Fisher, D-R curves, allocation, per-window NLL of gptq and tier at W3g128. Placement does not change any operation, so anything less than bit-identity is a bug.
- **Code-time saving.** ~250 lines instead of a new layered backprop, a streaming eval pipeline and a new HellaSwag scorer: ~2–3 h of coding instead of ~6–8 h, and less new code to verify.

**Phase 0 (done 09/12).** See "Phase 0 results": RAM 177 GB, local disk 2.5 TB, H2D 53 GB/s; 10-part mount and sha256 verified. The RTX read speed from gcsfuse is measured in the dry run (W3).

**Jobs (seed 0; W3g128; C4 calibration 128 × 2048; WikiText2 + C4 PPL at 2048; `fisher_det`; RTX only).** Phase times are scaled from the 13B logs (×5.4 compute). Zero-shot (V12 per-choice scorer) is ≈ 55 min per configuration. **All 4 jobs start together** after the gate session, on the 4 staged accounts (rev. 3, W2; S12's chaining is dropped).

| job | content | est. compute + load |
|---|---|---|
| L70-B | bf16 PPL + bf16 zero-shot (split out of L70-G: W2) | ≈ 1.1 h |
| L70-G | pass 1 (GPTQ base) + Fisher; gptq (act) and tier, each with PPL + zero-shot | ≈ 4.0 h |
| L70-A | AWQ search (≈ 1.5 h); pass 1 (AWQ-GPTQ and AWQ-RTN curves) + Fisher; awq_rtn, tier_rtnq, gptq (awq), tier (awq) | ≈ 4.0 h |
| L70-R | pass 1 (rot) + Fisher; gptq (rot), tier (rot) | ≈ 2.3 h |

Load ≈ 0.2 h per job, assumed: the RTX read speed is fixed by the dry run. Each job must fit within 60 % of its account's remaining hours and within the 12 h session limit; the dry-run timings are checked against this before launch.

Each job computes its own Fisher (+15 min each for A and R). The S12 cross-check becomes stronger, not weaker: the analysis compares the full Fisher of G, A and R offline (AWQ: f_A = s² f_G per row; rot: equal on q/k/v/gate/up), instead of a 16-sample probe.

**H-70B (primary).** 4 paired comparisons, Holm:
- tier vs GPTQ (act-order; S4);
- tier_rtnq vs awq_rtn;
- tier(awq) vs gptq(awq);
- tier(rot) vs gptq(rot).

HOLDS if ≥ 3 significant wins and 0 significant losses.

**H-70B-ZS (secondary).**
- Mean accuracy over 6 tasks: tier vs GPTQ.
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
Superseded by the rev. 3 critical path above.
- Phase 0: done, ≈ 0.4 GPU h.
- Phases 1–3: ≈ 9–10 h of wall time from the go-ahead.
- GPU: ≈ 22–24 GPU h. Compared with rev. 2: +1 for W4, +0.75 for W2, −0.4 for W5.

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
