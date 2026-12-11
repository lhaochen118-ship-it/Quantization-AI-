# WP3 theory — exploratory results on the stored V10–V13 jobs (Phase 0, 09/12, CPU only)

`theory_v14.py` reads the 146 stored jobs that have the stored D-R curves (`dr_curves.pt`), the tier allocation, and
the budget. Output: `theory_v14_out.json`.

These numbers come from data that already shaped the method, so they are **exploratory**. The locked V14 protocol tests the surviving predictions **out of sample**, on the new V14 jobs: Llama-3-8B seeds 1–2, Llama-3-70B, and the 2-D cells.

## T2 — the allocator is certifiably optimal for its objective: HOLDS
- In each of the 146 jobs we compute the Lagrangian dual lower bound max_λ Σ_i min_k (D_ik + λC_ik) − λB. This is a bound for *any* row-wise {2,3,4} allocation with the same ledger.
- Our allocation is within **1.9e-6 (max) / 4.6e-7 (median)** of that bound, relative.
- All 146 allocations are feasible.
- Recomputed objective vs the value stored by the job: max difference 9e-16.
- Consequence: on the proxy, at most ~2 ppm can be gained by any other row allocation. Any remaining sub-optimality comes from the proxy, not from the optimizer.

## T3 — does the proxy predict the measured gain?
| predictor | n jobs | Spearman ρ vs measured ΔNLL (tier − GPTQ, wt2) | permutation p |
|---|---|---|---|
| closed-form high-rate log(AM/GM) of w_r = f_r c_r (continuous water-filling) | 106 | 0.065 | 0.51 |
| discrete proxy ratio Σ f E(tier) / Σ f E(uniform) (only cells with g = tier group) | 43 | **0.598** | 5e-5 |

- The continuous closed form does **not** rank the measured gains: its mean log(AM/GM) is ~1.4–1.5 at every bit width, while the mean ΔNLL is −0.71 (W2), −0.10 (W3), and +0.002 (W4).
- The clipped discrete allocation (the actual proxy) does rank them.
- Conclusion for the paper: the gain is governed by the *clipped* {2,3,4} allocation, not by log-dispersion alone.
- The V14 protocol therefore pre-registers the discrete proxy ratio as the predictor, tested on the new jobs.

## T4 — what rotation and AWQ change (same model, cell, seed; base → rot/awq)
| | sd log f (output Fisher across rows) | sd log c (per-row error constant) |
|---|---|---|
| rotation | unchanged: 4.365→4.366 (Qwen2.5-3B), 2.263→2.263 (Llama-2-13B), 2.553→2.548 (Llama-3-8B) | up: 1.33→1.68 (Qwen), 1.77→1.93 (L2-13B), 1.89→1.92 (L3-8B) |
| AWQ | up: 4.37→4.7–4.9 (Qwen), 2.55→2.7–2.9 (L3-8B), because v/up rows are rescaled by s² | ±5 % |

- The f-dispersion that tier exploits survives both transformations. This is the mechanistic reason the gain persists on top of AWQ and rotation (H-ORTH in V13).
- Rotation is an exact reparametrisation, so f is unchanged by construction. The measurement confirms the implementation.
