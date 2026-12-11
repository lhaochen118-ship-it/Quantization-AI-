# V17.5 CKVC: Literature Review (prior-art audit)

Audit date: 2026-12-11. Scope: papers named in the V17.5 plan plus arXiv API searches.
Method: every listed paper was fetched as the arXiv abs page **and** the full text (arXiv HTML; PMLR PDF for
Zweiger et al.). Quotes are short and carry the section they come from. Anything not read in full text is
marked **UNVERIFIED**.

## 0. ID resolution check

| # | Planned ID | Resolves to the named paper? | Notes |
|---|---|---|---|
| 1 | PMLR v306 zweiger26a | Yes: "Fast KV Compaction via Attention Matching", Zweiger, Fu, Guo, Kim (MIT), ICML 2026 | Full PDF read. Code: github.com/adamzweiger/compaction |
| 2 | arXiv 2610.25933 | Yes: "The KV-Surgeon: Compensation-Aware Offline KV-Cache Compaction", Wagner, Roux, Zimmer, Pokutta, 19 Oct 2026 | Full HTML read. Venue not stated (UNVERIFIED) |
| 3 | arXiv 2605.03562 | Yes: "HeadQ" (sole author J. L. Ruiz Williams). **v3 is WITHDRAWN**: "Withdrawn by the author because ethical concerns were identified after posting" | Content below comes from **v2** HTML (retitled "...a Prototype KV Quantizer-Corrector Codec"). Citing a withdrawn paper is risky |
| 4 | arXiv 2608.02691 | Yes: "Output-Aware Rotation for INT2 KV-Cache Quantization" (OptR), Yun et al., v4 23 Sep 2026 | Full HTML read |
| 5 | arXiv 2608.14191 | Yes: "KV Cache Compression Through the Lens of Transform Coding" (AATC), Laus, Verdun, Wang, Calmon, Krahmer | Full HTML read |
| 6 | arXiv 2605.20868 | Yes: "Runtime-Certified Bounded-Error Quantized Attention", D. Calver | Full HTML read |
| 7 | arXiv 2612.03029 | Yes: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error", Shah, Kukkala | Full HTML read (about 9.8k lines; main text and appendix headings read) |
| 8 | arXiv 2608.00902 | Yes: "Practical Online KV Cache Compaction for LLM Agents: An Empirical Study", Liu et al. | Full HTML read |
| 9 | arXiv 2610.19605 | Yes: "PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization...", Song, Yoo (EMNLP 2026) | Full HTML read |
| 10 | 2402.02750 / 2401.18079 | Yes: KIVI / KVQuant | Abstracts read; other details from well-known prior knowledge (marked) |

All 10 IDs resolve to the named papers. The only anomaly is the HeadQ withdrawal.

Notation used throughout (CKVC's): for proxy query rows Q, A = softmax(Q Kᵀ), B = softmax(Q K̂ᵀ),
R = (A − B)V, ΔV = V̂ − V. Exact identity: output error = B ΔV − R (restricted to tile T: B_T ΔV_T − R).

---

## 1. Fast KV Compaction via Attention Matching (Zweiger et al., ICML 2026)

- **Problem.** One-shot compaction of T context tokens into t < T latent KV entries (C_k, β, C_v) per KV head,
  so that attention behaviour is preserved when arbitrary later tokens are appended (§2).
- **Objective.** For reference queries q: match the local output, softmax(qC_kᵀ+β)C_v ≈ softmax(qKᵀ)V (Eq. 1),
  and the mass, Σ_j exp(qK_jᵀ) ≈ Σ_j exp(q(C_k)_jᵀ + β_j) (Eq. 2).
- **What is optimised.** (i) C_k = subset of original keys (highest-attention or OMP, §3.3); (ii) β by NNLS on
  mass; (iii) **values in closed form**: "With C_k and β fixed, we can solve for C_v with ordinary least
  squares" (§3.2), C_v* = argmin ||X C_v − Y||²_F = (XᵀX)⁻¹XᵀY, where X rows = softmax(q_i C_kᵀ + β),
  Y rows = softmax(q_i Kᵀ)V (Eqs. 3-4). Continuous real values, no grid.
- **Relevance to CKVC (critical).** Set t = T, C_k = K̂ (quantized keys), β = 0. Then X = B, Y = AV, and with
  C_v = V + ΔV, ||X C_v − Y||² = ||BΔV − R||². **AM's value-fit objective is exactly CKVC's objective**; AM
  solves it continuously and for a different perturbation (key subset/bias instead of key quantization).
- **Queries used.** Reference queries Q_ref from repeat-prefill, context-prefill, self-study (model-generated
  chats about the context), random vectors as a weak control (§3.1). Up to 50,000 per KV head (§3.4). "On-policy"
  queries are taken with earlier layers already compacted. These are offline proxies, not the actual future queries.
- **Fixed bit-rate grid?** No. "we do not experiment with quantization in this work" (§4.4). An appendix figure
  legend contains run labels "…lsq_k4int2_on-policy…" with no explanation; whether a quantized variant was run
  is **UNVERIFIED**.
- **Setup.** Qwen3-4B, Llama-3.1-8B, Gemma-3-12B; QuALITY, LongHealth, QASPER, LongBench v2, RULER (App. F.4);
  up to 50-100x compaction; H100/H200.
- **Limitations (reported).** The OMP and self-study variants still take minutes. Cartridges is better at 100x on
  LongHealth. Online compaction is only a preliminary AIME result (App. F.3). Ablation: refitting β and C_v
  "consistently improves performance" over keeping the original values (§4.6).
- **Code.** github.com/adamzweiger/compaction (linked on the PMLR page and in the paper).

## 2. The KV-Surgeon (Wagner, Roux, Zimmer, Pokutta, arXiv 2610.25933)

- **Problem.** Offline compaction: choose a support S (|S| = t), multipliers w > 0 and adapted values V̂ (§3.1).
- **Objective.** L(S,w,V̂) = ||Ô − O||²_F (Eq. 4) with a mass constraint μ = P_S w ≈ 1 (Eq. 5). The quadratic
  surrogate is ||O − P_S U||²_F + γ²||1 − P_S w||² with U = diag(w)V̂ (Eq. 8). The support score is
  F(S) = min_B ||Y − P_S B||² + λ||B||² (Eq. 9).
- **What is optimised.** Greedy OBS-style elimination: saliency s_j = ||B_j||²/G_jj (Eq. 11) and closed-form
  compensating updates of the remaining coefficients (Eq. 12, block form Eq. 14). The method "uses an approach
  developed in the pruning literature (Hassibi & Stork, 1993; Frantar & Alistarh, 2023)" (§3.3). Final refit of w
  (box-constrained) and V̂ (least squares) (Alg. 1, lines 20-22). Continuous values.
- **Queries.** Calibration queries from a repeat pass (cheap) or self-study (§4.1). Repeat-pass loses at most
  1.2 points (§4.4).
- **Fixed grid?** No. Quantization is listed only as "complementary" (§2).
- **Setup.** Qwen3-4B(-Instruct-2507), Llama-3.1-8B-Instruct, Gemma-3-12B, Qwen3-30B-A3B; QuALITY, LongHealth,
  Long Code Arena; 5-100x; 5 seeds. At 50x, +3.0 points mean over AM. Removing only the compensating update
  drops 66.9% to 63.9% (§4.3).
- **Limitations.** Gains are small at 5-10x (§1). The surrogate's unconstrained last column can go negative, so a
  final refit is needed (§3.2; App. I).
- **Code.** github.com/ZIB-IOL/KV-Surgeon (§4).
- **Relevance.** Supplies the OBS/GPTQ "delete and compensate" machinery over a shared Gram matrix PᵀP. CKVC's
  greedy ±1 code search over a shared Gram BᵀB is the integer analogue of this machinery.

## 3. HeadQ (Ruiz Williams, arXiv 2605.03562, v2; v3 withdrawn)

- **Problem.** Measure KV error in "model-visible coordinates": score error modulo shifts for K, readout error for V (§1).
- **Objective / method.** A key-side corrector stores a low-rank residual side code z_j = Q_q(U_hᵀ(k_j − k̂_j^base))
  in a calibration-query PCA basis U_h. Read: ŝ_j = qᵀk̂_j^base/√d + qᵀU_h z̃_j/√d (Eqs. 19-22). The value side
  uses the A²-weighted surrogate (1/d)||Δo||² ≈ Σ_j p_j²||Δv_j||²/d with **fixed (dense) attention** p (Eqs. 12-14),
  used as a "value-side A² allocator" (§5.5).
- **What is optimised.** Extra side bits (rq bits per key per head, §4) plus a value allocation policy. It is not
  value-code selection and does not compensate key error with values.
- **Queries.** "Deployable experiments replace the current query with a fixed per-head query-PCA basis learned
  from calibration queries" (§2). "HeadQ stores no current or future decode query" (§4). Oracle runs with the
  current query are explicitly diagnostic only.
- **Fixed grid?** Base KIVI-like grid, plus side bits (so not the same bytes).
- **Setup.** GPT-2 124M, Pythia-160M, Qwen2/2.5-0.5B, TinyLlama 1.1B, Mistral 7B; WikiText-103; rank 4, 4 side
  bits. Key-only 2-bit: removes "roughly 84-94% of the excess PPL" (§5.5).
- **Limitations.** §8: prototype codec only; the A² surrogate "drops the cross-token remainder"; the static
  query-PCA basis can go "stale" under drift; small models; route-flip regime breaks the local Fisher proxy (§6).
- **Code.** None found (UNVERIFIED). **Withdrawn** in v3.

## 4. OptR: Output-Aware Rotation for INT2 KV (Yun et al., arXiv 2608.02691)

- **Problem.** Rotation-based INT2 KV quantization, fit to post-W_O attention-output error (§1, §3).
- **Objective.** Exact decomposition Δy = (Σ Δp v)W_Oᵀ [key-induced] + (Σ p̃ Δv)W_Oᵀ [value-induced] (Eq. 8).
  Key rotation: L_K = E[KL(p || p^K) + λ_K ||e_K||²/d_model] (Eq. 14). Value rotation:
  L_V = E[||Σ_s p̂_s^K (ṽ_s − v_s) W_Oᵀ||²/d_model] (Eqs. 15-16).
- **Key point for CKVC.** The value stage uses the quantized-key attention p̂^K, but the target is the value error
  alone (≈ ||B ΔV||²). The key-induced residual R is **not** in L_V. The values are fit to be accurate under B,
  not to cancel R.
- **What is optimised.** Per-head orthogonal correction rotations R = R⁰ exp(A − Aᵀ), trained with STE through
  INT2 rounding (Eqs. 11, 17-18), plus attention-equivalent key mean centring (§4.1). Codes stay RTN.
- **Queries.** Offline calibration from BF16 GPQA traces (198 prompts; chunks 3-4 fit, 10/12 held-out selection;
  objective over the final 64 query positions) (App. A, "Calibration details").
- **Fixed grid?** Group-wise affine INT2, group 128, clip 0.96/0.92, 64 sink + 256 recent tokens in BF16,
  2.32 BPE (§5).
- **Setup.** Qwen3-4B-Thinking-2507, Qwen3-8B, Phi4-14B-reasoning-plus; AIME24/25, GPQA-D, MBPP+, LCB v6,
  RULER-NIAH. Example: Qwen3-8B AIME25, QuaRot 17.33 → 66.67, OSCAR 54.67 → 66.00 (BF16 68.00) (§1).
- **Limitations.** No dedicated section. Calibration is tied to one trace source.
- **Code.** HTML footnote links github.com/daniel-eai/Output-Aware-INT2-KV-Cache-Quantization (repository
  contents UNVERIFIED).

## 5. AATC: KV Compression Through the Lens of Transform Coding (Laus et al., arXiv 2608.14191)

- **Problem.** Channel-wise bit allocation for KV via transform coding and reverse water-filling (§V).
- **Objective.** Theorem 1 (§IV-A): D = E||o − ô||² = D_K + D_V + R_rem with
  D_K = Σ_{i,c} a_i² ||v_iW_O − o||² q_c² E[δk_ic²] and D_V = Σ_{i,c} a_i² E[δv_ic²] ||W_{O_c}||²_F.
- **Key assumption.** Assumption 1: errors are "independent between keys and values". Consequence, §IV-B: "the keys
  and values can be quantized independently: D_K and D_V are separate terms, with **no cross-term coupling** key
  and value quantization errors". CKVC deliberately breaks this assumption by making ΔV depend on ΔK, so that the
  cross term 2⟨BΔV, −R⟩ is negative.
- **What is optimised.** Integer bits per transformed channel, b_{ℓ,c} (Eq. 8), with whitening-SVD transforms
  H = XA (Eqs. 6-7). Codes are plain RTN with token-wise scaling.
- **Queries.** Calibration statistics only: w_{ℓ,c}^{(K)} = (1/T) Σ_i ((B^K)ᵀq_i)² over calibration tokens
  (Eq. 8). "attention weights are unavailable at compression time" (App. B).
- **Fixed grid?** Global budget with allocated, non-uniform per-channel bits.
- **Setup.** Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct; LongBench, RULER, GSM8K, MMLU-Pro, MATH-500; ≈5.8x;
  calibration FineWeb + OpenR1-Math (256 × 2048); baselines KIVI, PALU, KVQuant (§VI).
- **Limitations.** §VII: token-independence assumption; no CUDA kernel; two model families.
- **Code.** None found (UNVERIFIED).

## 6. Runtime-Certified Bounded-Error Quantized Attention (Calver, arXiv 2605.20868)

- **Problem.** Tiered KV (INT8 K, INT4 V in VRAM; FP16 originals in host RAM), with per-head, per-step error
  certificates and fallback (Abstract, §3).
- **Objective / bound.** Triangle inequality through the bridge Σ a′_t V_t:
  ||O_quant − O_ref|| ≤ E_key + E_val, where E_key = ||Σ a′V − Σ aV|| and E_val = ||Σ a′(V̂ − V)|| (Eq. 4).
  E_val ≤ Σ_b ρ_b η_b (Cor. 4.2). "Each term has an independent bound ... independent escalation path" (§4.1).
  The bound is additive, so cancellation between the two terms is never used.
- **Grid.** Closed blocks of B = 16 tokens, per-block per-channel INT8 keys (scales "computed once when the block is
  filled and never updated thereafter", §2.3); INT4 values per group g = 16. This is the same closed-tile,
  fixed-scale protocol as CKVC.
- **What is optimised.** Nothing about the codes (RTN). Runtime precision selection (promote top-mass blocks to FP16
  keys, §3.3) and a 4-rung fallback ladder (§3.4), using the **actual current query** at decode.
- **Guard.** Yes, the strongest guard in the set (ranking-consistency check, dense recomputation). It costs
  Tier-2 RAM equal to the full dense KV size (§11).
- **Setup.** LLaMA 3.1-8B (INT8 weights); PG-19, NIAH, RULER; up to 128K; RTX PRO 6000. Latency is 2.7-4.8x
  dense (§11).
- **Limitations.** §11: local certificate only; Tier-2 RAM cost; a g = 16 → 32 value cliff (+26.4 ΔPPL); kernel-path variance.
- **Code.** github.com/DeanoC/certified-quantized-attention (MIT; Zenodo DOI) (Artifact Availability).

## 7. Local Affine Quantization for KV Caches (Shah, Kukkala, arXiv 2612.03029)

- **Problem.** Empirical: why 4-bit keys fail on some models. Persistent channel offsets (often the rotated
  key-projection bias) consume shared ranges. "Rare rounding-code changes account for substantial temporal-error
  energy" (Abstract).
- **Method.** Subtract and restore known offsets (bias, or a positional trajectory) before quantization (§4).
  Complete-grid output-substitution interventions (§3.2, §5). Token versus channel grouping comparison (§7.2).
- **What is optimised.** Nothing per code. The paper compares representations.
- **Queries.** Calibration PG19 books only select coordinates (§3.3). There is no query-conditioned fitting.
- **Grid / streaming.** Native FP16 prefix of 128, then "sealed" reconstructions: "The closing query reads native
  keys; later queries read the sealed reconstruction" (§7.2). This is a closed-tile protocol like CKVC.
- **Setup.** Survey of 8 models; controlled Qwen2.5-1.5B, StableLM-2-1.6B, Qwen3-1.7B, Qwen2.5-7B; PG19,
  WikiText-103; K4/K2, V4/V2.
- **Relevant warning.** "Local reconstruction error and attention divergence can improve while prediction loss
  worsens" (Abstract). Also (§1): "neither key MSE nor local attention divergence determines the direction of a
  loss change".
- **Limitations.** §9: conditional effects only, small panels, not equal-cost reproductions of baselines.
- **Code.** None found (UNVERIFIED).

## 8. Practical Online KV Cache Compaction for LLM Agents (Liu et al., arXiv 2608.00902)

- **Problem.** Online compaction of completed agent turns before their future relevance is known (§3.2). Compacted
  turns are "frozen and ... not re-optimized".
- **Objective.** TE: RMS-attention top-m (Eqs. 2-4). AM: mass NNLS on β (Eq. 5), then
  min_{V_C} ||softmax(QK_Cᵀ + β)V_C − softmax(QKᵀ)V||²_F (Eq. 7). This is the same value-refit objective as #1.
- **Queries.** Current-turn proxies (boundary-token queries; repeat-prefill) versus future-turn proxies (delay k
  turns and use the real later queries) (§3.2).
- **Key findings for CKVC.** "immediate compaction often degrades task performance, whereas delaying compaction to use
  queries from the agent's own subsequent generation consistently recovers much of the gap" (§1). And: "AM's
  additional optimization is not automatically beneficial under online constraints ... AM's richer optimization
  provides limited benefit when the available proxy queries imperfectly represent how the cache will later be
  used" (§4.3 Takeaways). AM is not run with single boundary queries because "a single boundary query provides a
  poorly constrained optimization target" (§4.2).
- **Fixed grid?** No (BF16 compaction). **Setup.** Qwen3.5-4B/27B, Gemma-4-E4B/31B; BrowseComp-Plus, WideSearch;
  ratio 0.1-0.4; delays 1/3/5.
- **Limitations.** Search-agent workloads only; cheap proxies only; fixed ratios and delays (Limitations).
- **Code.** None linked (UNVERIFIED).

## 9. PN-Mix (Song, Yoo, EMNLP 2026, arXiv 2610.19605)

- **Problem.** Mixed-precision key cache. Choose which RoPE channel pairs get high bits.
- **Objective / score.** Logit decomposition Q̃K̃ᵀ = Σ_i ||q_i|| ||k_i|| cos φ_i (§4.2). Score
  σ_{h,i} = mean over GQA heads of E_t||q pair|| · E_t||k pair||, computed **once from prefill** (Eq. 6, §5.1).
- **What is optimised.** Bit allocation (b_H = 3, b_L = 1 by pair; 1-bit midpoint correction, Eq. 7). Values
  per-token at b_V. No compensation.
- **Queries.** Prefill queries are a causal proxy. Evidence of transfer: prefill-based selection gives KL "close to its
  full-sequence counterpart" and the highest Jaccard overlap with decode-time salient pairs, which "does not
  systematically decrease as decoding progresses" (§4.3; App. C, L).
- **Setup.** Llama-3.1-8B-Instruct, Qwen3-8B/32B, Qwen2.5-14B-Instruct, R1-distills; GSM8K, MATH-Algebra,
  HumanEval, GPQA-D, AIME24/25; 2.26 bits average; residual buffer N = 128, 32 sinks.
- **Limitations.** RoPE-specific; Triton-only efficiency numbers.
- **Code.** Not stated (the only GitHub link is the Kitty baseline) (UNVERIFIED).

## 10. KIVI and KVQuant (brief)

- **KIVI (2402.02750).** Abstract: "the key cache should be quantized per-channel ... the value cache should be
  quantized per-token"; tuning-free 2-bit. From prior knowledge (not re-read): asymmetric min-max affine grids,
  group size 32/64/128, full-precision residual of R recent tokens that is flushed in groups. RTN codes, no
  query-conditioned objective. Code: github.com/jy-yuan/KIVI. CKVC's grid is KIVI's.
- **KVQuant (2401.18079).** Abstract: per-channel and **pre-RoPE** key quantization, "sensitivity-weighted non-uniform
  datatypes" per layer, per-vector dense-and-sparse outliers, < 0.1 PPL at 3 bits. From prior knowledge: the
  sensitivity weights are Fisher-information based (offline calibration); codes are nearest-level. There is no V
  compensation of K error. Code: github.com/SqueezeAILab/KVQuant.

---

## 11. arXiv search results (2025-2026)

Queries run through export.arxiv.org/api/query (all:/abs: combinations of: value compensation + key quantization
error + KV cache; joint key value quantization + attention output; GPTQ + KV cache; rounding + KV cache +
attention; query-aware + KV quantization; calibration + future queries; attention-aware KV quantization; adaptive
rounding + KV; error compensation / error feedback + KV cache; KV + least squares + quantization; KV + compaction
+ quantization; attention matching + quantization). The hits relevant to CKVC (abstracts read for all; full text
where marked):

| Paper | What it does | Relation to CKVC |
|---|---|---|
| **SQuat** (2503.24358, full text read) | Key codes chosen element by element on the fixed affine grid. After each element is rounded, the remaining elements are updated so the key residual is ⟂ to a **prompt-derived query subspace** Q̂ (SVD of prompt queries): min ||k̂_t − k̂_{t−1}||² + λ||Q̂(k̂_t − k̂_{t−1})||² (Prop. 1, §3.3). "no additional calibration dataset" | **Closest code-level prior art**: legal-grid code selection, causal proxy queries (prompt), same bytes, streaming residual buffer. It acts on **keys only**, makes the logit error linearly small, and quantizes values per token for minimum error (§3.1: "we quantize value tensors on a per-token basis to minimize their approximation errors"). It does not compensate K error with V. Code: github.com/Red-Hat-AI-Innovation-Team/SQuat |
| **Argus** (2611.10511, §3.2 read) | Offline joint calibration of K/V **codebooks**, centre and scales against post-W_O attention output. It notes the cross term: "the quantized keys also determine how strongly each value error contributes ... We therefore fit the key and value codebooks against the same projected-output objective". Trial steps are accepted only if "output errors on separate selection windows meet the non-degradation tolerances"; FP16 anchors are extra | Joint K/V output-aware, but at **codec-parameter** level, offline, global. Runtime codes are nearest-codeword. Extra anchors, so not the same bytes |
| **CATR** (2612.04275, PDF read) | Reassigns which tokens share a key scale block, scored by attention-output error after a Jensen logit-bias correction, using **prefill queries**. "leaves the quantization bitwidth and KV cache storage unchanged"; "Values are packed in arrival order with fixed quantization grids" | Same bytes, causal proxies, output-aware. It optimizes key block membership; **values fixed** |
| Tuncer et al., "Quantized Keys Steal Attention" (2605.26266, abstract only) | Analytic per-score Jensen-bias correction from step sizes and query norm; "no additional memory is needed" | A zero-byte competitor for the **systematic** part of R (mass inflation). Must be a baseline. Details UNVERIFIED |
| **KVLinC** (2510.05373, §3.2 read) | Trained linear-attention "correction adapters" that "compensate for distortions in the attention distribution caused by quantized keys"; constant-size extra states S_n, P_n | Compensates K error, but through **trained extra modules and state**, not V codes |
| QuantWM (2609.26425, §4.2 read) | PSAC stores a low-rank projection of the key error onto a historical-query subspace and corrects logits | Key-side, extra bytes (like HeadQ) |
| OSCAR (2605.17757, abstract) | Offline attention-aware covariance rotations for INT2 | OptR's base; no compensation |
| NOVA-KV (2608.04074, abstract) | Optimal non-orthogonal transforms for attention-product distortion, VQ | Transform design, not code selection |
| ReadKV (2610.11245, abstract) | Progressive codes; query-dependent read allocation at decode | Uses the true query at read time |
| KVSculpt (2603.27819, abstract) | Compaction: keys by L-BFGS, values by least squares ("Select+Fit" baseline) | Another continuous V-refit |
| Folding biases (2610.36520, abstract) | Folds AM's β into keys | AM engineering |
| WitCert (2607.28699, abstract) | Runtime TV-bound meter and gating for KV quantization | Guard prior art (runtime) |
| AWVP (2604.11501), MixKVQ (2512.19206), KV-COBRA (2609.24298), RoLaQ (2610.20686) | Value projection with fixed attention; query-aware mixed precision; bit-rank allocation; MLA rotation/range calibration | No V-code compensation |

**Result of the search.** No paper was found that chooses **legal-grid Value integer codes** (fixed scales and
zeros) to cancel the **Key-quantization-induced** output residual R = (A − B)V using causal proxy queries. The
nearest pieces exist separately:
(a) the same least-squares objective solved over continuous values (AM, KV-Surgeon, KVSculpt, online AM);
(b) GPTQ/OBS-style legal-code selection with prompt-query geometry on keys only (SQuat);
(c) joint K/V output-aware calibration at codec-parameter level (Argus; OptR in sequential form);
(d) zero-byte or causal-proxy key-side fixes (Jensen correction, CATR).
arXiv coverage only. OpenReview, ACL Anthology and non-arXiv venues were not searched (UNVERIFIED).
