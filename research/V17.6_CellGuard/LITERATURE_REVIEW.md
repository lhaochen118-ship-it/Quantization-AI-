# V17.6 CellGuard — LITERATURE_REVIEW (gate G1, prior-art audit)

Audit date: 2026-12-11. Auditor: sub-agent (read-only audit; no experiments run).
Method audited: function-preserving per-channel gauge `D=diag(d)` folded into SwiGLU `up_proj` rows and `down_proj`
columns (gate untouched), `Y = XWᵀ = (XD)(WD⁻¹)ᵀ`, **fixed** quantizer scales (static per-tensor `s_a`, per-row `s_w,o`),
symmetric INT4/INT3. Coordinate loss in `d_j` is piecewise constant between breakpoints `d=(k+½)s_a/|X_ij|` and
`d=|W_oj|/((k+½)s_w,o)`. Variants: CellSweep (exact coordinate sweep over cells), dense grid, PopCell (population /
conditional-moment objective), CellMargin (cell-margin stability), ScenarioCell (minimax / CVaR over calibration domains).

## 0. Verification legend and access log

- **[F]** full text read (arXiv HTML or PMLR PDF, converted to text and searched/read section by section).
- **[A]** abstract only (arXiv API). **[X]** not accessible. **UNVERIFIED** = claim not checked against the source text.
- Quotes are short phrases copied from the text; section/equation numbers refer to the version fetched (arXiv vN noted).

| # | Planned ID | Resolves to | Access |
|---|---|---|---|
| 1 | arXiv 2606.10890 | "Optimal Post-Training Quantization Scales and Where to Find Them" (v2, 16 Oct 2026; AMD). Method is named **PiSO** in the text — ID correct | [F] |
| 2 | HAL hal-04124171 | **NOT ACCESSED.** `hal.science` is blocked by this session's network policy (proxy: HTTP 403, host not allowed). Per proxy policy I did not search for the same document on another host. Title, authors and content are **UNVERIFIED** | [X] |
| 3 | PMLR v202 xiao23c | SmoothQuant (ICML 2023); abstract page + PMLR PDF | [F] |
| 4 | arXiv 2306.00978 | AWQ — ID correct | [F] |
| 5 | arXiv 2308.13137 | OmniQuant — ID correct | [F] |
| 6 | arXiv 2403.12544 | AffineQuant — ID correct | [F] |
| 7 | arXiv 2410.09426 | FlatQuant — ID correct (PMLR v267 page not fetched separately) | [F] |
| 8 | arXiv 2405.16406 | SpinQuant — ID correct | [F] |
| 9 | arXiv 2606.09927 | "Trainable Smooth-Rotation Transforms with Learned Channel Scales for LLM Quantization" (Czakó et al., v1 Jun 2026) — ID correct; short paper | [F] |
| 10 | arXiv 2609.21450 | "Understanding LLM Quantization through Activation-Guided Compensation and Orthogonal Residuals" (Narita & Sato, v1 Sep 2026) — ID correct | [F] |
| 11 | arXiv 2410.05265 | PrefixQuant (v2, Jan 2025) — ID correct | [F] |
| + | arXiv 2304.09145 | Outlier Suppression+ (OS+), added: closest prior for joint W&A output-MSE scale search | [F, method + setup] |
| + | arXiv 2610.11226 | DRQ, "When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement…" (found by search) | [F] |
| + | arXiv 2602.05902 | CoreQ (v3) — population-risk shrinkage vs calibration overfitting (found by search) | [F, §3.1 + App. A.3] |
| + | arXiv 2612.04850 | CHALICE (FP4 code+scale sweep; uses the word "GaugeSweep") (found by search) | [F, skimmed] |
| + | several | Search hits listed in §4 | [A] |

## 1. Closest algorithmic prior: PiSO (arXiv 2606.10890) [F]

- **Setting.** Weight-only PTQ, scale selection for RTN; channel-wise and group-wise; INT2/3/4 plus E2M1 grid (App. E,
  Table 9). §4: "We focus on weight-only quantization". Activation quantization is explicitly future work (§5:
  "extend PiSO … to asymmetric and weight-activation quantization").
- **Objective.** §3, Eq. (3): `E(s)=‖XW − X̃ Q(W;s)‖_F²`, `Q(W;s)=s·⌊W/s⌉_G`. Separable over output channels (Eq. 4).
  For a fixed assignment `q`, `E(s)` is quadratic with `s*(q)=α(q)/β(q)`, `α=qᵀGw`, `β=qᵀHq`, `H=X̃ᵀX̃`, `G=X̃ᵀX`
  (Eqs. 6–7). Supports cross-activation (Qronos-style), self-activation (GPTQ-style) and data-free (`X=X̃=I`, equals
  OptQuant of Idelbayev et al. 2021).
- **Search space / optimiser.** One scalar `s>0` per output channel (or per group). "Key insight": `q(w;s)` is piecewise
  constant in `s`; breakpoints `t_{i,ℓ}=2w_i/(g_ℓ+g_{ℓ+1})` (Eq. 8), at most `D(|G|−1)` per channel; each crossing
  changes exactly one entry of `q`. Sorted sweep with incremental updates of `α, β, h=Hq` (Eq. 9), cost `O(D²|G|)` per
  channel (`O(D|G|)` with diagonal H). Returns the global infimum per channel "to arbitrary accuracy" (Prop. C.11:
  when the minimiser is not admissible, a scale "can approach it").
- **Group-wise.** Joint problem needs `O((G|G|)^K)` subproblems; uses independent (Eq. 11) or sequential (Eq. 12) objectives.
- **Integration.** Decoupled, layer-wise interleaved, group-wise interleaved with GPTQ/Qronos (§3.3). Notes joint
  scale+assignment is NP-hard (Remark C.3).
- **Calibration / held-out.** 512×2048 WikiText2 train sequences; eval WikiText2 validation + zero-shot. §4 "Calibration
  size sensitivity": 1–512 sequences, calibrating on WikiText2, C4 or FineWeb, "always evaluating on WikiText2";
  "four sequences were enough to reach near-asymptotic perplexity". No study of a calibration–generalisation gap of the
  optimum itself, no tail/shift objective. The paper attributes overfitting risk to gradient-based rounding (§2:
  "risk overfitting to the calibration set").
- **Headline.** Table 2, 3-bit channel-wise Llama-3 8B: RTN+absmax 1e3 PPL → RTN+PiSO 8.99 (GPTQ+absmax 9.23);
  Table 1, 2-bit: Qronos⊙PiSO cuts Qronos+absmax PPL "by 3–7×" on Llama.
- **Limitations (own §5).** Unconstrained BF16 scales; MX/NVFP4 restricted scales, asymmetric and W–A quantization left open.
- **Code.** No repository link found in the fetched text — UNVERIFIED.

## 2. Closest theory: HAL hal-04124171 ("optimal rank-one quantization / breakpoint search over reciprocal factors") [X]

Not accessed (network block, see §0). Everything below is **UNVERIFIED**:
- The planning document describes it as optimal quantization of a rank-one product with breakpoint search over
  reciprocal factors `(λ, 1/λ)`. If true, it is the exact 1-D subproblem of CellSweep: for one channel `j` the
  contribution `(X_{:,j} d_j)(W_{:,j}/d_j)ᵀ` is rank-one and `d_j ↔ 1/d_j` is a reciprocal gauge (MATHEMATICAL_INSIGHTS
  MI-176-0 writes the coordinate loss as `‖R_j‖² − 2u(d)ᵀR_j v(d) + ‖u‖²‖v‖²`).
- Background recollection (not checked): a 2023 HAL preprint by R. Gribonval, T. Mary and E. Riccietti on optimal
  quantization of rank-one matrices (floating-point, butterfly factorisations) may be this item. Do not cite until the
  record is opened. **Action:** ask the owner to allow `hal.science`, or supply the PDF.

## 3. Equivalent-transform / smoothing literature

### 3.1 SmoothQuant (ICML 2023, PMLR 202:38087) [F]
- **Setting.** W8A8 for all linear layers + BMMs; OPT, BLOOM, GLM-130B, MT-NLG 530B, LLaMA.
- **Objective/rule.** Not optimised: closed-form `s_j = max(|X_j|)^α / max(|W_j|)^{1−α}` (§4, Eq. 4), `X̂=X diag(s)⁻¹`.
  `α` chosen "by running a quick grid search on a subset of the Pile validation set" (α=0.5 OPT/BLOOM, 0.75 GLM-130B).
- **Granularity.** O1: per-token dynamic; O2: per-tensor dynamic; O3: **per-tensor static** activations; per-tensor weights (Table 2).
- **Calibration / shift.** 512 random Pile sentences, same model for all downstream tasks. §5.2 BLOOM-176B: O3 (static) loses
  0.8% avg accuracy, "which we attribute to the discrepancy between the statically collected statistics and the real
  evaluation samples' activation statistics" — the only explicit statement of a static calibration gap among the core papers.
- **Headline.** OPT-175B W8A8 matches FP16; up to 1.56× speed-up and 2× memory saving (abstract).
- **Limitations.** Heuristic, no objective; INT8 only in the main paper. **Code.** github.com/mit-han-lab/smoothquant.

### 3.2 Outlier Suppression+ (arXiv 2304.09145) [F, §4.2]
- **Objective.** §4.2.2 Eq. (6): `min_s E‖Q((X−z)⊘s) Q(W⊙s)ᵀ + b̃ − (XWᵀ+b)‖_F²` — *joint* W&A output MSE over a diagonal
  scaling, i.e. the same objective family as CellSweep (minus the fixed-scale/cell structure).
- **Search.** Reduced to one scalar threshold `t`; `s_j = max(1, max(X_{:,j}−z_j)/t)` (Eq. 8); "simple grid search for t".
- **Granularity / data.** "Standard quantization" = per-tensor activation, per-channel/per-tensor weight (§3); fine-grained
  per-token/per-group also tested. 128 calibration samples (Pile for zero-shot). No held-out/shift analysis seen.
- **Code.** github.com/ModelTC/Outlier_Suppression_Plus.

### 3.3 AWQ (arXiv 2306.00978) [F]
- **Setting.** Weight-only INT3/INT4, group 128.
- **Objective.** §3.2 Eq. (4): `s* = argmin_s ‖Q(W·diag(s))(diag(s)⁻¹·X) − WX‖`; search space Eq. (5): `s = s_X^α`,
  `s_X` = per-channel mean |activation|, `α` by "fast grid search over the interval of [0,1]"; plus weight clipping.
- **Calibration / shift.** Small Pile subset "in order not to overfit to a specific task" (§3.2). §5.3 "Robust to the
  calibration set distributions": PubMed↔Enron cross-calibration raises PPL by only 0.5–0.6 vs 2.3–4.9 for GPTQ
  (OPT-6.7B, INT3-g128). Argues the low-dimensional statistic "thus preventing over-fitting" (§3.2 Advantages).
- **Relevance.** AWQ already makes the PopCell-style argument *qualitatively*: restrict the scale family to population
  statistics to avoid calibration overfitting. **Code.** github.com/mit-han-lab/llm-awq (UNVERIFIED in fetched text).

### 3.4 OmniQuant (arXiv 2308.13137) [F]
- **Objective.** §3.1 Eq. (1): block-wise `argmin_{Θ1,Θ2} ‖F(W,X) − F(Q_w(W;Θ1,Θ2), Q_a(X,Θ2))‖`.
- **LET.** §3.3 Eq. (3): `Y = [(X−δ)⊘s]·[s⊙W] + [B+δW]`; Eq. (4) `Y = Q_a(X̃)Q_w(W̃)+B̃`; s initialised from SmoothQuant,
  δ from OS+; AdamW (lr 1e-2 for LET), 20 epochs (Table A12 caption), STE through rounding.
- **Granularity.** W–A default: per-channel weight, **per-token activation** (§4.1) (dynamic vs static not stated — UNVERIFIED).
- **Calibration / shift.** 128×2048 WikiText2. Appendix "Calibration Data": "This prompts concerns about potential overfitting";
  Table A10 (LLaMA-7B W4A4): WikiText2-calibrated → 11.23 Wiki PPL; C4-calibrated → 12.17; Pile → 12.04. Authors call the
  variance "marginal", but the in-domain advantage (~0.9 PPL at W4A4) is itself a calibration-domain gap.
- **Code.** github.com/OpenGVLab/OmniQuant.

### 3.5 AffineQuant (arXiv 2403.12544) [F]
- **Objective.** §3.1 Eq. (2) `argmin_A ‖XW − XA⁻¹Q(AW)‖_F²`; block version Eq. (4) with translation δ. Gradual mask keeps
  A strictly diagonally dominant (Levy–Desplanques) (§3.2); "as α approaches 0 … becomes equivalent to OmniQuant".
- **Data.** 128×2048 WikiText2 segments; SmoothQuant scales initialise the diagonal. W4A4 LLaMA-7B Wiki PPL 10.28 vs
  OmniQuant 11.26 (main table). No calibration-shift / overfitting study found (text search for "overfit" empty).
  Activation granularity not located in text — UNVERIFIED. **Code.** github.com/bytedance/AffineQuant.

### 3.6 FlatQuant (arXiv 2410.09426; ICML 2025) [F]
- **Objective.** §3.1 Eq. (2) ideal `P* = argmin_P ‖Y − Q(XP)Q(P⁻¹Wᵀ)‖_F²`; practical: Kronecker `P=P1⊗P2`, learnable
  per-channel scaling `diag(c)` and clipping, block-wise MSE Eq. (4); AdamW, 15 epochs, 128×2048 WikiText-2 (§4.1).
- **Granularity.** "per-channel and per-token symmetric quantization for weights and activations" (§4.1); the word
  "static" does not occur.
- **Calibration / shift.** App. C.5 "one reasonable concern is whether FlatQuant might overfit the calibration set":
  WikiText-2/C4/Pile calibration → Wiki PPL 6.98–7.04, C4 11.05–11.13 (Table 17).
- **Headline.** "<1% accuracy drop for W4A4 … LLaMA-3-70B, surpassing SpinQuant by 7.5%". **Code.** github.com/ruikangliu/FlatQuant.

### 3.7 SpinQuant (arXiv 2405.16406) [F]
- **Objective.** §3.2 Eq. (2): `argmin_{R∈M} L_Q(R1,R2 | W,X)`, task loss (cross-entropy) on calibration set, Stiefel
  manifold; Cayley SGD, 100 iterations, 800 WikiText-2 samples (§4.1). Rotations only (no diagonal gauge).
- **Granularity.** Symmetric/asymmetric min-max quantisers (Eq. 1, App. A.4); "token-wise or tensor-wise" activation
  quantization motivated (§2); exact dynamic/static flag — UNVERIFIED.
- **Calibration / shift.** App. A.3 (128 vs 800 samples same result); App. A.5 C4 vs Wiki2 calibration "consistent".
  *Contrary evidence:* PrefixQuant App. E Table 11: "We do not report SpinQuant results because it overfits to WikiText2".
- **Code.** github.com/facebookresearch/SpinQuant.

### 3.8 PrefixQuant (arXiv 2410.05265) [F]
- **Mechanism.** Prefix outlier tokens into KV cache (training-free), then block-wise fine-tuning with MSE (§4.3) of
  weights + quantizer parameters (static) / clipping factors (dynamic).
- **Granularity.** O1 per-token dynamic; **O2 per-tensor static** activations, per-head static KV (Table 1).
  "first method to surpass prior per-token dynamic quantization methods … using the coarser per-tensor static".
- **Calibration / shift.** Grid-search init on 8 Pile samples; fine-tune 512×1024 Pile (App. setting). Baselines
  re-run on Pile "to avoid over-fitting" (§5.1). Table 7(a) fine-tune-data ablation: C4 7.60 / RedPajama 7.49 /
  Pile 7.42 Wiki PPL (W4A4KV4 Llama-3-8B) — a domain effect on static calibration. Long-context check (App. E).
- **Headline.** +3.08 / +2.85 avg accuracy over SpinQuant (dynamic/static), W4A4KV4 Llama-3-8B. **Code.** github.com/ChenMnZ/PrefixQuant.

### 3.9 Trainable Smooth-Rotation (arXiv 2606.09927) [F]
- **Setting.** W4A4, LLaMA-3.2-1B only; transform only on **down-projection inputs** ("Other projections are left
  unchanged", §III-A) — same placement as CellGuard. `A=(HΛ)⁻¹`, `Λ=diag(s)` (Eq. 4).
- **Objective.** Linear output error `‖Y−Ŷ‖_F` and normalised variant (Eqs. 1–2); STE surrogate Eq. (6).
- **Search.** Quantile-robust rule `s_j(α,q) = Q_q(|X_{:,j}|)^α / (max_k |W_{j,k}|)^{1−α}` (Eq. 5); grids over α (21 pts),
  q (16 log-spaced in [0.95,1]); then AdamW on s (800 steps).
- **Calibration / held-out.** 256×128-token WikiText-2 samples, 80/20 train/test split (§IV-A); layer selection is ranked
  on the *test* set (§IV-B) — mild leakage. No domain shift.
- **Headline.** Selected-layer error −11.1% (quantile), −12% (α,q), −18.5% (trained); all-layer 97.51→78.08 (−19.9%).
- **Limitations (§VI).** One model, one dataset split; "alternative calibration data is still needed"; no PPL. Quantizer
  granularity not stated — UNVERIFIED. **Code.** none mentioned.

### 3.10 Activation-Guided Compensation / L2-SmoothRot (arXiv 2609.21450) [F]
- **Theory.** §3.1: `Z=XP`, `V=WP^{-⊤}`, analysis assumes "no-clipping dynamic per-token symmetric" activations.
  Theorem 1 (§4.1): exact split of local error into an activation-guided weight-compensation term plus orthogonal
  residual `(1/T)‖(I−Π_Z̃)AVᵀ‖_F²`, bounded via persistent channel-outlier and regular terms.
- **Scaling rule.** Prop. 1 / Eq. (14): `λ_k = sqrt(‖X^reg_{:,k}‖₂ / ‖W_{:,k}‖₂)` (L2 balancing; relaxation recovers
  SmoothQuant L∞, §4.5). Applied only to FFN down-proj input and merged "into the corresponding up- and down-projection
  weights" (§4.6, Eq. 17) — identical placement to CellGuard.
- **Search.** Sign-pattern selection: 10 candidates screened with RTN, top-3 re-evaluated with GPTAQ, "select the lowest
  PPL on WikiText-2 validation" (§5); seed-selection ablation separates validation vs test perplexity (selection generalisation).
- **Granularity / data.** Per-output-channel symmetric weights, per-token symmetric activations, KV per-head asym;
  GPTAQ 128 WikiText-2 samples; scaling stats from 512 WikiText-2 samples. **Headline.** Llama3-8B W4A4 PPL 7.20 vs SpinQuant 7.33 (Table 1).
- **Pointer.** Cites CoreQ as using the decomposition "to limit overfitting to calibration data". **Code.** none found.

## 4. Search results (arXiv API, sorted by date; 2025–2026 hits that bear on the gap)

Queries run (export.arxiv.org): calibration+overfitting+quantization; calibration+generalization+"post-training
quantization"; "distributionally robust"+quantization; smoothing+"piecewise constant"; "equivalent transformation"+search;
breakpoints+scale; calibration+"distribution shift"; W4A4+calibration+data; "smoothing factor"; "migration strength";
piecewise+scale+PTQ; worst-case+calibration; minimax+PTQ; "channel-wise scaling"+optimal; robust+calibration+smoothquant.
"smoothing … piecewise constant" and "breakpoints … scale" returned **no** hits; "piecewise+scale+PTQ" returned only PiSO.

| ID | Paper | What it does vs. our gap | Access |
|---|---|---|---|
| 2610.11226 | **DRQ** — Distributionally Robust Refinement (Oct 2026) | §1: in 560 loss-reducing code edits, "413 (73.8%) increase PPL" on held-out WT2 (AWQ; 47.1% GPTQ). §3.2 Eq. (4)–(6): `min_Ŵ max_{Δ⪰0, tr(CΔ)≤α} tr((Ŵ−W)(H+Δ)(Ŵ−W)ᵀ) = L(Ŵ)+α·max_{uᵀCu=1}‖(Ŵ−W)u‖²`, `C=(1−β)H+βI`. Refines **integer weight codes only**, weight-only W2/3/4 g128; hyper-parameters chosen on 64 Pile validation samples. App. B.2 Thm B.2: "More calibration data need not improve the selected weights". Code: not found | [F] |
| 2602.05902 | **CoreQ** (Feb 2026) | Mismatch-aware target `W+αS̃`; §3.1 "using Y_R without shrinkage can overfit finite-calibration error"; App. A.3.1 Thm A.3: population risk `R_N(α)=(1−α)²μ²+α²σ_N²−2α(1−α)ρ_N`, closed-form shrinkage `α*`. Weight-only rounding, not a gauge | [F] |
| 2612.04850 | CHALICE (Dec 2026) | FP4 (MXFP4/NVFP4) codes+block scales+global multiplier under a frozen quadratic objective; "fixed-code **GaugeSweep** … keeps candidates only at rounding breakpoints" (App. B.4); E4M3 breakpoint enumeration "gives the exact optimum of this 1-D legalization orbit". Weight-only; naming collision with "gauge" | [F, skim] |
| 2609.34765 | Balanced Fitting (LVLM PTQ) | Abstract: reconstruction minimisation may over-preserve "calibration-specific bias"; "lower reconstruction loss does not reliably translate into better downstream performance" | [A] |
| 2611.11079 | When Calibration Data Matter in Sub-4-Bit LM Quantization | Task-informed calibration; "Changes in reconstruction error do not consistently track accuracy gains" | [A] |
| 2610.28537 | Beyond 4 bits: Data-Centric PTQ and Recovery | 2-bit; calibration data/representation/recovery interact | [A] |
| 2511.04063 | DartQuant | Rotation calibration "prone to overfitting"; distribution-constrained objective | [A] |
| 2604.13806 | DASH-Q | Noisy Hessian from small calibration → diagonal approximation for robustness | [A] |
| 2605.12245 / 2608.28113 | SOAR / H-Scale | NVFP4 weight-scale search (closed form + discrete search / diagonal second-order proxy) | [A] |
| 2611.10649 | MACaQ | MXFP4 W4A4, per-channel scale + block Hadamard online, Flip-Refinement | [A] |
| 2603.04800 | MASQuant | Modality-aware smoothing for MLLMs (smoothing-factor hit) | title only |
| 2611.39144 | ZenMargin | "Margin-Refined … FP4 Attention" — possible naming collision with CellMargin; content UNVERIFIED | title only |

**Finding.** No paper found (in the 11 assigned + search hits read) that (a) studies the calibration-to-held-out gap of an
*exact or dense search over an equivalent-transform / smoothing / gauge factor*, or (b) optimises a population,
conditional-moment, shrinkage or minimax/CVaR objective *for the smoothing/gauge factors*. The nearest neighbours attack
the same phenomenon on other variables: DRQ (robust objective, weight codes), CoreQ (population-risk shrinkage, mismatch
target), AWQ/TSR (robust low-dimensional statistics for the scale family, no objective-level treatment).
Caveat: arXiv-API keyword search is not exhaustive; OpenReview/ACL/proceedings-only papers were not searched.

## 5. Cross-paper facts the CellGuard write-up must respect

1. Placement is not new: SmoothRot-style scaling on the FFN down-proj input folded into up/down weights appears in
   2606.09927 §III-A and 2609.21450 §4.6.
2. Joint W&A output-MSE over a diagonal scaling is not new: OS+ Eq. (6) (2023); OmniQuant LET Eq. (4); FlatQuant Eq. (2).
3. Exact breakpoint sweeps for *weight* scales are not new: PiSO Eq. (8)–(9); OptQuant (Idelbayev 2021, cited by PiSO);
   CHALICE App. B.4 for FP4.
4. "Lower calibration reconstruction loss can hurt" is already published for weight codes (DRQ Fig. 1, Thm B.2).
5. Every calibration-robustness check in the core papers is *calibration-domain swap with a fixed test set* (AWQ §5.3,
   OmniQuant Table A10, FlatQuant Table 17, SpinQuant Table 13, PrefixQuant Table 7a, PiSO Fig. 2). None reports the
   fit-vs-held-out optimism of the transform search itself, nor tail-token / domain-worst-case metrics.
6. Static per-tensor activations — the regime where CellGuard's piecewise-constant theorem holds — are used by
   SmoothQuant-O3, OS+ "standard", PrefixQuant-O2; most W4A4 rotation papers use per-token (dynamic) activations, where the
   activation scale depends on `d` and the theorem does not hold as stated.
