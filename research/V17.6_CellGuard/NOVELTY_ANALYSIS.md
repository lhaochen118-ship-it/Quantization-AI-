# V17.6 CellGuard — NOVELTY_ANALYSIS (gate G1)

Companion to `LITERATURE_REVIEW.md` (sources, quotes, section numbers, access log). Verification level per row:
**F** = full text read, **A** = abstract only, **X** = not accessible, **U** = UNVERIFIED cell.
Statements marked *(analysis)* are this audit's own reasoning, not claims taken from any paper.

## 0. Verdict in brief

| Component | Verdict | Closest prior art |
|---|---|---|
| CellSweep (exact coordinate sweep over cells) | **Not novel as an algorithm.** Not literally PiSO (other variable, both operands quantized, piecewise-*constant* loss, non-separable coordinates), but it is the PiSO breakpoint sweep transposed to a SmoothQuant/OS+ factor. If the planning document's description of HAL hal-04124171 is accurate, each 1-D step *is* that rank-one reciprocal-factor problem with a residual target | PiSO (F), HAL rank-one (X), OS+ (F), CHALICE GaugeSweep (F, weight-only FP4) |
| Dense grid | Not novel (AWQ α-grid, SmoothQuant α-grid, OS+ t-grid, TSR (α,q)-grid) | AWQ, OS+, TSR |
| PopCell (population / conditional-moment objective for the gauge) | **Plausibly novel, narrow.** Nothing found that treats the calibration generalisation gap of transform/gauge *search*, nor a population/conditional-moment objective for smoothing factors. Neighbours solve the same phenomenon for other variables | DRQ (weight codes, robust), CoreQ (population-risk shrinkage, mismatch target), AWQ/TSR (robust statistics, no objective) |
| CellMargin (cell-margin stability) | Novel framing; high renaming risk (margin / flat-minimum / randomized smoothing) | PiSO boundary optima (implicit contrast), DRQ worst-direction, SAM-type flatness (not fetched), ZenMargin (title only, U) |
| ScenarioCell (minimax / CVaR over calibration domains) | Application is new for gauges; the objective is standard group-DRO/CVaR | DRQ (worst-case over activation-covariance ball) |

## 1. Prior-art matrix

Columns: **G/S** gauge or scale search; **Exact** exact discrete search; **W&A cells** joint weight+activation quantization
analysed through its piecewise/cell structure; **Pop/Rob** population, shrinkage or robust objective for the searched
quantity; **Shift** held-out shift / tail evaluation of the searched quantity; **Act** activation quantizer; **Fmt** formats.

| Paper (lvl) | G/S | Exact | W&A cells | Pop/Rob | Shift | Act | Fmt |
|---|---|---|---|---|---|---|---|
| SmoothQuant (F) | closed-form `s_j`, global α grid | no | no (joint W8A8, heuristic) | no | partial: notes O3 static "discrepancy" (§5.2) | O1 token-dyn / O2 tensor-dyn / **O3 tensor-static** | INT8 |
| OS+ (F) | 1-D grid on t → `s_j` (Eq. 8) | no | **objective is joint W&A output MSE** (Eq. 6); no cell analysis | no | no | per-tensor ("standard") + per-token | INT8/6, 4-bit BERT |
| AWQ (F) | `s=s_X^α`, α grid | no | no (W-only) | partial: low-dim stats "preventing over-fitting" | **yes**: PubMed↔Enron (§5.3) | — | INT3/4 g128 |
| OmniQuant LET (F) | gradient (STE) on s, δ | no | no (STE) | no | partial: calib-set ablation (Table A10) | per-token (dyn/static U) | W4A4, W6A6, W2–4A16 |
| AffineQuant (F) | gradient on full A | no | no | no | no (none found) | U | W4A4 etc. |
| FlatQuant (F) | gradient: Kronecker P + diag(c) + clip | no | no | no | partial: calib-set ablation (Table 17) | per-token | INT W4A4 |
| SpinQuant (F) | Cayley SGD on rotations (no diagonal gauge) | no | no | no | partial: C4 vs Wiki2 calib (A.5); called WikiText2-overfit by PrefixQuant | per-token (dyn U) | W4A4KV4 |
| PrefixQuant (F) | no gauge; grid-init + fine-tune of quant params | no | no | no | partial: fine-tune data ablation, 8K context | O1 token-dyn, **O2 tensor-static** | W4A4KV4, W4A8KV4 |
| Trainable Smooth-Rot. (F) | (α,q) grids + STE on s, down-proj only | no | no | partial: quantile statistic vs rare spikes | IID 80/20 split only | U | W4A4 |
| AGWC / L2-SmoothRot (F) | closed-form L2 rule, down-proj only; sign search | no (10-seed screen) | no (bounds, dynamic per-token) | partial: bound-based rule; val/test selection | no domain shift | per-token dynamic | W4A4KV4 |
| PiSO (F) | **weight scale per channel/group** | **yes**: breakpoint sweep, global per channel | no (W-only, data-free breakpoints) | no | partial: calib size/source, fixed WT2 eval | — | INT2–4, E2M1 grid |
| HAL rank-one (X) | reciprocal factor (per planning doc, U) | yes (U) | rank-one product, both factors quantized (U) | U | U | U | U |
| DRQ (F) | no (codes; scales fixed) | no (ranked greedy code edits) | no (W-only) | **yes**: worst case over `tr(CΔ)≤α` | **yes**: held-out WT2/C4, Pile validation | — | W2–4 g128 |
| CoreQ (F, partial) | no (rounding target) | no (greedy / beam) | no | **yes**: population risk + closed-form shrinkage | partial: calibration vs validation MAE (Fig. 5) | U | INT |
| CHALICE (F, skim) | FP4 block scales + global multiplier | partial: exact 1-D orbit, ε-local overall | no (W-only) | no | partial: held-out ICC of objective | — | **MXFP4 / NVFP4** |
| **CellGuard (planned)** | gauge d (up rows / down cols) | coordinate-exact | **yes** (both breakpoint families) | PopCell / ScenarioCell | planned IID + domain + length | **tensor-static** (dynamic as control) | INT4/INT3 (NVFP4 = I25) |

Empty intersection: **{gauge search} × {joint W&A cell structure} × {population/robust objective} × {shift/tail eval}**.
Every single column is populated by someone; the conjunction is not.

## 2. CellSweep vs. the closest algorithms *(analysis on top of F sources)*

| Aspect | PiSO (2606.10890) | CellSweep |
|---|---|---|
| Variable | weight quantizer scale `s` per output channel/group | gauge `d_j` per input channel (fold into up rows / down cols) |
| Quantized operands | weights only | activations **and** weights, fixed `s_a`, `s_w,o` |
| Breakpoints | `t_{i,ℓ}=2w_i/(g_ℓ+g_{ℓ+1})` — depend only on W (Eq. 8) | `(k+½)s_a/|X_ij|` (located at calibration samples) and `|W_oj|/((k+½)s_w,o)` |
| Loss inside a cell | quadratic in s, closed-form minimiser (Eq. 7) | constant (scales fixed) |
| Coupling | separable across output channels → global optimum per channel | channels coupled through the shared residual → coordinate descent, no global guarantee |
| Incremental update | one `q_i` changes per crossing, O(1)/O(D) update (Eq. 9) | one token code or one weight code changes per crossing; rank-1 residual update (MI-176-1/2) — same pattern |

Conclusions:
1. The sweep machinery (sort breakpoints, one code flips per crossing, incremental sufficient statistics) is PiSO's.
   OptQuant (Idelbayev et al. 2021, cited by PiSO) is the data-free ancestor. CHALICE App. B.4 enumerates rounding
   breakpoints too and even calls it "GaugeSweep". **Do not claim the exact sweep as a contribution.**
2. The one structural difference is real: **activation-side breakpoints are placed by the calibration sample**. Under
   PiSO the cell partition does not depend on calibration data; only the per-interval quadratic coefficients `α, β` are
   estimated, which fits the paper's observation that four sequences reach near-asymptotic PPL (§4). In CellSweep the
   number of cells per coordinate grows like `n·L` and their widths shrink with n, so the empirical argmin can pick a cell
   supported by a handful of tokens. This is a concrete, testable mechanism for the optimism we measured (fit −50%,
   IID held-out −27%), and the reason CellSweep's generalisation behaviour can differ from PiSO's. It is a finding to
   *demonstrate* (I01/I02: optimism vs n and vs share of activation-side events), not an algorithmic novelty.
3. HAL hal-04124171 could not be opened. If it gives an exact breakpoint algorithm for `min_λ ‖T − Q(λu)Q(v/λ)ᵀ‖` with a
   general target T, then the CellSweep coordinate step is a direct application. If it covers only `T = uvᵀ`, CellSweep
   adds the residual target. Either way CellSweep must cite it as the 1-D solver. **Blocking item for G1.**

## 3. Component-by-component closest prior art

### 3.1 PopCell (population / conditional-moment objective)
- **Closest:** CoreQ App. A.3.1 (population risk `R_N(α)` across calibration draws, closed-form shrinkage of a
  finite-sample correction). DRQ §3.2 (worst-case over activation second-moment perturbation, accepts higher
  calibration loss for better held-out PPL). AWQ §3.2/§5.3 (low-dimensional statistic as an implicit regulariser).
  TSR Eq. (5) (quantile instead of max to resist rare spikes).
- **What is uncovered** *(analysis)*: for coordinate j the loss is
  `E‖R_i‖² − 2E[u_i(d)R_i]·v(d) + E[u_i(d)²]‖v(d)‖²`, with `u_i(d)=s_a·round(x_ij d/s_a)` depending on the token only
  through `x_ij`. Hence `E[u²]` needs only the CDF of `X_j` over code intervals, and `E[uR]` needs only the conditional
  mean `m_j(x)=E[R_i | X_ij=x]` integrated over those intervals. Under a continuous law of `X_j` the population loss is
  **continuous in d across activation-side breakpoints** and stays piecewise only at the data-free weight-side
  breakpoints. So the population problem is PiSO-like: a finite, data-free set of weight cells, each holding a smooth 1-D
  problem. No paper found states or uses this structure.
- **Novelty conditions:** (i) beats AWQ-style `s_X^α`, SmoothQuant α-grid, TSR quantile rule, AGWC L2 rule and a plain
  ridge on `log d` at the same calibration budget; (ii) beats a DRQ-style ellipsoidal worst-case objective applied to d;
  (iii) gains survive end-to-end NLL, since DRQ Fig. 1, Balanced Fitting (A) and 2611.11079 (A) all report that local
  reconstruction does not track downstream quality.
- **Limit to state up front:** PopCell targets the *sampling* part of the gap. DRQ Thm B.2 ("More calibration data need
  not improve the selected weights") shows that an exact population optimum can still be the wrong choice under shift.
  This matches our synthetic result that the search is worse than identity on shifted/tail data. PopCell alone cannot
  fix that; ScenarioCell or a saturation guard has to.

### 3.2 CellMargin (distance-to-breakpoint stability)
- **Closest:** PiSO allows minimisers on interval endpoints (clamped `s*`, Prop. C.11 "approach it to any prescribed
  objective tolerance"): the exact optimum sits *on* a cell boundary, the most fragile point under data change. DRQ's
  worst-case direction `u` is a related idea: robustness to activation change, measured on weights.
- **Renaming risk:** "maximise log-distance to the nearest breakpoint" is a margin/flat-minimum rule; "average loss over
  `d·exp(ε)`" (I14) is randomized smoothing / noise injection. Reviewers will name SAM and noise-injection QAT (not
  fetched; general knowledge). Contribution only if margin *predicts* held-out code flips and loss increase (I03/I04)
  better than simple alternatives (count of near-boundary tokens, randomized smoothing at equal compute).
- ZenMargin (2611.39144, "Margin-Refined Two-Limb FP4 Attention") is a title-level naming collision only (U).

### 3.3 ScenarioCell (minimax / CVaR over calibration domains)
- **Closest:** DRQ (worst case over a covariance ball, not over named domains). Calibration-domain choice: PrefixQuant
  Table 7a, AWQ §5.3, 2611.11079 (task-informed calibration, A), 2610.28537 (A).
- **Uncovered:** minimax / CVaR over source domains for a *gauge / smoothing* factor with static scales; the shift
  evaluation protocol itself (fit-vs-held-out optimism, domain-worst, tail-token CVaR), which no core paper reports.
- **Renaming risk:** the objective is group DRO / CVaR. Novelty has to come from the cell structure (cheap exact
  max-over-domains per cell, since each domain contributes a piecewise objective on the same weight cells) and from the
  evidence. **Mandatory baseline:** pooled-mixture calibration with the same token budget. If minimax does not beat the
  mixture, ScenarioCell is calibration-data curation.

## 4. What is genuinely uncovered (defensible claims, conditional on evidence)

1. **Measured calibration optimism of equivalent-transform search.** All calibration-robustness checks found swap the
   calibration set and keep one test set (AWQ §5.3, OmniQuant A10, FlatQuant T17, SpinQuant T13, PrefixQuant T7a, PiSO
   Fig. 2). None reports fit-vs-held-out optimism of the transform search, its dependence on n, or the tail/shift penalty
   relative to identity. DRQ does this for weight codes only.
2. **Mechanism:** data-located activation-side breakpoints under static scales (§2.2) versus data-free weight-side
   breakpoints, explaining why scale search (PiSO) is data-efficient while gauge search overfits. This needs I02/I01
   evidence across ≥2 model families (gate G2).
3. **Population objective with closed-form CDF/conditional-mean integration over code intervals** (§3.1), reducing to a
   finite set of data-free weight cells.
4. **Static per-tensor W4A4 with a gauge, evaluated under domain/length shift.** PrefixQuant-O2 and SmoothQuant-O3 work
   in this regime, but neither searches a gauge against shift.

## 5. Mere renaming — claims to avoid

| Do not claim | Because |
|---|---|
| "first exact/optimal search for smoothing factors via breakpoints" | PiSO sweep + OptQuant + (U) HAL rank-one; CHALICE "GaugeSweep"; coordinate-wise only, no global optimality |
| "first to fold per-channel scales into up/down around SwiGLU" | SmoothRot placement: TSR §III-A, AGWC §4.6 Eq. 17; SmoothQuant/OS+ migration in general |
| "first to optimise joint W&A output error over a diagonal transform" | OS+ Eq. 6, OmniQuant Eq. 1/4, FlatQuant Eq. 2 |
| "first to show lower calibration loss can hurt" | DRQ Fig. 1, Thm B.2; Balanced Fitting (A); CoreQ §3.1 |
| "population objective" as a bare idea | it is the expected risk; novelty is only the quantization-specific closed form (§3.1) |
| "gauge" as new terminology | CHALICE uses "GaugeSweep"; physics term. Say "function-preserving channel rescaling (gauge)" and cite SmoothQuant |
| "cell-margin / CVaR / minimax" as new principles | margin / flat-minimum, randomized smoothing, group DRO, CVaR are standard |
| any NVFP4 claim | INT4/INT3 only so far; NVFP4 scale search already crowded (SOAR, H-Scale, CHALICE, PiSO E2M1, MACaQ) |
| "W4A4 SOTA" | no comparison with FlatQuant/SpinQuant/PrefixQuant end-to-end yet |

## 6. Reviewer objections to pre-empt (R1..R14)

| # | Objection | Evidence / experiment to pre-empt it |
|---|---|---|
| R1 | "CellSweep is PiSO applied to SmoothQuant factors" (and/or the HAL rank-one solver) | Concede in the paper; cite PiSO Eq. 8–9, OptQuant, HAL; present CellSweep as a diagnostic instrument, not a contribution |
| R2 | "Exact search is unnecessary; a 17/257-point grid does the same" | I07: exact vs grid17/257 at matched compute, fit and held-out. If they tie, drop "exact" from the title |
| R3 | "Static per-tensor activations are a strawman; per-token dynamic removes the issue" | I23 matched-format control. Cite SmoothQuant §5.5 (static is faster) and PrefixQuant-O2 for deployment relevance. State that the piecewise-constant theorem fails for dynamic scales |
| R4 | "The gap is small-sample variance; just calibrate on more data" | Nested n = 32/128/512 (I01). Cite DRQ Thm B.2 that more data need not fix the objective. Contrast with PiSO's 4-sequence data efficiency, explained by §2.2 |
| R5 | "DRQ already showed this; incremental" | Position as the transform-side counterpart. Include a DRQ-style worst-case-direction objective on d as a baseline |
| R6 | "PopCell is just regularisation" | Baselines: AWQ `s_X^α`, SmoothQuant α-grid, TSR quantile, AGWC L2 rule, ridge on log d, shrink-to-identity. Equal data, no test tuning |
| R7 | "Layer MSE ≠ model quality" | End-to-end NLL + downstream tasks (I27/I28). Cite the DRQ / Balanced Fitting / 2611.11079 mismatch evidence |
| R8 | "Search is worse than identity under shift, so the method is harmful; the guard just reverts to identity" | Report the share of channels left at d=1, non-inferiority vs identity on every shift, and the gain on IID |
| R9 | "Gains vanish after Hadamard rotation (QuaRot/SpinQuant/FlatQuant are SOTA)" | Run in the SmoothRot setting (rotation + gauge), cf. TSR/AGWC; otherwise limit claims to the non-rotated static regime |
| R10 | "Folding into up_proj changes up_proj's own quantization" | I21: quantize up before vs after the fold, same format |
| R11 | "Test-set leakage in preregistration or layer choice" | Freeze shift sets; never select layers, α or bins on test (contrast TSR §IV-B, which ranks layers on the test split) |
| R12 | "Only synthetic / one model family" | G2: ≥2 families (Qwen3, Llama-3.2) per RESEARCH_STATE; frozen replication (I30) |
| R13 | "INT3/INT4 symmetric is not what 2026 hardware runs" | I25 NVFP4 events, or state an explicit scope limit |
| R14 | "Calibration-domain minimax is data curation" | Pooled-mixture baseline at the same token budget; report domain-worst and CVaR on held-out domains not used in fitting |

## 7. Required baseline set (derived from the matrix)

identity · SmoothQuant α=0.5 and α-grid · OS+ t-grid · AWQ-style `s_X^α` grid (output MSE with both operands quantized) ·
TSR quantile rule (q≈0.994) · AGWC L2 rule (Eq. 17) · STE/Adam on log d (OmniQuant-LET-like) · CellSweep exact ·
dense grid · DRQ-style worst-case objective on d · PopCell (histogram/CDF, conditional mean, cross-fit, shrinkage) ·
CellMargin · ScenarioCell vs pooled mixture. Optional: SmoothRot (Hadamard + gauge) as the rotation control.

## 8. Open items blocking a clean G1 pass

1. **HAL hal-04124171 not read** (hal.science blocked by network policy). Needs owner action: allow the host or provide the PDF.
2. Code availability for PiSO and DRQ not found in the fetched text (U).
3. The search covered arXiv only (API keyword queries). OpenReview (ICLR/NeurIPS 2026 submissions) and ACL Anthology were not searched.
4. Background-knowledge references named but not fetched (Group DRO, SAM, noise-injection QAT, EasyQuant) — fetch before citing.

## 9. Cập nhật 13/12: novelty của claim đã thu hẹp ("objective-driven gauge sau rotation", rot_cg)
Claim sau E06 không còn là "CellGuard thay smoothing". Claim mới là: **gauge đường chéo tối ưu đúng lỗi lượng tử (coord_scan), đặt sau phép quay, gộp được vào trọng số**. Prior art gần nhất cần đối chiếu **full-text trước khi viết paper** (chưa fetch trong phiên này):

| Công trình | Giống | Khác (phải chứng minh bằng thực nghiệm) |
|---|---|---|
| SmoothRot (Hadamard + smoothing) | rotation + gauge kênh | gauge heuristic theo công thức α. Đối chứng của mình là `rot_smoothT` (smoothT tuned trên rotation) → ≈ 0 lợi ở mọi model (E06a/E06b), còn rot_cg −30…−90%. **Đây là bằng chứng phân biệt chính.** |
| OSTQuant (học orthogonal + scaling, KL-Top loss) | học cả quay và scale | học bằng gradient end-to-end. Mình: tìm chính xác theo tọa độ trên lỗi lớp, không cần backprop. Phải so trực tiếp với bản chính thức. |
| DuQuant (rotation + permutation zigzag) | xử lý outlier sau quay | không có gauge tối ưu. Có thể là baseline. |
| FlatQuant (Kronecker + per-channel scale + clip) | có scaling học được | flat_cg vẫn giảm −43…−51% (E06c) → gauge của mình vẫn tìm được thêm. Cần bản chính thức. |
| SpinQuant (R1/R2 học) | rotation học được | lrot-lite + gauge −58%; cần bản chính thức. |
| AWQ / SmoothQuant / OS+ / PiSO | gauge theo kênh | không đặt sau rotation; CellSweep ≈ PiSO (D-176-07). |

- **Rủi ro novelty:** trung bình–cao. Một reviewer có thể nói "OSTQuant / FlatQuant đã học scaling sau rotation".
- **Phản biện có sẵn:**
  1. Scale học được trong flat vẫn để lại phần mà coord_scan lấy được (flat_cg).
  2. Gauge heuristic trên rotation ≈ 0 → giá trị nằm ở **objective chính xác**, không ở việc có thêm scale.
  3. Không cần gradient, chi phí calib thấp, gộp được.
- **Việc bắt buộc:** fetch full-text SmoothRot, OSTQuant, DuQuant; chạy bản chính thức của OSTQuant và FlatQuant cùng biến thể "+cg" (NEXT_ACTIONS 1).
