# V17.6 E12: confirmatory pre-registration (drafted 12/12 04:20 UTC, frozen 12/12)

Status: **FROZEN** (12/12; the freeze commit hash is in DECISION_LOG D-176-35). This file must be frozen (commit hash written in DECISION_LOG) **before** any E12 job is pushed. After the freeze, no change to anything below. A deviation gets its own DECISION_LOG entry and is reported as a deviation.

Items marked `[FIX AT FREEZE]` are decided from E06c, E07 and E10 results. They must be filled in before the freeze, and each one must say which earlier result it was chosen from.

## 1. Method under test (frozen code: `cellguard/eall.py` + `geometry.coord_scan` at the freeze commit)
- **Quantizer:** symmetric. Activations use a static per-tensor scale; weights use a per-row scale. All scales are absmax (`pa = pw = 1.0`). Same bits for W and A.
- **Scope:** every linear of every decoder layer (q/k/v, o, gate/up, down). Linears that share an input share one transform.
- **FP-layer rule (k = 1), stated as part of the method:**
  - Only the `down_proj` of the single layer whose down_proj input has the largest absmax is kept in FP. The layer is picked on the web calibration pool.
  - No other exemption.
  - Every reported number states this rule.
- **Transform:** a random orthogonal rotation per input width (seed = run seed + 77 + width), followed by the CellGuard gauge.
  - Gauge search: `coord_scan`, grid 257 on [0.25, 4], 2 sweeps. Objective: the layer output MSE under the fixed rotated scales.
  - **Fixed: random rotation (rot) stays the transform.** Source: E07b W6 has rot_cg ≤ lrot_cg on 3/4 models, and flat_cg is best only on q17b/q4b (by 0.004–0.011 nats). E10 zero-shot shows no consistent winner among rot_cg/lrot_cg/flat_cg. The simplest transform is kept.
- **Calibration:**
  - C4-train windows: 8 windows × 2048 tokens, 512 sampled positions per window, per group.
  - Web only (setting A). The mixed setting B is excluded; its instability is explained in D-176-33 but stays appendix-only.

## 2. The single pre-registered main comparison
- **Comparison:** `rot_cg` vs the strongest same-format comparator. **Fixed:** for each held-out model, the comparator is the one of {rot, lrot, flat} with the lowest mean excess NLL **on the E12 test windows themselves**. This is conservative: selection favours the comparator. omni is excluded because it collapses on 4/4 models (E06c/E07b/E10). lrot/flat are the lite re-implementations in `baselines.py`, 100 steps (E07b protocol), and are labelled "lite" everywhere. Source: D-176-31, D-176-32, D-176-34.
- **Bits:** W6A6 static, all-linear (primary). W4A4 is reported as secondary only.
- **Primary metric:** excess NLL vs FP on held-out validation text (C4-validation, 12 windows × 2048). It is paired per window, and the comparison is averaged over models.
- **Success:** both of the following, on ≥ 2 of the held-out models from ≥ 2 families, plus no collapse (excess < 0.5 nats) in any held-out model:
  - excess-NLL reduction ≥ 10% and ≥ 0.02 nats;
  - upper 95% bootstrap CI bound (over windows) of the difference < 0.
- **Secondary (reported, not gating):**
  - math / code domains;
  - six zero-shot tasks and GSM8K (E10 protocol, same prompts, 500 / 100 items, `item_seed = 0`);
  - lower CI of the macro zero-shot change > −1 pp and of GSM8K > −2 pp vs the comparator (plan E10 gate).

## 3. Models and seeds
- **Held-out models (fixed):** `mistralai/Mistral-7B-v0.3` (Mistral family) and `allenai/OLMo-2-1124-7B` (OLMo family).
  - Both are Apache-2.0, non-gated and never used in E01–E10. The HF revision is recorded in each asset manifest.
  - Qwen2.5-7B is excluded as same-family. gemma-2-2b is excluded because it is gated.
  - **Admission check:** finite FP NLL, and a 16-bit quantized run ≈ FP (|Δ| < 0.01). Both architectures passed the tiny-model smoke test.
  - **A model that fails admission counts as a FAIL**; it is not swapped out.
- **Seeds:** 3 fresh calibration seeds (100, 101, 102), never used before.
- **Jobs:** `v176-e12-{mis7,olmo7}-s{100,101,102}`.
  - package `eall`, bits [6, 4], methods {rot, rot_cg, lrot, flat}, strong steps 100, fp_k 1, 8 fit windows, 12 eval windows.
  - Secondary downstream: `v176-e12dn-{mis7,olmo7}` (E10 protocol, seed 100, W6, methods {fp, rot, rot_cg, lrot, flat}).
  - A job that dies or truncates counts as a missing result, reported as such.
- **Independent runner:** a fresh Kaggle job from the frozen commit. Raw per-window NLL and per-item predictions are saved.

## 4. Analysis (frozen scripts `code/analyze_e12.py` for primary, `code/analyze_e10.py` for downstream; paired bootstrap over (seed, window), 2000 resamples, seed 0)
Every cell is reported, including failures. There is no seed or model selection after the fact. A failure on any held-out model is reported in the abstract-level summary.
