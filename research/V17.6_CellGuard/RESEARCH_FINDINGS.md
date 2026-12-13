# V17.6 — RESEARCH_FINDINGS (append-only)

## §0 Kế thừa (synthetic, handoff; tái lập bit-exact 11/12)
- W4A4 event: fit −51.3%, IID −27.0%, shift +16.4%, tail +5.8% so identity; grid257 ≈ event. ⇒ khoảng cách calibration và hại khi dịch phân phối (chỉ synthetic).

## §1 Toán học / thuật toán
- MI-176-1: quét tọa độ chính xác bằng GEMM + hạ hạng theo khối (×11, bit-exact).

## §2 Prior art (G1, xem NOVELTY_ANALYSIS)
- CellSweep ≈ PiSO áp cho hệ số smoothing ⇒ không claim thuật toán. PopCell: chưa thấy ai xử lý generalization gap của gauge search bằng objective population; láng giềng DRQ/CoreQ cho biến khác.

## §3 LLM (chờ E00/E01)

## §4 Toy PopCell (11/12, CPU Claude, `code/toy/popcell_toy.py`, 24 seed, W4, k=12, n_fit=48)
Tỉ lệ loss so với identity (trung bình 24 seed):

| ước lượng | fit | iid | shift | tail |
|---|---|---|---|---|
| emp (grid257) | 0.491 | 0.728 | 1.126 | 1.056 |
| LCB κ=1 / κ=2 | 0.552 / 0.699 | 0.758 / 0.836 | 1.114 / 1.120 | 1.057 / 1.053 |
| smooth σ=0.05 / 0.10 / 0.20 | 0.508 / 0.524 / 0.544 | 0.722 / 0.712 / 0.739 | 1.099 / 1.162 / 1.278 | 1.060 / 1.064 / 1.096 |
| cross-fit 2 nửa | 0.629 | 0.814 | 1.259 | 1.082 |

- Gap fit→iid lớn (0.49→0.73) nhưng **không ước lượng population đơn giản nào thắng rõ emp**; smooth10 nhỉnh iid (−0.016, chưa có CI) nhưng tệ hơn khi shift.
- Shift/tail > 1 với mọi phương pháp: gauge tối ưu trên fit **làm hại** dưới dịch phân phối → đây mới là hiện tượng đáng giá (ScenarioCell/guard), không phải variance.
- Kết luận tạm: PopCell (dạng regularize variance) = **HOLD**; chỉ mở E03 nếu E01 LLM cho thấy optimism iid lớn và có ý nghĩa. Ưu tiên đo hại-dưới-shift (math/code) trong E01.

## §5 E01 LLM đầu tiên: Qwen3-1.7B-Base, seed 0, 8 layer down_proj, static, W4
Tỉ lệ MSE so với identity, CI bootstrap theo layer.

**Hiệu quả:** grid257 đạt iid 0.894 / 0.870 / **0.864** ở n_fit 512 / 2048 / 8192. Hai baseline đơn giản đều khoảng 0.95 (balance 0.953, smooth05 0.956). Vậy tìm theo lưới thắng balancing khoảng 9 điểm. Ở W3 n=8192 cho kết quả tương tự (0.877).

**Calibration optimism trên iid** giảm theo n: 0.099 → 0.039 → **0.018**.
- Ở n=8192 gap gần như đóng (rẻ: 8192 token).
- Vì vậy tiền đề "gap do variance" của PopCell **yếu trên LLM thật**, khớp với toy §4.
- Nếu gap vẫn nhỏ trên family thứ 2, kill PopCell (E03).

**Dưới dịch phân phối** (n=8192, grid257):
- math 0.926, code 0.975 (CI 0.94–1.01).
- Optimism so với shift vẫn lớn (math 0.08, code 0.13) và **không giảm theo n** như iid. Đây là hiệu ứng lệch miền, không phải variance.
- Balance/smooth trên code là 1.02–1.04, tức **làm hại**.

**Hướng còn sống:** gauge đa miền / có guard theo miền (ScenarioCell/guard), không phải PopCell. Chờ thêm seed và family để kết luận.
- **E00 Qwen2.5-3B** (2 layer, n=2048, W4 static): G0 PASS (fp32 7.6e-7, bf16 3.2e-3).
  - grid257: iid 0.90, math 0.93, code 0.94.
  - balance: >1 ở cả 3 tập (1.04 / 1.06 / 1.06), tức balancing làm hại.
  - Hướng giống Qwen3-1.7B. Chỉ 2 layer nên CI rộng.
- **E00 Llama-3.2-3B** (2 layer, n=2048, W4 static): G0 PASS (fp32 8.1e-7, bf16 4.6e-3).
  - grid257 iid 0.97 (CI 0.83–1.10), không hơn balance (0.967).
  - math 0.86 với CI rất rộng (0.66–1.07).
  - Tín hiệu Llama yếu hơn Qwen. Cần w1 (8 layer) để kết luận; đây là rủi ro cho điều kiện ≥2 families.
- **E00 Qwen3-4B-Base:**
  - **FP32 gate trượt sát ngưỡng:** fold 1.3e-5, unfold (d rồi 1/d) 2.7e-5, ngưỡng 1e-5.
  - Riêng phép round-trip W·d/d trong fp32 đã cho 2.7e-5, vì vậy đây là sai số làm tròn fp32 bị khuếch đại qua 36 layer (model base có massive activations), không phải lỗi fold. bf16 4.2e-3 PASS.
  - grid257 iid 0.853, math 0.861, code 0.873; balance 0.94–0.96. Tín hiệu mạnh nhất trong 4 model.
- **W1 Qwen3-4B-Base s0** (8 layer, W4 static, n=8192):
  - grid257: iid **0.902**, math 0.942, code 0.971. balance: 0.959 / 0.979 / 0.991. smooth05 trên code là 1.03 (làm hại).
  - Optimism iid 0.115 → 0.013 (n 512 → 8192), tức gap đóng lại. Lệch miền vẫn còn: code 0.08, math 0.05.
  - Lặp lại mẫu của Qwen3-1.7B. **PopCell: 2/2 Qwen cho optimism iid gần như đóng → KILL** (D-176-12).

## §E01 Qwen3-4B-Base, 3 seeds (n=8192, W4 static)
Ratio vs baseline, by set:

| Method | iid | math | code |
|---|---|---|---|
| grid257 | 0.905 [0.873, 0.936] | 0.944 | 0.976 [0.946, 1.003] |
| smooth05 (balance) | 0.976 | 1.009 | 1.031 (harmful) |

- grid257 iid optimism is 0.019.
- **CellGuard is clearly better than balance on Qwen3** (2/2 models). The code-domain gain disappears.
- G-family still needs a second family (Qwen2.5 / Llama, running).

## §E01 Qwen2.5-3B, seeds s0+s1 (W4 static, n=8192)
Ratio vs baseline, by set:

| Method | iid | math | code |
|---|---|---|---|
| grid257 | **0.900 [0.874, 0.930]** | 0.940 | 0.974 [0.960, 0.987] |
| smooth05 (balance) | 0.998 | 1.035 | 1.065 |

Optimism as a function of n_fit:

| n_fit | optimism |
|---|---|
| 512 | 0.115 |
| 8192 | 0.024 |

W3 gives the same picture: grid257 iid 0.911, balance 1.012.

- Same pattern as Qwen3: CellGuard beats balance on every set, and balance is harmful under shift.
- PopCell kill is confirmed on the third model.
- Qwen2.5 counts as the same "Qwen" family (R12 registered Qwen3 + Llama-3.2), so **G2 still depends on Llama**, which is running.

## §E02/E04 Qwen3-1.7B, s0–s2 (3 seeds, numbers unchanged to ±0.001; W4 static, 8 layers; ratio vs identity = sum of MSE)
### E02: the exact solver barely beats STE

| Method | iid ratio |
|---|---|
| grid257 | 0.887 |
| grid17 | 0.891 |
| ste_s (STE-Adam, same wall time) | 0.901 |
| ste (STE-Adam, same wall time) | 0.903 |
| smoothT | 0.935 |
| balance | 0.938 |
| wonly257 (AWQ-style) | 1.004 |

- grid257 vs the strongest control (STE): **0.985 [0.984, 0.988]**, i.e. 1.5% better.
- The gate requires ≥5% better, so **E02 FAILs on this model**.
- The gain comes from **optimizing the real objective** (W4A4 output MSE): 5–6% better than smoothT/balance, whatever the optimizer. The exact discrete solver is not where the gain comes from.
- Weight-only gauge does not help at W4A4.

### E04: multi-domain fit

| Method | Worst domain |
|---|---|
| mix257 | 0.896 |
| mm257 (minimax) | 0.896 |
| web257 | 0.895 |
| smoothT_mix | 0.944 |

- Relative to the strongest control (smoothT): −5.1%. The gate requires −10%, so **E04 FAILs**.
- Minimax gains nothing over mean.
- Fitting on the mixture barely changes code/math: 0.873 vs 0.891 for web. iid harm is 0.4%, within limits.

### Notes
- Ratio-of-sums is dominated by a few large layers, so the bootstrap CIs are skewed.
- Waiting for Qwen3-4B, Qwen2.5 and Llama before concluding G3.
- Early signal: **the claim narrows to "objective-matched gauge > heuristic smoothing"**, not "exact solver" or "robust objective". The decisive test is E05 (NLL).

## §E02/E04 Qwen3-4B-Base, 3 seeds: **both gates PASS on this model**
- **E02:** ratio vs identity on iid:

  | Method | iid |
  |---|---|
  | grid257 | 0.771 |
  | ste | 0.846 |
  | smoothT | 0.907 |
  | balance | 0.898 |

  - Solver / strongest control = **0.919**, i.e. 8% better. The gate (≥5%) is met.
- **E04:** worst domain:

  | Method | Worst domain |
  |---|---|
  | mix257 | 0.799 |
  | mm257 | 0.802 |
  | web257 | 0.843 |
  | smoothT | 0.932 |

  - mix257 vs strongest control = 0.857, i.e. −14%. The gate (≥10%) is met. Minimax still gains nothing over mean.
- **Status:** 1/2 Qwen3 models pass; 1.7B fails both. Waiting for Qwen2.5 and Llama.

## §E05 Qwen3-1.7B, 2 seeds: W4A4 down-only **collapses the model**
Excess NLL vs FP, iid:

| Method | static | dyn |
|---|---|---|
| identity | +6.76 | +3.54 |
| cg_web | +6.89 | — |
| cg_mix | +7.64 | — |
| smoothT | +7.79 | — |
| every gauge method | — | +7.7 to +9.2 (worse than identity) |

- With per-tensor static (or per-token) W4A4, gauge alone cannot save the model. That needs rotation or mixed precision.
- **G4 at W4A4: FAIL.**
- Added a W6A6 / W8A8 sweep (e05b) to find the regime where no collapse happens.

## §E05b → protocol error: the clipped scales cause the collapse, not the bit width
Qwen3-1.7B, excess NLL vs FP on iid, identity method:

| Setting | static | dyn |
|---|---|---|
| W8A8 | +6.37 | **+0.44** |
| W6A6 | +6.53 | +0.64 |

- W8A8 per-token dynamic should be near-lossless.
- **Cause:** `G.scales` cuts 2% of each weight row (pw = 0.98) and 1.5% of activations (pa = 0.985). That clips the large outliers / massive activations, and the clipping accumulates over 28 layers.
- In the full model, every gauge method is also worse than identity under this protocol.
- **Conclusion:**
  - The W4A4 E05 (§E05) result is **invalid as a test of the method**. It only records that a clipped quantizer collapses the model.
  - The E01–E04 layer-level MSE results are still valid as defined (a clipped quantizer), but the claim must state that regime.
- **Fix:** E05c uses absmax scales (pa = pw = 1), W4/W6/W8, 4 models × 2 seeds. Killed the E05 W4 jobs and E05b jobs still running under the old protocol.

## §E02/E04 Llama-3.2-3B, s1+s2
### E02
| Method | iid |
|---|---|
| grid257 | 0.892 |
| ste | 0.921 |
| smoothT | 0.956 |

- grid257 vs STE: **0.968** (3.2% better). The gate needs 5%, so **FAIL**.

### E04
| Method | Worst domain | Code |
|---|---|---|
| mix257 | 0.905 | 0.868 |
| web257 | 0.924 | 0.924 |
| smoothT_mix | 0.962 | — |

- Worst domain vs strongest control: −5.8%. The gate needs 10%, so **FAIL**.
- A mixed calibration set clearly helps on code: 0.868 vs 0.924 for web.

### Summary across 3 models
- E02 and E04 PASS only on Qwen3-4B. Qwen2.5 is still running.
- **"Optimize the real objective" beats heuristics (smoothT/balance) by 4–14% on every model.** The edge of the exact solver over STE (1.5–8%) and of the robust objective are not stable across families.

## §E02/E04 Qwen2.5-3B, s1+s2: **both gates PASS**
- **E02:** grid257 iid 0.846 vs ste 0.897. Solver vs strongest control **0.944** (−5.6%) → PASS.
- **E04:** worst domain mix257 0.870 vs smoothT 0.977 → **−11%** → PASS. mm257 0.866 ≈ mix.

### G3 (E02/E04 gates on ≥2 families)

| Model | E02 | E04 |
|---|---|---|
| Qwen3-4B | PASS | PASS |
| Qwen2.5-3B | PASS | PASS |
| Qwen3-1.7B | FAIL | FAIL |
| Llama-3.2-3B | FAIL (narrowly) | FAIL |

- Passes on 2/4 models, both in the Qwen family. Under the registered criterion (Qwen3 + Llama), **G3 is not met → HOLD**. The claim may be "Qwen-family + the larger models".
- Wave 2 (E06–E12) stays closed. E05c (full-model NLL, absmax) decides G4.

## §E05c Qwen3-1.7B s0+s1 (absmax scales, all 28 down_proj; s1 confirms: W6 static cg_web +1.08 vs identity +2.67): first end-to-end signal
Excess NLL vs FP on iid / math / code:

| Cell | identity (best control) | cg_web | cg_mix |
|---|---|---|---|
| **W6A6 static** | +2.68 / +3.30 / +3.30 | **+1.12 / +1.06 / +0.80** | +1.16 / +1.04 / +0.77 |
| W4A4 static | +9.3 | +6.9 | — |
| W8A8 static | ≈ +0.95 | ≈ +0.95 | ≈ +0.95 |
| W8A8 dyn | +0.019 | +0.09 | +0.09 |
| W6A6 dyn | +0.22 | +0.18 | +0.19 |

- **W6A6 static:** CellGuard cuts 58–76% of the excess NLL vs the strongest control. smooth05 / smoothT are worse than identity.
  - → **G4 PASS on this model** in the static regime: ≥ 0.02 nats and ≥ 10% excess reduction.
- **W4A4 static:** still collapsed, even with CellGuard.
- **W8A8 static:** no difference between methods. The static absmax activation scale is the bottleneck.
- **dyn mode:** the gauge was fitted for static, so it hurts at W8 dyn (+0.09 vs +0.019). It must not be used with a dynamic quantizer. This is a boundary of the claim.
- **Sanity cell:** W8A8 dyn identity is +0.019 / +0.050 (math), slightly above the 0.01 QR-R01 threshold. Down_proj has massive activations, so per-token 8-bit is not quite lossless here. Recorded, not blocking.
- Waiting for s1 and the 3 other models.

## §E05c Llama-3.2-3B s0: CellGuard helps but **the static per-tensor regime collapses even at W8A8**
Excess NLL vs FP, iid:

| Cell | identity | cg_web | Note |
|---|---|---|---|
| W8A8 dyn | **+0.004** | — | Protocol OK (QR-R01 sanity cell passes) |
| W8A8 static | +2.60 | +2.93 | All methods +1.8 to +3.7 |
| W6A6 static | +5.25 (best control) | **+3.42** (−35%); cg_mix +3.24 | — |
| W4A4 static | +9.7 | +7.7 | — |

- **Correction to the "dyn hurts" note in §E05c Qwen3-1.7B:**
  - The gauge methods are evaluated in dyn with a weight scale sw fixed from the un-gauged W. The scan accounts for this clipping in static, but dyn does not.
  - So the gauge results in dyn mode (+0.09 Qwen, +5.7 Llama) are an **evaluation artefact**, not a boundary of the method.
  - **Do not use the dyn cells for any claim.**
- **G4 (full-model gain, no collapse):**
  - Relative gain passes: 35% on Llama, 60% on Qwen3-1.7B at W6 static.
  - But even W8A8 static per-tensor collapses on Llama (+2.6). The massive activations at down_proj make a single per-tensor static scale unusable.
  - → **G4 FAIL under the registered "no collapse" condition.**
- **Proposal (not run yet; it changes the regime → record as PIVOT candidate D-176-18):**
  - Measure per-layer excess.
  - Use static with per-group / per-channel-block activation scales, or keep FP for the 1–2 massive-activation layers (counts as mixed precision → must be reported as such).

## §E05c Qwen2.5-3B (s0+s1) and Llama (s0+s1)
### Qwen2.5-3B
Excess NLL vs FP, iid:

| Cell | identity | smoothT | cg_web |
|---|---|---|---|
| **W8A8 static** | +0.313 | — | **+0.173** (math +0.26 vs +0.44, code +0.13 vs +0.23) |
| **W6A6 static** | +3.01 | +3.74 | **+0.49** (cg_mix +0.53) |
| W8A8 dyn (sanity) | +0.020 | — | — |

- **W8A8 static:** −45% excess, −0.14 nats, no collapse. → **G4 PASS** (≥ 0.02 nats, ≥ 10%, no collapse).
- **W6A6 static:** −84%. smooth05 is catastrophic (+7.5).
- Sanity cell is slightly above 0.01, the same as Qwen3.

### Llama, 2 seeds
- W6 static: cg_web +3.39, cg_mix +3.24, identity +4.96 → −32 to −35%, but still collapsed.

### G4 summary (static per-tensor, absmax)

| Model | W8A8 static | W6A6 static |
|---|---|---|
| Qwen2.5-3B | PASS (+0.17 vs +0.31) | −84% |
| Qwen3-1.7B | no difference, ≈ +0.95, collapsed | −60% |
| Llama | collapsed for every method | −35%, still collapsed |
| Qwen3-4B (s0+s1) | PASS (s0: web +0.33 vs smoothT +0.46, −29%; mix +0.13 vs +0.22, −40%) | −78 to −81% |

**Pattern:** CellGuard always cuts a large share of excess NLL in the static regime (35–84%). It only rescues a model from collapse where identity is not already collapsed (Qwen2.5 W8).

### Qwen3-4B, seed 1 (s0 still running)
- W8A8 static, iid: cg_web +0.546 vs identity +0.747 / smoothT +0.673 / smooth05 +0.943 → −19% vs the strongest control (−0.13 nats). math/code same direction.
- Setting B (mix): cg_mix +0.107 vs smoothT_mix +0.194 / identity_mix +0.181 → −41 to −45%, no collapse.
- W6A6 static: cg_web +0.87 vs smoothT +3.97 / identity +5.05.
- W4: everything collapses (+9 to +14).
- Sanity W8 dyn identity +0.015.
- → **G4 PASS on Qwen3-4B** (single seed; s0 pending).
- Qwen3-4B seed 0 confirms: W8 static cg_web +0.326 vs smoothT +0.458 / identity +0.483 (−29%); mix cg_mix +0.134 vs identity_mix +0.225 (−40%); W6 static +0.63 vs +3.22. Sanity +0.014. → **G4 PASS on Qwen3-4B, 2 seeds.**

## E05d PIVOT — keep the top-|x| down_proj layer(s) in FP (D-176-20)
### Qwen3-1.7B, fp_k=1 (auto-picked layer 2), seed 0
| Cell (iid) | identity | smoothT | cg_web | cg_mix |
|---|---|---|---|---|
| W8A8 static | +0.074 | +0.077 | **+0.052** (−30%; math +0.18 vs +0.22) | +0.062 |
| W6A6 static | +1.22 | +1.54 | **+0.17** (−86%) | +0.19 |
| W8 dyn identity (sanity) | +0.018 | | | |

- Keeping one layer FP removes the collapse: W8 static identity drops from ≈+0.95 (E05c) to +0.074.
- CellGuard then wins by 0.022 nats (−30%) at W8 and is the only method under +0.2 at W6.
- → Qwen3-1.7B passes G4 (≥ 0.02 nats, ≥ 10%, no collapse) under the pivot protocol. Llama (k1/k2) pending.

### Qwen3-1.7B, fp_k=2 (layers 2, 27), seed 0
- W8 static iid: cg_web +0.050 vs identity +0.057 → only −12% and 0.007 nats, below the 0.02-nat bar. Math +0.18 vs +0.22 (−18%).
- W6 static: +0.15 vs +1.17 (−87%).
- **Reading:** with k=2 the W8 margin shrinks. Most of CellGuard's W8 gain on this model comes through the last layer (27). The W6 gain is robust. Conclusions use k=1 as the main protocol; k=2 is an ablation.

### Llama, fp_k=1 (auto-picked layer 1), seed 0
| Cell (iid) | identity | smoothT | identity_mix | cg_web | cg_mix |
|---|---|---|---|---|---|
| W8A8 static | +0.344 | +0.371 | +0.302 | **+0.150** (−56%) | **+0.115** (−62% vs identity_mix) |
| W6A6 static | +1.41 | +1.49 | +1.36 | **+0.49** (−65%) | +0.49 |
| W8 dyn identity (sanity) | +0.0025 | | | | |

- The collapse is gone. W8 static identity drops from +2.6 (E05c) to +0.34.
- CellGuard wins by 0.19 nats; math and code go the same direction (+0.09 vs +0.18, +0.07 vs +0.19).
- → **G4 PASS on Llama** under the k=1 protocol (< 0.3, ≥ 10%, ≥ 0.02 nats).

### Llama, fp_k=2 (layers 1, 27)
- W8 static iid: +0.064 vs +0.080 (−20%), but math is worse (+0.033 vs identity +0.013).
- W6 static: +0.19 vs +0.86 (−78%).
- **Same pattern as Qwen3-1.7B:** once the last layer is also kept in FP, the W8 margin mostly disappears. **CellGuard's W8 value is concentrated in one or two outlier layers**, while the W6 gain is spread across layers.
- **Honest claim:** "CellGuard matters most where per-tensor static quantization is hard: low bits, or outlier layers."

### Re-checking G3 Llama under the E05d protocol (post-hoc, not pre-registered)
- `analyze_e24` with `EXCL_LAYERS="1"` drops the layer that E05d keeps in FP.
- E02 solver/strongest control: 0.962 → **0.950** [0.923, 0.991] (right at the threshold).
- E04 worst-domain: mix257 0.862 vs smoothT_mix 0.948 → −9% vs the control (−14% vs identity).

### Qwen3-1.7B, fp_k=1, seed 1 (replication)
- W8 static iid: cg_web +0.043 vs smoothT +0.069 / identity +0.077 (−37%).
- Math: +0.18 vs +0.22.
- **Code:** cg_web +0.071 is worse than identity +0.058. cg_mix is on par (+0.053), so the web-only calibration hurts this domain.
- W6 static: +0.15 vs +1.27 (−88%).
- → seed 0 replicates. In wave 2, use mixed calibration (cg_mix) as the main method to avoid domain regressions.

### Qwen2.5-3B, fp_k=1 (layer 2), seed 0
- W8 static iid: cg_web +0.129 / cg_mix +0.133 vs identity +0.228 / smoothT +0.240 → −43%. Math −47%, code −40 to −45%.
- W6 static: +0.36–0.40 vs smoothT +1.85 (−79%).
- Sanity +0.018.
- → Consistent with E05c (no pivot): the k=1 protocol keeps the gain on Qwen2.5. G4 PASS under k=1 on 3/4 models; Qwen3-4B k1 is still running.

### Qwen3-4B, fp_k=1 (layer 16), seed 0
- **W8 static iid:** cg_web +0.103 vs identity +0.200 / smoothT +0.223 (−48%). Math +0.23 vs +0.42, code +0.05 vs +0.08. → **G4 PASS** (setting A).
- **W6 static:** +0.35 vs smoothT +2.30 (−85%).
- **Protocol bug (D-176-23):** setting B got worse (identity_mix +0.57, cg_mix +0.83 vs E05c +0.22 / +0.13). The FP layer was picked on the web pool (layer 16). The mix pool's absmax-scaled outlier layer is a different one, and that layer stays quantized with a scale inflated by math/code activations.
- **Fix in e2.py:** setting B picks its own FP layer from the mix pool (`fp_layers_mix`). Earlier E05d setting-B numbers are only valid where the two picks coincide. Seed 1 is rerunning with the fix.
- **G4 summary under k=1 (setting A, web):** PASS on all 4 models (Qwen3-1.7B ×2 seeds, Qwen3-4B, Qwen2.5, Llama), at W8 −30 to −56% and W6 −65 to −88%.

## E06a wave 2 — strong rotation baseline (D-176-24)
### Qwen3-1.7B, seed 10 (FP layer 2 for both settings)
| Cell | identity | smoothT | cg_web | **rot** | rot_smoothT | **rot_cg** |
|---|---|---|---|---|---|---|
| W6A6 static, iid | +1.45 | +1.60 | +0.156 | +0.041 | +0.041 | **+0.0195** (−52% vs rot) |
| W6A6 static, math | +1.39 | +1.50 | +0.374 | +0.081 | +0.079 | **+0.046** (−43%) |
| W6A6 static, code | +0.87 | +0.92 | +0.154 | +0.027 | +0.029 | **+0.013** (−53%) |
| W8A8 static, iid | +0.074 | +0.071 | +0.048 | +0.0024 | +0.0030 | +0.0013 |

- **NEGATIVE for standalone CellGuard:** a random rotation alone beats CellGuard by 4× at W6 and 20× at W8. **Claim "CellGuard beats the strongest baseline" → FAIL.**
- **POSITIVE for gauge-on-top-of-rotation:** rot_cg roughly halves rotation's remaining error at W6 (−0.021 nats iid, −0.035 math). smoothT on top of rotation does nothing. The real-objective gauge still finds structure after rotation.
- W8 after rotation is already ≈ FP (+0.002), so there's no headroom → the claim has to live at W6 and W4.
- **Narrowed claim (per the gate):** "objective-driven gauge as a complement to rotation."
- **Qwen3-1.7B seed 11 replicates seed 10:** W6 static rot +0.046 → rot_cg +0.018 (−61%), math −52%, code −51%. rot_smoothT +0.043 (no gain).

### Llama, seed 10 (FP layer 1)
- **W6 static iid:** rot +0.097 → **rot_cg +0.019 (−81%, −0.078 nats)**. Math −83%, code −78%. rot_smoothT +0.099 (no gain).
- **W8 static:** rot +0.0043 → rot_cg +0.0007 (both ≈ FP).
- → Gauge-on-rotation now holds on **2 families**, and the effect is even larger on Llama.

### Llama seed 11 + Qwen3-4B seed 10 (E06a)
| Model | W6 static iid: rot → rot_cg | W8 static iid: rot → rot_cg | rot_smoothT |
|---|---|---|---|
| Llama s11 | +0.117 → **+0.026 (−77%)**; math −75%, code −81% | +0.0073 → +0.0011 | no gain |
| Qwen3-4B s10 | +0.114 → **+0.072 (−37%)**; math only −15%, code −37% | +0.053 → **+0.0135 (−75%)**; math −74% | no gain |

- Qwen3-4B is the hardest case: even with rotation, W8 is still +0.05. The gauge removes three quarters of that.
- So far gauge-on-rotation wins on **every cell × 3 models × 2 families**. The gain is smallest on Qwen3-4B math W6 (−15%).

### Correction to D-176-23 (E05d q4b k1 seed 1)
- With the per-setting FP-layer fix, setting B picks **the same layer (16) as web**, and cg_mix +0.254 vs identity_mix +0.413 (−38%) is back to normal.
- So the bad setting-B result on seed 0 **was not caused by the layer choice** (both settings would have picked layer 16 anyway). It's seed-specific instability of the mixed calibration with absmax scales; cause not yet identified. Keep the fix (it's still more correct) and record this as an open risk of the mixed setting.

### Qwen2.5-3B, seeds 10+11 (E06a)
- **W6 static iid:** rot +0.202 / +0.211 → **rot_cg +0.027 / +0.033 (−87% / −84%)**. Math −79 to −82%, code −81 to −83%. rot_smoothT −8 to −13% only.
- **W8 static:** rot +0.012 → rot_cg +0.002.

### E06a summary (8/8 runs): W6A6 static per-tensor, iid
| Model | rot | rot_cg | reduction |
|---|---|---|---|
| Qwen3-1.7B (2 seeds) | +0.041 / +0.046 | +0.020 / +0.018 | −52 / −61% |
| Qwen3-4B (2 seeds) | +0.114 / +0.098 | +0.072 / +0.069 | −37 / −30% (W8: −75 / −73%) |
| Qwen2.5-3B (2 seeds) | +0.202 / +0.211 | +0.027 / +0.033 | −87 / −84% |
| Llama (2 seeds) | +0.097 / +0.117 | +0.019 / +0.026 | −81 / −77% |

**New main claim (after narrowing):** an objective-driven per-channel gauge, applied after rotation, removes 37–87% of the remaining W6A6 error. A tuned smoothing gauge removes ≈ 0–13%. It holds on 4 models, 2 families, and in/out-of-domain (math, code). E06b (W4/W5) is pending.

## E06b — rotation + W4/W5 (D-176-25)
### Qwen3-1.7B, seed 20
| Cell (static, iid) | identity | cg_web | rot | rot_smoothT | **rot_cg** |
|---|---|---|---|---|---|
| W4A4 | +7.27 | +4.77 | +1.11 | +1.10 | **+0.37 (−67%, −0.74 nats)**; math −40%, code −51% |
| W5A5 | +3.30 | +0.63 | +0.204 | +0.193 | **+0.080 (−61%)**; math −38%, code −47% |

- W4A4 with static per-tensor scales collapses without rotation. Rotation brings it to +1.1, and the gauge brings it down to +0.37.
- At low bits the absolute gain (0.74 nats) is far larger than at W6/W8. That's where the gauge on top of rotation matters most.

### Llama, seed 20 (E06b)
- **W4A4 static iid:** rot +4.12 (collapsed) → **rot_cg +0.43 (−90%)**. rot_smoothT +2.17. Math +0.21, code +0.32.
- **W5A5:** rot +0.350 → rot_cg +0.090 (−74%).
- → At W4, the gauge pulls Llama out of collapse when rotation alone can't.

### Qwen2.5-3B, seed 20 (E06b)
- **W4 static iid:** rot +0.82 → rot_cg +0.47 (−42%). Math −19%, code −41%.
- **W5:** rot +0.44 → rot_cg +0.12 (−73%). rot_smoothT ≈ rot.

### Qwen3-4B, seed 20 (E06b), and the E06b summary
- **Qwen3-4B:** W4 rot +0.65 → rot_cg +0.25 (−62%; math −36%, code −56%). W5 +0.127 → +0.050 (−61%).

| E06b static, iid | W4 rot → rot_cg | W5 rot → rot_cg |
|---|---|---|
| Qwen3-1.7B | +1.11 → +0.37 (−67%) | +0.204 → +0.080 (−61%) |
| Qwen3-4B | +0.65 → +0.25 (−62%) | +0.127 → +0.050 (−61%) |
| Qwen2.5-3B | +0.82 → +0.47 (−42%) | +0.44 → +0.12 (−73%) |
| Llama | +4.12 → +0.43 (−90%) | +0.35 → +0.09 (−74%) |

- **Gauge-on-rotation wins in 8/8 cells.** rot_smoothT is ≈ rot everywhere, except Llama W4 (+2.17).
- Limits: down_proj only, random rotation, 1 seed each. E06c (learned baselines) and E07 (all-linear) are the next tests.

## E06c — learned baselines (D-176-27)
### Qwen3-1.7B, seed 30 (static, down_proj, setting A)

| iid excess NLL | W4 | W6 |
|---|---|---|
| rot (random) | +0.869 | +0.0440 |
| lrot (SpinQuant-style, Cayley from the same R0) | +0.988 | +0.0507 |
| flat (FlatQuant-lite, Kronecker + clips) | +0.558 | +0.0198 |
| omni (OmniQuant-lite, smoothT init) | +7.59 | +1.89 |
| rot_cg | +0.367 | +0.0169 |
| lrot_cg | +0.403 | +0.0214 |
| **flat_cg** | **+0.271** | **+0.0112** |

- **Strongest standalone comparator: flat.** rot_cg beats it alone (W6 −15%, W4 −34%).
- **The gauge stacks on every transform:** flat → flat_cg is −43% at W6 and −51% at W4; lrot → lrot_cg is −58% / −59%. Math and code move the same way.
- **Baseline-quality caveat (honest):**
  - lrot keeps the best *calibration layer error* and starts from rot, yet its NLL is worse than rot. The layer-MSE objective transfers poorly to NLL (150 steps).
  - omni starts from smoothT, which already hurts this model; it is not a faithful OmniQuant.
  - flat is the credible strong baseline. lrot and omni must be reported as "lite" re-implementations.

## E07a — all-linear quantization (D-176-28)
### Qwen3-1.7B, seed 40 (q/k/v, o, gate/up, down all quantized; static; setting A)

| iid excess NLL | identity | smoothT | cg | rot | rot_cg | rot → rot_cg |
|---|---|---|---|---|---|---|
| W8 | +0.105 | +0.123 | +0.054 | +0.0045 | +0.0032 | −29% |
| W6 | +2.71 | +2.83 | +0.271 | +0.078 | +0.045 | −42% |
| W4 | +14.5 | +12.2 | +11.6 | +3.77 | +1.81 | −52% |

- **The gauge-on-rotation gain survives the all-linear scope.**
  - Math moves the same way: −19% at W6, −53% at W4.
  - Code moves the same way: −39% at W6, −53% at W4.
- The all-linear error is roughly 2× the down_proj-only error (W6 rot_cg +0.045 vs +0.017).

### Llama, seed 30 (E06c)

| iid excess NLL | rot | lrot | flat | omni | rot_cg | lrot_cg | flat_cg |
|---|---|---|---|---|---|---|---|
| W6 | +0.113 | +0.159 | +0.170 | +1.96 | **+0.021** | +0.028 | +0.027 |
| W4 | +0.866 | +1.21 | +1.00 | +7.85 | **+0.383** | +0.448 | +0.504 |

- **Here the strongest standalone comparator is plain random rotation.** The lite learned baselines are worse than it; their per-layer objective overfits.
- **rot_cg beats every comparator:**
  - against rot: −81% at W6, −56% at W4;
  - the gauge stacks on flat (−84% / −49%) and on lrot (−83% / −63%).
- **Seed note:** W4 rot was +4.12 at seed 20 (E06b) but +0.87 at seed 30. That spread comes from the random rotation itself, so W4 claims need several seeds (E12).

## E07b — all-linear + learned baselines (100 steps)
### Qwen3-1.7B, seed 41

| iid excess NLL | rot | lrot | flat | omni | rot_cg | lrot_cg | flat_cg |
|---|---|---|---|---|---|---|---|
| W6 | +0.082 | +0.091 | +0.085 | +5.05 | +0.048 | +0.048 | **+0.043** |
| W4 | +3.50 | +3.58 | +3.70 | +12.9 | **+1.99** | +2.00 | +1.99 |

- In the all-linear scope, the lite learned baselines do **not** beat a random rotation. The strongest comparator is rot.
- **The gauge stacks on every transform:**

  | Gauge added to | W6 | W4 |
  |---|---|---|
  | rot | −42% | −43% |
  | lrot | −48% | −44% |
  | flat | −49% | −46% |

  Math and code move the same way.

### Llama, seed 40 (E07a, all-linear)

| iid excess NLL | identity | cg | rot | rot_cg | change |
|---|---|---|---|---|---|
| W8 | +0.330 | +0.132 | +0.0145 | +0.0194 | **+34% (worse)** |
| W6 | +2.24 | +0.625 | +0.118 | +0.067 | −43% |
| W4 | +8.83 | +7.22 | +3.03 | +2.56 | −15% |

- **First loss for the gauge:** at Llama W8 all-linear iid, rot_cg is worse than rot. Math and code are within noise there (math is even below FP).
- **At W4 the gain shrinks to −15%.** Math is −20% and code −28%.
- → All-linear on Llama is weaker than down_proj-only (−81% at W6). A likely cause: the gauge is objective-fit per layer and its errors compound across 7 quantized modules per block. Not tested yet.

### Qwen2.5-3B, seed 40 (E07a, all-linear)

| iid excess NLL | rot | rot_cg | change |
|---|---|---|---|
| W8 | +0.0154 | +0.0019 | −88% |
| W6 | +0.251 | +0.043 | −83% |
| W4 | +5.68 | +1.58 | −72% |

- Math and code move the same way.
- This is a strong win. On all-linear, Llama is the weak case so far.

### Qwen2.5-3B, seed 30 (E06c)

| iid excess NLL | rot | lrot | flat | rot_cg | lrot_cg | flat_cg |
|---|---|---|---|---|---|---|
| W6 | +0.168 | +0.175 | +0.174 | +0.027 | +0.028 | **+0.026** |
| W4 | +0.775 | **+0.744** | +0.900 | **+0.474** | +0.579 | +0.572 |

- At W4, lrot slightly beats rot — the only case so far where the lite learned rotation helps.
- The best comparator is lrot at W4 and rot at W6. rot_cg beats both: −36% at W4 and −84% at W6.
- omni collapses again (+4.6 at W6).

### Qwen3-4B, seed 30 (E06c), and the E06c summary
- **Qwen3-4B:**
  - W6: rot +0.088, lrot +0.102, flat +0.105 → rot_cg +0.064 (−27% vs rot). flat_cg +0.060 is the best here.
  - W4: lrot +1.02, rot +1.07, flat +1.48 → rot_cg **+0.378** (−63% vs lrot).

| E06c iid (down_proj, static) | best comparator W6 → rot_cg | best comparator W4 → rot_cg |
|---|---|---|
| Qwen3-1.7B | flat +0.0198 → +0.0169 (−15%) | flat +0.558 → +0.367 (−34%) |
| Qwen3-4B | rot +0.088 → +0.064 (−27%) | lrot +1.02 → +0.378 (−63%) |
| Qwen2.5-3B | rot +0.168 → +0.027 (−84%) | lrot +0.744 → +0.474 (−36%) |
| Llama | rot +0.113 → +0.021 (−81%) | rot +0.866 → +0.383 (−56%) |

- **rot_cg beats the strongest standalone comparator in 8/8 cells.** The gauge stacks on every learned transform.
- The strongest comparator varies by model (flat, lrot or rot). The E12 prereg therefore compares against **the best of {rot, lrot, flat}, chosen per model on dev**.

### Qwen3-4B, seed 40 (E07a, all-linear)

| iid excess NLL | rot | rot_cg | change |
|---|---|---|---|
| W8 | +0.057 | +0.017 | −71% |
| W6 | +0.136 | +0.095 | −30% |
| W4 | +3.47 | +1.92 | −45% |

- Math and code move the same way.

### Qwen2.5-3B, seed 41 (E07b, all-linear + learned baselines)
- **W6:** the best comparator is rot (+0.204); lrot is +0.233, flat +0.298. **rot_cg +0.040 (−80%).**
- **W4:** the best comparator is flat (+4.83). **rot_cg +1.47 (−70%).**
- The gauge stacks on lrot and flat: −68% to −82%. Math and code move the same way.

## E11 — latency microbench (RTX PRO 6000 Blackwell, torch 2.11, unfused PyTorch ops)
Median time relative to the plain fp16 GEMM, over 4 models × 4 linear groups:

| tokens | gauge (diag scale) | dense rotation | block-Hadamard | Kronecker |
|---|---|---|---|---|
| 1 | ×1.20 | ×1.58 | ×1.40 | ×1.90 |
| 32 | ×1.18 | ×1.51 | ×1.31 | ×1.68 |
| 2048 | ×1.05 | ×1.86 | ×1.09 | ×1.19 |

- **The gauge is a per-channel diagonal.** At deployment it folds offline into the previous norm or weight, and into R as R·D for rot_cg, so its cost is ~0. Even unfused it is the cheapest online op.
- **Online rotations are not free.** A dense rotation costs ×1.5–1.9; FlatQuant's Kronecker costs ×1.2–1.9.
- **INT8 `_int_mm` is slower than fp16 here** (×1.6–2.2 at 2048 tokens, fake int path, no fused dequant). This torch build has no INT4/NVFP4 GEMM, so **no end-to-end speedup claim can be made from this hardware/software**. The paper should report memory and compute *overhead* of the transforms, not low-bit speedups.

## E05e — mix-calibration diagnosis (Qwen3-4B, W8 static)
- **Seed 2: no blowup.** cg_mix iid +0.077 vs cg_web +0.099. identity_mix is worse than identity (+0.297 vs +0.191).
- On the mix subsample (n_mix = 4095), sa_mix is often far above sa_web (layer 1: 0.350 vs 0.112), and amax_mix is below the pool's max. The mix scale is dominated by which extreme rows enter the subsample. Seeds 0 and 3 are pending.

### Llama, seed 41 (E07b, all-linear + learned baselines)
- **W6:** best comparator rot +0.146 (lrot +0.148, flat +0.283) → **rot_cg +0.037 (−74%)**.
- **W4:** rot +6.30 → rot_cg +2.35 (−63%). flat_cg is +2.60.
- With seed 40 (E07a), Llama gave only −43% at W6 and −15% at W4. The gain is strongly seed-dependent on Llama all-linear. The E12 multi-seed design is required; do not quote single-seed Llama numbers.

### Qwen3-4B, seed 41 (E07b), and the E07 summary
- **Qwen3-4B:**
  - W6: best comparator rot +0.135 → rot_cg +0.091 (−33%). flat_cg +0.079 is the best overall.
  - W4: rot +3.42 → rot_cg +2.02 (−41%).

| E07 all-linear, iid, rot → rot_cg | W8 (s40) | W6 (s40 / s41) | W4 (s40 / s41) |
|---|---|---|---|
| Qwen3-1.7B | −29% | −42% / −42% | −52% / −43% |
| Qwen3-4B | −71% | −30% / −33% | −45% / −41% |
| Qwen2.5-3B | −88% | −83% / −80% | −72% / −70%* |
| Llama | **+34%** | −43% / −74% | −15% / −63% |

\*Qwen2.5 W4 s41 is measured against the best comparator, flat. In every E07b cell, rot is the best comparator or within 5% of it.

- **All-linear claim holds at W6 and W4: 16/16 cells.** At W8 it holds in 3/4 cells; Llama W8 loses (+0.005 nats absolute).
- **The learned lite baselines never beat a random rotation by more than 5% in the all-linear scope.** The gauge stacks on them.

### E05e closed — diagnosis of the mix-calibration seed instability
| Qwen3-4B W8 static iid | fp_layers (web) | fp_layers_mix | cg_web | cg_mix | identity_mix |
|---|---|---|---|---|---|
| E05d s0 (old code: the mix used the web FP pick) | 16 | (not logged) | +0.103 | **+0.825** | +0.567 |
| E05e s0 (per-setting FP pick) | 16 | 16 | +0.103 | +0.109 | +0.201 |
| E05e s2 | 16 | **6** | +0.099 | +0.077 | +0.297 |
| E05e s3 | 16 | 16 | +0.222 | +0.187 | +0.257 |

- **Setting A reproduces bit-exactly** from E05d to E05e for the same seed (cg_web +0.1033, identity +0.1999). Only the mix pathway changed.
- **The mix pool's outlier layer moves with the subsample.** In s2 it is layer 6, not 16. sa_mix/sa_web reaches 26× on some layers. It is an extreme-value statistic of which rows enter n_mix = 4095.
- **Diagnosis:** the old code kept the *web*-picked layer in FP for the mix setting too. When the mix subsample's outlier layer differed, that layer was quantized with an inflated absmax scale and blew up. With the per-setting pick (D-176-23 fix), 4/4 post-fix runs are normal: E05d s1 rerun and E05e s0/s2/s3.
- **Residual caveat:** E05d s0 did not log its mix pick, so the cause is strongly supported but not directly observed. The paper uses setting A only (PREREG_E12). Setting B goes in the appendix with the per-setting FP rule.

## E10 — downstream zero-shot + GSM8K (D-176-29), W6A6 all-linear static, setting A
### Qwen3-1.7B, seed 50

Zero-shot n = 500 per task (ARC-e/c, HellaSwag, PIQA, BoolQ, WinoGrande); GSM8K 4-shot n = 100.

| method | zs-avg | GSM8K |
|---|---|---|
| FP | 0.657 | 0.72 |
| identity | 0.406 | 0.00 |
| smoothT | 0.387 | 0.01 |
| omni | 0.366 | 0.01 |
| rot | 0.634 | 0.68 |
| lrot | 0.644 | 0.67 |
| flat | 0.630 | 0.67 |
| rot_cg | 0.639 | 0.69 |
| lrot_cg | 0.644 | 0.72 |
| **flat_cg** | **0.654** | **0.72** |

- **Paired item bootstrap, pooled zero-shot (n = 2999):**
  - rot_cg − rot = +0.5 pp [−0.8, +1.9] (n.s.).
  - **flat_cg − flat = +2.4 pp [+1.0, +3.9]**. PIQA +4.4 pp [+1.6, +7.2].
- flat_cg recovers FP-level downstream accuracy: 0.654 vs 0.657 zero-shot, GSM8K 0.72 = FP.
- **Honest reading:** at W6 all-linear on this model, the NLL gain of rot_cg over rot (−42%) is too small in absolute terms (+0.08 → +0.05 nats) to show at n = 500. Stacked on flat, the gain is significant. GSM8K n = 100 is underpowered (CI ±9 pp).

### Llama, seed 50 (E10)
| method | zs-avg | GSM8K |
|---|---|---|
| FP | 0.689 | 0.33 |
| rot | 0.660 | 0.25 |
| lrot | 0.658 | 0.28 |
| flat | 0.647 | 0.32 |
| **rot_cg** | **0.677** | 0.24 |
| lrot_cg | 0.673 | 0.28 |
| flat_cg | 0.670 | 0.32 |

- **Paired, pooled zero-shot:**
  - **rot_cg − rot = +1.7 pp [+0.4, +2.9]** (HellaSwag +3.4 [+0.8, +6.0]).
  - **flat_cg − flat = +2.3 pp [+0.7, +3.8]**.
- rot_cg closes 59% of the rot → FP zero-shot gap. GSM8K is flat and underpowered (n = 100).

### Qwen2.5-3B, seed 50 (E10)
| method | zs-avg | GSM8K |
|---|---|---|
| FP | 0.695 | 0.85 |
| rot | 0.664 | 0.61 |
| lrot | 0.661 | 0.61 |
| flat | 0.653 | 0.63 |
| rot_cg | 0.679 | 0.73 |
| lrot_cg | 0.684 | 0.77 |
| **flat_cg** | **0.685** | **0.79** |

- **Paired comparisons:**
  - rot_cg − rot: zero-shot +1.5 pp [+0.0, +3.0] (borderline); **GSM8K +12 pp [+2, +22]**.
  - **flat_cg − flat: zero-shot +3.3 pp [+1.7, +4.9]**; GSM8K +16 pp.
- **This is the clearest downstream effect so far.** W6 rot loses 24 pp of GSM8K vs FP, and the gauge recovers half of it.

### Qwen3-4B, seed 50 (E10), and the E10 summary
- **Qwen3-4B, zs-avg:** FP 0.723, rot 0.676, flat 0.680, **rot_cg 0.703**, lrot_cg 0.709, flat_cg 0.699.
- **Paired comparisons:**
  - **rot_cg − rot: +2.7 pp [+1.3, +4.1]** (BoolQ +7.2).
  - flat_cg − flat: +1.9 pp [+0.6, +3.3]; GSM8K +13 pp [+3, +23].

| E10 W6A6 all-linear, pooled zero-shot (n = 2999) | rot_cg − rot | flat_cg − flat |
|---|---|---|
| Qwen3-1.7B | +0.5 [−0.8, +1.9] | **+2.4 [+1.0, +3.9]** |
| Qwen3-4B | **+2.7 [+1.3, +4.1]** | **+1.9 [+0.6, +3.3]** |
| Qwen2.5-3B | +1.5 [+0.0, +3.0] | **+3.3 [+1.7, +4.9]** |
| Llama | **+1.7 [+0.4, +2.9]** | **+2.3 [+0.7, +3.8]** |

- **Gauge on flat:** significant on 4/4 models.
- **Gauge on rot:** significant on 2/4 models, borderline on 1, n.s. on Qwen3-1.7B. The sign is positive on all 4.
- **GSM8K (n = 100, underpowered):** gains are significant only on Qwen2.5 (rot_cg +12, flat_cg +16) and Qwen3-4B (flat_cg +13). The others are n.s.
- The downstream evidence matches the NLL story. One seed per model; E12 needs larger n and more seeds.

## E12 — preregistered held-out test (PREREG_E12, frozen `e6f75850`), all-linear static
Status: 8/8 jobs complete (final).

Primary (W6A6, iid excess NLL vs FP, comparator = best of {rot, lrot, flat} on the test windows):

| Model | comparator | comp. excess | rot_cg excess | diff [95% CI] | reduction | verdict |
|---|---|---|---|---|---|---|
| Mistral-7B-v0.3 (3 seeds, n=36) | rot | +0.164 | +0.013 | −0.151 [−0.185, −0.119] | 92% | PASS |
| OLMo-2-7B (3 seeds, n=36) | rot | +0.267 | +0.199 | −0.068 [−0.080, −0.054] | 26% | PASS |

All methods W6 — Mistral: rot_cg 0.013, rot 0.164, lrot 0.351, flat 0.522; OLMo: rot_cg 0.199, rot 0.267, lrot 0.295, flat 0.383.
**E12 primary: 2/2 held-out models from 2 new families pass.**

Secondary W4A4 (reported per prereg, not part of the primary claim): rot_cg cuts excess by 40% (Mistral, vs flat, 5.01→2.98) and 48% (OLMo, vs rot, 4.74→2.48), CI well below 0, but every method is above the 0.5-nat collapse line → FAIL by the prereg rule. W4A4 static per-tensor is not usable for any method at 7B.

Downstream W6A6 (E10 protocol, seed 100), rot_cg − rot, paired item bootstrap:

| Model | zs-pooled (n=2999) | GSM8K (n=100) | zs-avg: fp / rot / rot_cg / lrot / flat |
|---|---|---|---|
| Mistral-7B | +2.1 pp [+1.0, +3.2] | +17 pp [+7, +27] (0.28→0.45; FP 0.43) | 0.755 / 0.732 / 0.752 / 0.730 / 0.701 |
| OLMo-2-7B | +5.9 pp [+4.2, +7.7] | +46 pp [+36, +57] (0.12→0.58; FP 0.79) | 0.751 / 0.621 / 0.680 / 0.563 / 0.563 |

On Mistral, rot_cg W6A6 is within 0.3 pp of FP on zero-shot and matches FP on GSM8K. On OLMo, a gap to FP remains (−7 pp zs, −21 pp GSM8K), but rot_cg recovers most of what rot loses.

### E12 downstream: rot_cg so với từng comparator (bổ sung 13/12; output đầy đủ ở `results/ANALYSIS_E12_DOWNSTREAM.txt`)
| Model | so với rot (zs / GSM8K) | so với lrot | so với flat |
|---|---|---|---|
| Mistral-7B | +2.1 [+1.0, +3.2] / +17 [+7, +27] | +2.2 [+1.2, +3.4] / +10 [−1, +21] | +5.1 [+3.8, +6.5] / +32 [+21, +44] |
| OLMo-2-7B | +5.9 [+4.2, +7.7] / +46 [+36, +57] | +11.6 [+9.7, +13.6] / +47 [+37, +57] | +11.7 [+9.9, +13.5] / +54 [+44, +63] |

- rot_cg thắng **cả 3 comparator** trên zero-shot gộp, với CI > 0 trên cả 2 model.
- GSM8K: chỉ cặp Mistral rot_cg − lrot có CI chạm 0.
- Output đầy đủ của tiêu chí chính E12: `results/ANALYSIS_E12.txt`. E10 (3–4B): `results/ANALYSIS_E10.txt`.
