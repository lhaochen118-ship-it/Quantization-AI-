# PROTOCOL V15 — wave 1 (khoá trước khi chạy job đầu tiên, 10/12/2026)

> Nguồn: Master Plan V10.0 §VI (E00–E22); pipeline: `PIPELINE_V15.md`; plan máy: `experiments/qlab/plan_v15.json` (`make_plan_v15.py`).
> Mọi sửa đổi sau khi job đầu tiên được đẩy phải ghi ở §9 (deviation), kèm thời điểm và lý do.

## 1. Quy ước chung (kế thừa V11–V14)

- ΔNLL = phương pháp − tham chiếu (nats/token, trung bình theo cửa sổ 2048 token). Âm nghĩa là tốt hơn.
- Đánh giá: WikiText-2 test và C4-val ở độ dài 2048. Calibration: C4, 128 × 2048, seed của job.
- Kiểm định: paired bootstrap theo cửa sổ (10k). Holm trong mỗi họ giả thuyết. Gộp seed bằng DerSimonian–Laird; cửa sổ được lấy mẫu lại chung giữa các seed (A33).
- Sổ byte: như V14 (scale fp16, zero, g_idx 32 bit/cột, 20 bit/hàng cho ma trận trộn). Mọi biến thể assert bpw ≤ ngân sách của GPTQ đồng nhất cùng ô.
- "Best-GPTQ" = min{act, noact} theo C4-val của cùng job (chọn trên C4, báo cáo trên WikiText-2, A23).
- Fisher tất định (`fisher_det`), như V13.

## 2. E00 — tái lập pipeline (tự động, không chặn)

- Job `v15-wq-l8-w3g128-s0` phải tái lập số V14 của Llama-3-8B W3g128 seed 0: tier_row_fisher_234 và GPTQ act lệch ≤ 0,5% PPL so với `results_v14.json` / V12.
- Trượt: dừng các job `v15-*` chưa chạy, chẩn đoán phiên bản thư viện; job đang chạy được giữ lại.

## 3. E01 — Fisher có thật không (cổng K1)

- **Ô:** Llama-3-8B, Qwen2.5-3B, Qwen3-4B-Base × {W3g128, W2g64} = 6 ô; seed 0, 1, 2.
- **Đối chứng:**
  - (a) `ctl_random_234`;
  - (b) `ctl_shuffled_234`;
  - (c) `ctl_module_234`;
  - (d) `ctl_oracle_234`;
  - phụ: `tier_layer_fisher_234`.
- **H-CTL (K1):** tier thắng (a) và (b) với p_Holm < 0,01 ở ≥ 5/6 ô. "Lợi" = ΔNLL(best-GPTQ → biến thể).
  - K1 đạt khi: shuffled-Fisher giữ < 70% lợi của tier ở ≥ 4/6 ô **và** random-tier giữ < 50%.
- **Oracle:** oracle-Fisher chỉ hơn tier ≤ 20% mức lợi (báo cáo, không phải cổng).

## 4. E20(a) — quy tắc phân bổ khác, cùng backend GPTQ và cùng sổ byte (cổng K2-a)

- **Đối thủ:**
  - `rule_hmse_234` (FIGFLEX-like);
  - `rule_closedform_234` (BAQ-like, R-D mô hình 4^−b);
  - `rule_salience_234` (MixLLM-like);
  - `rule_outlier_234` (CLAQ-like);
  - SliM-LLM (số V13/V14 cùng seed, cùng calib, không chạy lại).
- "-like" = chỉ quy tắc phân bổ của phương pháp đó, cài trong cùng khung; **không** phải tái lập toàn phần. Ghi rõ trong bài.
- **K2-a:** tier thắng từng đối thủ ở ≥ 2/3 số ô (gộp 3 seed, p_Holm < 0,05).

## 5. E03 — break-even 4 bit (H-BE)

- **Ô:** Llama-3-8B (3 seed), Qwen3-4B-Base (3 seed) ở W4g128. Đường cong E thêm 5 và 6 bit.
- **H-BE1:** {2,3,4} không thắng best-GPTQ W4 (tái lập V11–V14).
- **H-BE2:** ít nhất một trong {3,4,5}, {3,4,5,6} thắng best-GPTQ W4 với ΔNLL gộp < 0, KTC 95% không chứa 0, ở cả hai mô hình.

## 6. E19 — chọn act/noact (H-AO)

- **Ô:** SmolLM2-1.7B, Qwen3-1.7B, Llama-3.2-3B × {W2g64, W3g64} × 3 seed. fp16, tier_group = g. Biến thể: tier act, tier noact.
- **Quy tắc:** chọn act/noact theo C4-val của cùng job.
- **H-AO:** tier (đã chọn) không thua best-GPTQ có ý nghĩa ở ô nào (V10 SmolLM2 từng thua 2 ô).

## 7. E04, E11, E17, E02

- **E04 (H-K0):** trên ≥ 3/4 mô hình (Llama-3-8B, Qwen2.5-3B, Qwen3-4B-Base, Qwen3-1.7B-Base):
  - trung vị R² log-cộng tính ≥ 0,9;
  - var hàng của o/down < 0,2 × var cột;
  - tỉ trọng năng lượng gradient token 0 của k/v ≥ 50%.
  - Chạy ở L ∈ {512, 2048}, seed 0, 1, C4.
- **E11 (H-C1 chỉnh):** trong các quantizer K-only, thứ hạng ΔNLL khớp thứ hạng TV/KL attention (Spearman ρ ≥ 0,8) tốt hơn khớp thứ hạng MSE của key.
  - 11 quantizer, 2/3 bit, 24 cửa sổ, 3 mô hình.
- **E17 (H-AW/H-ROT):**
  - Fisher và PPL của Llama-3-8B (rot, 2 seed; awq, seed 0) **trùng** giữa có offload và không offload (Fisher: max rel diff ≤ 1e-3; PPL ±0,1%).
  - Nếu trùng, N15/N16 (70B) không phải lỗi offload.
- **E02 (H-70B-S):**
  - Llama-3-70B W3g128 seed 1, 2: ΔNLL tier − GPTQ < 0 ở cả hai seed;
  - gộp với seed 0 (V14), KTC 95% DL không chứa 0;
  - zero-shot không âm.

## 8. Báo cáo

`analyze_v15.py` → `RESULTS_V15.md`: bảng theo ô, W/T/L, cổng K1, K2-a, H-BE, H-AO, H-K0, H-C1, H-AW, H-70B-S. Mọi job FAILED/BLOCKED được liệt kê.

## 9. Deviation

(trống khi khoá)

- **D1 — 2026-12-10 16:35 UTC, E07 chạy sớm (lát cắt đầu).** Theo §VI.5, E07 thuộc tầng 2, sau cổng K1–K7. Nó được đẩy sớm vì các slot RTX đang trống. Lát cắt này: Qwen3-4B (non-thinking), W3g128, GPTQ và tier_row_fisher_234, calibration C4 hoặc GSM8K-train × seed 0–2 (Fisher dùng cùng calibration), GSM8K test 1319 câu, greedy, `max_new` 2048, prompt `GSM_SUFFIX`. Điểm bf16 chỉ tính một lần, ở job c4-s0. Giả thuyết H-RS và tiêu chí kill giữ nguyên. Kết luận H-RS chỉ được đưa ra khi có thêm MATH-500, Qwen3-8B, R1-Distill-7B, AWQ và trace tự sinh. Lát cắt này chỉ là bằng chứng sơ bộ và không được dùng để chọn siêu tham số cho phần còn lại.
