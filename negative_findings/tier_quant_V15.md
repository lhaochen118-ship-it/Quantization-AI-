# Kết quả âm — tier quant V15 (Master Plan V10.0, wave 1)

### V15-N1 — Qwen3: tier thua GPTQ ở W3g128 (base và instruct); Fisher calibration lệch xa oracle
- **Bằng chứng:** Qwen3-4B-Base W3g128 (3 seed): best-GPTQ 9.604 → tier 9.977, ΔNLL +0.035 [+0.031, +0.039]. W2g64 tier vẫn thắng (42.8 → 36.8) nhưng oracle-Fisher cho lợi gấp 2.22 lần tier, và random/shuffled còn tệ hơn GPTQ. Qwen3-4B (instruct) W3g128 calib C4: GSM8K GPTQ 77–79% vs tier 66–68%, PPL 15.6 vs 16.1–16.4.
- **Độ tin cậy:** cao cho Qwen3-4B. **Hàm ý:** Fisher đo trên calibration không chuyển sang phân phối đánh giá ở Qwen3; cần chẩn đoán (độ lệch Fisher calib↔eval, sink token, q/k-norm) trước khi claim tổng quát. Hướng mở: Fisher bền vững / hiệu chỉnh co rút về Fisher đồng nhất.

### V15-N2 — H-K0 không đạt: tỉ trọng gradient token 0 của k/v phụ thuộc họ mô hình
- **Bằng chứng:** R² log-cộng tính 0.95–0.97 và var hàng/cột 0.04–0.07 ở cả 4 mô hình (Kronecker đạt), nhưng tỉ trọng g token 0 (k, v): Llama-3-8B 0.46, Qwen2.5-3B 0.22, Qwen3-4B-Base 0.76, Qwen3-1.7B-Base 0.85. Ở v_proj, xấp xỉ tách được đánh giá thấp thiệt hại khoảng 11 lần (Llama-3-8B).
- **Hàm ý:** "tách sink" chỉ đáng làm cho v_proj và họ Qwen3.

### V15-N3 — E07 lát cắt sớm: H-RS chưa có tín hiệu dương
- **Bằng chứng:** Qwen3-4B W3g128: calib C4 tier thua 9–13 điểm GSM8K; calib GSM8K hai phương pháp ngang nhau (87.6–89.9%), nhưng PPL WikiText của tier tệ hẳn (23–25 so với 17–18).
- **Hàm ý:** đúng tiêu chí kill nếu lặp lại ở Qwen3-8B/R1-Distill; liên quan V15-N1.

### V15-N4 — Tính cộng tính của proxy Fisher×E gãy ở Qwen3-4B-Base W3g128 seed 0
- **Bằng chứng (D15, `RESULTS_V16.md`):** Spearman giữa dự đoán Fisher×E và log PPL đo được, tính trên 10 phân bổ cùng job: Llama-3-8B 0.81–0.90, Qwen2.5-3B 0.90–0.95, Qwen3-4B-Base W2g64 0.55/0.93/0.95, Qwen3-4B-Base W3g128 **0.01**/0.84/0.88.
- **Hàm ý:** ở Qwen3, proxy có lúc không xếp hạng nổi các phân bổ. Nguyên nhân có thể là phương sai của ước lượng Fisher theo seed calib, không chỉ lệch miền. Wave 2 (D1–D10) kiểm định giả thuyết này.
