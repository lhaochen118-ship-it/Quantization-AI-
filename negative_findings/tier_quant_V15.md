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

### V16-N1 — Loại token sink khỏi Fisher (skip1/skip4) làm HẠI trên Qwen3
- **Bằng chứng (D3):** khoảng tier→oracle đã lấp: Qwen3-4B W3 −0,21/−0,24, Qwen3-1.7B −2,1/−2,6. Riêng Qwen2.5 có lợi nhẹ.
- **Hàm ý:** tỉ trọng gradient lớn ở token 0 (V15-N2) là tín hiệu thật, không phải nhiễu. Gỡ "tách sink" khỏi danh sách biện pháp.

### V16-N2 — Định hình Fisher (f^α, co rút, winsorize, chỉ dùng trung bình ma trận) và Fisher vòng kín không tổng quát
- **Bằng chứng:** tierP__75 thắng trên Qwen3-4B W3 nhưng thua trên Qwen3-1.7B; tierS__50 và tierM thua phần lớn các ô; refish và refishgm thua tier ở 3/4 ô; kcal_234 thua ở Qwen3-1.7B (+0,045).
- **Hàm ý:** lỗi nằm ở nguồn dữ liệu của Fisher, không ở hình dạng phân phối của nó. Fisher trong ma trận có tín hiệu thật (tierM luôn thua), khẳng định lại K1.

### V16-N3 — Tập bit rộng hơn và cho tỉa hàng không sửa được seed xấu của Qwen3; SliM thắng tier ở seed đó
- **Bằng chứng:** Qwen3-4B W3 seed 0: {2,3,4} 11,13; 2345 14,12; 23456 15,35; 2348 16,93; SliM 9,24. Llama: 0234 (tỉa) 9,00 so với 234 là 7,80.

### V16-N4 — seqnorm không phải lúc nào cũng tốt hơn tier ở W2 (2 bit, cực thấp)
- **Bằng chứng (wave 4, PPL wt2):**
  - Llama-3-8B W2g64 seed 0: tier 51,9; seqnorm 74,3; MoM 59,0; GPTQ 123,9.
  - Qwen2.5-3B W2: 37,7 so với 38,1 (≈). Qwen3-1.7B-Base W2: 58,1 so với 57,8 (≈).
  - Qwen3-4B-Base W2 thì seqnorm thắng rõ (31,6 so với 37,4).
- **Hàm ý:** ở W2 trên Llama, những chuỗi có năng lượng gradient lớn mang tín hiệu thật. Hướng tiếp: nội suy giữa trung bình gộp và seqnorm (chuẩn hoá một phần, mũ β theo tổng năng lượng chuỗi), chọn β trên C4-val. Cần thêm seed cho Llama W2.
- **Kết quả GSM khác (D11):** Fisher GSM8K/mixgsm (không seqnorm) cho GSM8K dao động mạnh theo seed (67,6–83,8%) và PPL 18–19,6. `c4_true` dao động 57,9–81,6%. `c4_skip1` 63,4–74,0%, kém hơn GPTQ.

### V15-N5 — H-C1 không đạt theo tiêu chí chặt (E11), dù gần
- **Bằng chứng:** ρ(ΔNLL, TV attention) 0,83–0,98 so với ρ(ΔNLL, MSE key) 0,57–0,85; hỏng ở Qwen3-1.7B 2 bit (KL 0,77 < MSE 0,83).
- **Quy tắc:** chỉ số attention-TV là proxy tốt hơn MSE nhưng không thắng ở mọi ô; không viết như claim tuyệt đối.

### V15-N6 — H-AW không đạt: AWQ chạy offload lệch PPL so với resident (E17)
- **Bằng chứng:** awq +0,047% / tier-awq +0,343% (ngưỡng 0,1%); rotation trùng bit.
- **Quy tắc:** kết quả AWQ trên 70B/offload phải ghi chú sai lệch này; nguyên nhân nghi do thống kê kích hoạt thu theo lớp khi offload (chưa xác minh).

### V16-N5 — MoM và true_seqnorm hỏng trên Llama-3.2-3B W3 (seed 0)
- **Bằng chứng:** PPL MoM 15,07, true_seqnorm 17,03 so với seqnorm 11,28, tier 11,54, GPTQ 17,67 (T4 fp16). Chỉ `c4_seqnorm` ổn định trên mọi ô W3.
