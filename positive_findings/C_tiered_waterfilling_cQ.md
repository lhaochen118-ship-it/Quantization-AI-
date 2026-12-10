# Kết quả dương — Hướng C: Tiered Waterfilling → c_Q

> Định dạng: [`README.md`](README.md). Tổng: 7 mục.

> Hướng C: giả thuyết gốc Tiered Waterfilling bị bác, nhưng E1/E4 tìm ra nguyên nhân chính của vách 2 bit là hao hụt của lưới lượng tử fixed-rate (c_Q ≈ 1.1 bit ở 2 bit), gỡ được ~0.45 bit bằng MSE-clip và ~0.55 bit bằng lưới LUT Lloyd.
> Công thức D_unif dự đoán méo dạng GPTQ theo layer rất tốt (Spearman 0.96–0.99); Haar rotation giúp ở mọi mức bit. Số liệu từ Qwen3-0.6B/1.7B, Llama-3.2-1B, calib C4 128×2048, GPTQ g128, đến 10/12/2026.

### C-1 — Hao hụt vận hành của GPTQ-g128 so với giới hạn Gaussian rate-distortion là ~1.1 bit ở 2 bit, gấp ~15 lần phần cấp phát bit
- **Bằng chứng:** E1 3 model, median ½log2(D_meas/D_ideal), rot none: Qwen3-0.6B 1.10/0.84/0.74 bit ở b2/b3/b4; Qwen3-1.7B 1.16/0.92/0.81; Llama-3.2-1B 1.11/0.85/0.74 (Haar: 1.05–1.06 ở b2). So với khoảng AM/GM chỉ 0.03–0.19 bit.
- **Độ tin cậy:** cao (3 model, nhất quán, phân vị p10–p90 hẹp, vd [1.06,1.18]).
- **Hàm ý:** vách 2–3 bit do lưới lượng tử (c_Q), không do cấp phát — đây là lý do pivot hướng C sang c_Q.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §3.2; `experiments/direction_c/report.md` (E1 các model, "Operational loss")

### H-A2 — Công thức D_unif = n·m·AM·2^(−2b)/tr(WHWᵀ) dự đoán méo dạng GPTQ theo layer
- **Bằng chứng:** Spearman giữa các linear (rot none), GPTQ b2/b3/b4: Qwen3-0.6B 0.99/0.99/0.99; Qwen3-1.7B 0.98/0.97/0.96; Llama-3.2-1B 0.98/0.97/0.97. Với RTN thấp hơn: 0.80–0.91.
- **Độ tin cậy:** cao (3 model, 112–196 linear mỗi model).
- **Hàm ý:** dùng D_unif làm proxy rẻ cho độ nhạy theo layer khi chọn bit/kiểm tra.
- **Nguồn:** `experiments/direction_c/report.md` (bảng H-A2); `handoff/HANDOFF_RESEARCH.md` §3.2

### C-2 — Chọn scale theo MSE gỡ ~0.45 bit và lưới LUT (mức Lloyd) gỡ ~0.55 bit trong ~1.1 bit hao hụt ở 2 bit
- **Bằng chứng:** E4 Qwen3-0.6B, 28 layer, median loss (bit) rot none b2: GPTQ min-max 1.10, MSE-clip 0.62, LUT 0.55, Lloyd floor 0.46, RTN min-max 1.79. Haar b2: min-max 1.05, MSE-clip 0.58, LUT 0.48 (sát floor 0.46). b3/b4 tương tự (LUT 0.56/0.53 none, 0.49/0.46 haar). Ở 3–4 bit GPTQ-LUT thấp hơn Lloyd floor Gaussian vì trọng số không Gaussian (floor là tham chiếu, không phải cận dưới).
- **Độ tin cậy:** trung bình (1 model đủ 28 layer; Qwen3-1.7B và Llama-3.2-1B đang chạy; chưa có PPL tuần tự cho MSE-clip/LUT).
- **Hàm ý:** vách 2 bit chủ yếu do scale min-max + sàn scalar fixed-rate; cần PPL tuần tự để xem đóng được bao nhiêu phần vách.
- **Nguồn:** `experiments/direction_c/report.md` (E4); `handoff/HANDOFF_RESEARCH.md` §3.5; `experiments/direction_c/HANDOFF_C.md`

### C-3 — Haar rotation giảm méo dạng GPTQ ở 98–100% linear mọi mức bit và cải thiện PPL mạnh ở 3–4 bit
- **Bằng chứng:** E1: rotation giúp 98/100/100% (Qwen3-0.6B), 99/100/100% (Qwen3-1.7B), 100/100/100% (Llama-3.2-1B) ở b2/b3/b4; median Δ −0.07 đến −0.32 bit. E2 PPL WikiText-2 Qwen3-0.6B g128: b3 53.76 → 35.02, b4 26.00 → 22.27 (FP 20.953).
- **Độ tin cậy:** cao cho méo dạng (3 model); trung bình cho PPL (1 model, 1 seed rotation).
- **Hàm ý:** luôn dùng rotation làm baseline mạnh cho mọi so sánh c_Q.
- **Nguồn:** `experiments/direction_c/report.md` (Rotation effect, E2); `handoff/HANDOFF_RESEARCH.md` §3.2, §3.4

### C-4 — GPTQ thắng RTN theo méo dạng từng layer ở 100% linear và theo PPL ở 3 bit
- **Bằng chứng:** E1: GPTQ < RTN ở b2 và b3 cho 100% linear trên cả 3 model (rot none). E2 Qwen3-0.6B: GPTQ b3 PPL 53.76 vs RTN b3 103.09. (Ngoại lệ ở b4 — xem negative C-14.)
- **Độ tin cậy:** cao cho méo dạng, trung bình cho PPL.
- **Hàm ý:** GPTQ là baseline đúng; bất thường b4 cần giải thích riêng.
- **Nguồn:** `experiments/direction_c/report.md`; `handoff/HANDOFF_RESEARCH.md` §3.4

### C-5 — Tiered {0,2,3,4} ở R=2.5 có lợi nhỏ so với time-sharing b2/b3
- **Bằng chứng:** E3 Qwen3-0.6B 28 layer, per-linear non-sequential: tier0234_meas R=2.5 median Δ −0.071 bit [−0.262,+0.017], 87% linear cải thiện, Δ trên tổng méo −0.177 bit; R=2.14: −0.014, 60%, −0.139. Lợi tối đa ~0.06–0.18 bit.
- **Độ tin cậy:** trung bình (1 model, chưa có PPL tuần tự cho {0,2,3,4}).
- **Hàm ý:** lợi có thật nhưng quá nhỏ cho một bài; chỉ dùng như kết quả phụ.
- **Nguồn:** `experiments/direction_c/report.md` (E3 28 layers); `handoff/HANDOFF_RESEARCH.md` §3.3

### C-6 — Code GPTQ/eval khớp số công bố
- **Bằng chứng:** FP PPL WikiText-2 ctx 2048: Qwen3-0.6B 20.953, Qwen3-1.7B 16.670, Llama-3.2-1B 9.750 (WaterSIC báo 9.76); GPTQ fp64 khớp IST-DASLab tới 1e-10; `test_cq.py` 17 test.
- **Độ tin cậy:** cao.
- **Hàm ý:** kết quả E1–E4 dựa trên pipeline đã kiểm chứng; dataset token tái dùng `nhatlong1103/cq-ptq-tokens`.
- **Nguồn:** `experiments/direction_c/HANDOFF_C.md`; `handoff/HANDOFF_RESEARCH.md` §3.4, §5
