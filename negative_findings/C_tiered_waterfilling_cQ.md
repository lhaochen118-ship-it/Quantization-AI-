# Kết quả âm / null — Hướng C: Tiered Waterfilling → c_Q

> Định dạng: [`README.md`](README.md). Tổng: 10 mục.

> Giả thuyết gốc Tiered Waterfilling / R_crit bị bác bằng số: R_crit chỉ 0.38–0.48 bit (dưới cổng dừng 1 bit), khoảng AM/GM 0.03–0.19 bit, không có đảo chiều rotation, tầng phần cứng {0,2,4,8} không thắng và sụp PPL.
> Trong góc c_Q: tràn biên do error feedback không đáng kể, scale theo feedback không giúp, GPTQ b4 tệ hơn RTN b4 (chưa giải thích), phần chọn scale đã bị 2609.37416 chiếm.

### C-7 — R_crit < 1 bit: vách 2–3 bit không do waterfilling cắt cột (cổng dừng kích hoạt)
- **Bằng chứng:** E1, R_crit q05 (5% cột bị 0 bit) median rot none → haar: Qwen3-0.6B 0.48 → 0.32, Qwen3-1.7B 0.42 → 0.30, Llama-3.2-1B 0.38 → 0.27 bit; ngưỡng dừng định trước 1 bit. zero-frac@2 = 0.00.
- **Độ tin cậy:** cao (3 model, cổng preregister).
- **Hàm ý:** dừng giả thuyết vách Tiered Waterfilling; Long chọn pivot sang c_Q (08:46 UTC 10/12).
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §3.1–3.2; `experiments/direction_c/report.md`; `experiments/direction_c/HANDOFF_C.md`

### C-8 — Lợi tối đa của cấp phát bit giữa cột (½log2 AM/GM của phổ SIC) chỉ 0.03–0.19 bit
- **Bằng chứng:** median none → haar: Qwen3-0.6B 0.08 → 0.05, Qwen3-1.7B 0.19 → 0.04, Llama-3.2-1B 0.13 → 0.03 bit.
- **Độ tin cậy:** cao (3 model).
- **Hàm ý:** cấp phát bit theo cột không phải nơi có lợi lớn ở LLM nhỏ; tập trung vào lưới lượng tử.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §3.2; `experiments/direction_c/report.md`

### C-9 — Không có đảo chiều rotation (Hệ quả 3 bị bác)
- **Bằng chứng:** Haar rotation giảm méo dạng ở 98–100% linear ở mọi mức bit, kể cả 2 bit và cả các linear dưới R_crit (n=1–3, median −0.33 đến −0.63 bit). Dự đoán "dưới R_crit rotation có hại" không xảy ra.
- **Độ tin cậy:** cao (3 model).
- **Hàm ý:** bỏ claim đảo chiều; nguyên lý này lại đã được chứng minh ở Great Inversion 2608.25188.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §3.1–3.2, §3.6; `experiments/direction_c/report.md` (Rotation effect)

### C-10 — R_crit và AM/GM dự đoán méo dạng từng layer kém
- **Bằng chứng:** Spearman với méo dạng GPTQ b2 (rot none): R_crit q05 0.41 (Qwen3-0.6B), 0.35 (Qwen3-1.7B), −0.01 (Llama-3.2-1B); AM/GM bits 0.16, −0.22, −0.32; gap@2 0.16, −0.21, −0.33. So với D_unif 0.98–0.99.
- **Độ tin cậy:** cao.
- **Hàm ý:** không dùng R_crit làm chỉ báo độ nhạy layer.
- **Nguồn:** `experiments/direction_c/report.md` (bảng H-A2)

### C-11 — Tầng phần cứng {0,2,4,8} (và {2,4,8}) không thắng 2 bit đều; ở 3.15 bit tệ hơn rõ
- **Bằng chứng:** E3 Qwen3-0.6B 28 layer: tier0248 R=2.5 median Δ +0.010 bit (43% cải thiện); R=3.15 median Δ +0.600 [+0.200,+0.691], 3–4% cải thiện, Δ tổng +0.37 bit; tier248 R=3.15 +0.600. Tầng 0 vô ích theo HANDOFF_C (down_proj/o_proj dùng tầng 0 nhiều nhất: 94/80 cột ở R=2.5).
- **Độ tin cậy:** cao (1 model nhưng nhất quán meas/model).
- **Hàm ý:** bỏ ý tưởng tầng {0,2,4,8} + hoán vị channel làm đóng góp.
- **Nguồn:** `experiments/direction_c/report.md` (E3); `handoff/HANDOFF_RESEARCH.md` §3.3; `experiments/direction_c/HANDOFF_C.md`

### C-12 — Tiered {0,2,4,8} sụp PPL khi lượng tử tuần tự, tệ hơn cả GPTQ 2 bit
- **Bằng chứng:** E2 Qwen3-0.6B WikiText-2: Tiered {0,2,4,8} @2.13 bit PPL 96393 vs GPTQ b2 50763 (none) / 31577 (haar); FP 20.953.
- **Độ tin cậy:** trung bình (1 model, 1 lần chạy).
- **Hàm ý:** xác nhận kết quả per-layer E3 ở mức end-to-end.
- **Nguồn:** `experiments/direction_c/report.md` (E2); `handoff/HANDOFF_RESEARCH.md` §3.4

### C-13 — GPTQ g128 2 bit sụp hoàn toàn trên Qwen3-0.6B, kể cả có Haar rotation
- **Bằng chứng:** PPL WikiText-2 GPTQ b2 50763 (none), 31577 (haar) vs FP 20.953.
- **Độ tin cậy:** trung bình (1 model).
- **Hàm ý:** 2 bit min-max không dùng được; đo lại với MSE-clip/LUT (đang chạy).
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §3.4; `experiments/direction_c/report.md`

### C-14 — Bất thường: GPTQ b4 có PPL tệ hơn RTN b4 trên Qwen3-0.6B
- **Bằng chứng:** GPTQ g128 b4 PPL 26.00 vs RTN g128 b4 25.69, dù méo dạng từng layer của GPTQ thấp hơn 3.4× và GPTQ thắng RTN ở 100% linear. Giả thuyết: calib C4 lệch WikiText (overfit calib) hoặc lan truyền lỗi tuần tự; đối chứng Llama-3.2-1B và PPL C4 (`e2c4-*`) đang chạy.
- **Độ tin cậy:** thấp (1 model, 1 seed, chưa kiểm chứng).
- **Hàm ý:** phải giải thích trước khi dùng PPL tuần tự làm bằng chứng cho c_Q.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §3.4; `experiments/direction_c/HANDOFF_C.md`

### C-15 — Tràn biên do error feedback của GPTQ không đáng kể; scale "feedback-aware" không giúp
- **Bằng chứng:** E4 Qwen3-0.6B: clamp chỉ 0.04–0.12% phần tử (var inflation 1.00–1.13); feedback-aware MSE 0.65 vs MSE-clip 0.62 bit ở b2 none (haar 0.61 vs 0.58); feedback-aware min-max 1.12 vs 1.10.
- **Độ tin cậy:** trung bình (1 model đủ 28 layer).
- **Hàm ý:** thành phần (ii) "tràn biên do feedback" trong phân rã c_Q gần bằng 0; không đầu tư phương pháp scale theo feedback.
- **Nguồn:** `experiments/direction_c/report.md` (E4); `handoff/HANDOFF_RESEARCH.md` §3.5

### C-16 — Novelty hướng C hẹp: phần chọn scale c_Q đã bị chiếm, R_crit đã bị bác, tầng/waterfilling đã có
- **Bằng chứng:** 2609.37416 nghiên cứu chọn scale GPTQ 2–3 bit; QTIP, NestQuant làm lưới không đều/trellis; WaterSIC 2603.04956 (waterfilling theo cột, dead column); PolyQ 2607.14618 gần trùng Tiered (tầng {2,3,4,8,16}, hoán vị + kernel CPU); Great Inversion 2608.25188 (đảo chiều rotation); 2611.01669 (rotated GPTQ cách WaterSIC 0.04 bit). Chưa thấy bài tách hao hụt theo error feedback.
- **Độ tin cậy:** trung bình (đọc full text phần lớn; 2604.19884 chỉ đọc abstract).
- **Hàm ý:** c_Q nhiều khả năng chỉ đủ cho phân tích/negative result; quyết định đóng hay giữ C sau khi có PPL.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §3.5–3.6; `experiments/direction_c/HANDOFF_C.md`
