# Kết quả dương — tier quant V15 (Master Plan V10.0, wave 1)

Số liệu đầy đủ: `experiments/qlab_docs/RESULTS_V15.md`, `experiments/results_v15.json`, thư mục `experiments/results/v15-*`.

### V15-P1 — E00: pipeline tái lập chính xác số V12
- **Bằng chứng:** Llama-3-8B W3g128 seed 0: GPTQ 10.4147, tier_row_fisher_234 7.8008, trùng 4 chữ số với `v13-l3b8-w3g128-slim-s0`.
- **Độ tin cậy:** cao. **Nguồn:** `results/v15-wq-l8-w3g128-s0`.

### V15-P2 — K1 và H-CTL đạt: Fisher theo hàng mang thông tin thật, rõ nhất ở 2 bit
- **Bằng chứng:** 6 ô × 3 seed. Tier thắng ctl_random/ctl_shuffled (p_Holm < 0.01) ở ≥ 5/6 ô. Shuffled giữ 18–39% lợi, random 7–17% ở Llama-3-8B và Qwen2.5-3B. Lợi tier: Llama-3-8B W2g64 −0.91 nats (PPL 185 → 74), Qwen2.5-3B W2g64 −0.49 (61.5 → 37.7).
- **Độ tin cậy:** cao. **Hàm ý:** claim "Fisher-weighted row allocation" đứng được trước đối chứng xáo trộn.

### V15-P3 — K2-a đạt: tier thắng 4 quy tắc phân bổ khác cùng backend, cùng byte
- **Bằng chứng:** số ô thắng (p_Holm < 0.05)/6: H-MSE 6, salience 6, outlier 5, closed-form 4^−b 4. Quy tắc cục bộ không trọng số (H-MSE, salience) sụp (PPL 52–66 ở Llama-3-8B W3g128) vì dồn bit cho layer cuối có activation lớn.
- **Độ tin cậy:** cao cho "cùng khung"; các đối thủ là "-like", không tái lập toàn phần. Cần thêm đối chứng chuẩn hoá theo layer.

### V15-P4 — H-BE2 (Llama-3-8B): tập bit dịch lên {3,4,5,6} thắng GPTQ ở W4
- **Bằng chứng:** 3 seed, ΔNLL −0.0133 [−0.0147, −0.0119], PPL 6.544 → 6.458. {2,3,4} hoà (+0.0000). Qwen3-4B-Base đang chờ.

### V15-P5 — E17: engine offload cho kết quả trùng tuyệt đối với chạy resident
- **Bằng chứng:** Llama-3-8B rot seed 0/1: PPL GPTQ và tier trùng 4 chữ số giữa resident và offload. Hàm ý: N15/N16 (70B) không do offload.

### V15-P6 — H-70B-S đạt (E02): tier thắng GPTQ ở Llama-3-70B seed 1 và 2
- **Bằng chứng:** PPL wt2 GPTQ → tier: s1 5,266 → 4,744 (ΔNLL −0,104); s2 5,230 → 4,512 (−0,148). Job `v15-l70-*`, `RESULTS_V15.md`.
- **Ý nghĩa:** lợi của tier giữ ở quy mô 70B (engine offload layered). Chưa chạy seqnorm trên 70B (việc tiếp, HANDOFF_V16 §5.3).

### V15-P7 — E19 (H-AO): tier thắng best-GPTQ ở mọi ô W3 đã có
- **Bằng chứng:** SmolLM2 10,89 → 10,19 (−0,066); Qwen3-1.7B 21,05 → 20,47 (−0,028); Llama-3.2-3B W3g64 15,84 → 9,59 (−0,498, 3 seed). Tổng hợp H-AO còn "pending" vì thiếu ô.

### V15-P8 — E09: "vách" flip top-1 giữa 2,5 và 3 bit
- **Bằng chứng:** Llama RTN flip 0,92 (2,5 bit) → 0,36 (3 bit); GPTQ 0,62 → 0,22–0,32. Trùng vùng tier có lợi nhất; D14 chưa có điểm GPTQ cùng bpw để khẳng định.
