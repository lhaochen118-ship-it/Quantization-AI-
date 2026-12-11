# PIPELINE V15 — triển khai kế hoạch Master Plan V10.0 (E00–E22) trên Kaggle

> Lập 10/12/2026. Nguồn thí nghiệm: `docs/master_plan_v10/06_experiments.md` (20 trường mỗi thí nghiệm).
> Quy tắc bắt buộc: `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`, `quy_tac_toi_uu/` (T1–T7), `experience_*` (QL-*).
> Token Kaggle chỉ đi qua biến môi trường của từng lệnh (`QLAB_ACC_ENV`), **không** nằm trong file nào.

## 0. Tài nguyên thực tế (đo 10/12, 15:40 UTC)

| Nhóm | Tài khoản | GPU | Ghi chú |
|---|---|---|---|
| R (RTX) | acc04, acc05, acc07, acc08, acc09, acc10, acc11, acc12 | RTX PRO 6000 (96 GB) — đã vào `generalist-gaming-agent` | **Không** tài khoản nào có L4 (`gemma-4-developer-agent` = False), nên vòng L4 bị loại tự động (EXCLUDE) |
| T (T4) | acc01, acc02 (T4-only theo quy tắc), acc03, acc06 (không có grant) | T4 ×2, có internet | Job `t4_ok` + job cần internet |
| D (dataset) | acc13 | — (hết quota) | Chủ dataset public `qlab-assets`, `qlab-shared-v14`, `qlab-shared-v15` (T5) |

- Quota: R ≈ 8 × 30 = 240 GPU-h, T ≈ 110 GPU-h; **làm mới 12/12 00:00 UTC** (≈ 32 h nữa) → quota chưa dùng trước mốc này bị mất. Ưu tiên tuyệt đối: có job chạy trên 16 slot RTX trong vài giờ tới.
- CPU: 13 × 5 = 65 phiên CPU Kaggle (staging, phân tích). CPU Claude chỉ để điều phối, test, dựng kernel.

## 1. Nguyên tắc tối ưu thời gian của pipeline

1. **Không có cổng chặn cứng ở tầng 0.** E00 (tái lập V14) được gộp vào job đầu tiên của E01 (Llama-3-8B W3g128 seed 0 có sẵn `gptq`, `gptq_noact`, `tier_row_fisher_234`). Một bộ kiểm tự động so số với `results_v14.json` ngay khi job xong; trượt thì dừng các job cùng họ chưa chạy (không giữ hàng đợi chờ).
2. **Một job = một (mô hình, ô, seed), mọi biến thể dùng chung pass 1 + Fisher** (QL-B7). Các biến thể của E01 (đối chứng), E03 (tập bit), E20(a) (quy tắc phân bổ) chỉ khác ở bước phân bổ → thêm vào cùng job thay vì job riêng. Tiết kiệm ≈ 60% GPU-h so với chạy riêng.
3. **`job_multi`**: 3 seed của cùng (mô hình, ô) chạy song song trong một phiên RTX 96 GB (QL S11, trùng từng bit với chạy riêng). Mỗi phiên tốn ≈ 15 phút khởi động, nên gom việc là bắt buộc.
4. **Tái sử dụng kết quả đã có**: SliM-LLM (V13/V14, cùng seed, cùng calib) không chạy lại; chỉ chạy lại GPTQ/tier để có NLL theo cửa sổ ghép cặp và để kiểm E00.
5. **Staging trên CPU Kaggle, song song**: trọng số Llama/Qwen2.5 (không được đăng public) → kernel private trên từng tài khoản R (5 slot CPU mỗi tài khoản). Model Apache (Qwen3) lấy từ dataset public sẵn có.
6. **Đẩy job theo luồng (streaming), không theo đợt**: job nào đủ điều kiện (tài sản sẵn, phụ thuộc đạt) là đẩy ngay vào slot trống; tầng sau mở tự động khi cổng của tầng trước được đánh giá.
7. **Theo dõi bằng lịch đánh thức** (`send_later`), khoảng cách theo thời gian job thật; không poll trong turn.

## 2. Bản đồ thí nghiệm → họ job

| Họ job | Thí nghiệm | Mô hình | Ô | Seed | Phần cứng | Phụ thuộc |
|---|---|---|---|---|---|---|
| `v15-wq` | E00 + E01 + E20(a) | Llama-3-8B, Qwen2.5-3B, Qwen3-4B-Base | W3g128, W2g64 | 0, 1, 2 | RTX, multi 3 seed | tài sản |
| `v15-w4` | E03 (pha GPU) | Llama-3-8B, Qwen3-4B-Base | W4g128, 𝓑 ∈ {234, 345, 3456} | 0, 1, 2 | RTX | tài sản |
| `v15-ao` | E19 | SmolLM2-1.7B, Qwen3-1.7B, Llama-3.2-3B | W2g64, W3g64; tier act/noact | 0, 1, 2 | T4 (fp16, internet) | — |
| `v15-kd` | E04 | Llama-3-8B, Qwen2.5-3B, Qwen3-4B-Base (RTX); Phi-3.5-mini (T4) | không lượng tử | 0, 1 | RTX / T4 | tài sản |
| `v15-kv` | E11 | Llama-3-8B, Qwen2.5-3B (RTX); Qwen3-1.7B-Base (T4) | K-only, V-only, 2/3 bit, 10 quantizer | 0 | RTX / T4 | tài sản |
| `v15-aw` | E17 | Llama-3-8B (offload vs không; AWQ ± clip; rotation 2 seed) | W3g128 | 0, 1 | RTX | tài sản |
| `v15-l70` | E02 | Llama-3-70B | W3g128 + zero-shot | 1, 2 | RTX (offload) | 70B staging (10 phần/tài khoản) |
| `v15-mg` | E08, E09 | Qwen3-1.7B, Qwen3-4B, Llama-3-8B-Instruct | {RTN, GPTQ, tier} × {W2g64, W3g128, W4g128}, b-sweep | 0, 1 | RTX / T4 | tầng 1b |
| `v15-tts` | E18 | Qwen3-1.7B | W3g128, K seed calib | — | T4 | tầng 1b |
| `v15-rl` | E21 | cặp Qwen3-0.6B-Base↔Qwen3-0.6B; R1-Distill-1.5B↔DeepScaleR-1.5B | W3/W4 RTN/GPTQ | 0, 1 | T4 | tầng 1b |
| tầng 2 | E05, E06, E07, E10, E12, E13, E14, E15, E16, E20(b), E22 | theo §VI.5 | | | | cổng K1–K7 |

### 2.1 Biến thể mới trong `job_wq` (đều dùng chung E_r(b), Fisher, GPTQ backend và sổ byte)

| Biến thể | Thí nghiệm | Định nghĩa |
|---|---|---|
| `ctl_random_234` | E01 (a) | Giữ nguyên histogram bit của `tier_row_fisher_234` trong từng ma trận, gán hàng ngẫu nhiên (seed của job) |
| `ctl_shuffled_234` | E01 (b) | Hoán vị ngẫu nhiên f_r trong mỗi ma trận rồi giải knapsack |
| `ctl_module_234` | E01 (c) | Một mức bit cho mỗi loại module (q, k, v, o, gate, up, down) trên toàn mô hình; knapsack trên 7 nhóm, bit thừa không dùng (bpw ≤ ngân sách, báo cáo bpw thật) |
| `ctl_oracle_234` | E01 (d) | Fisher tính trên chính các cửa sổ WikiText-2 test (cận trên "gian lận") |
| `tier_layer_fisher_234` | E01 (phụ) | Một mức bit cho mỗi ma trận (độ hạt ma trận) |
| `rule_hmse_234` | E20(a) FIGFLEX-like | D_r(b) = sai số đầu ra theo Hessian (không có Fisher đầu ra) |
| `rule_closedform_234` | E20(a) BAQ-like | D_r(b) = f_r · E_r(3) · 4^{−(b−3)} (mô hình R-D, không đo) |
| `rule_salience_234` | E20(a) MixLLM-like | D_r(b) = (Σ_j W_rj² H_jj) · 4^{−b} |
| `rule_outlier_234` | E20(a) CLAQ-like | D_r(b) = (max_j |W_rj| / rms(W_r))² · ‖W_r‖² · 4^{−b} |
| `tier_row_fisher_345`, `_3456`, `_2345` | E03 | Tập bit dịch lên; cần đường cong E ở 5, 6 bit (`extra_tiers`) |

Mọi biến thể assert bpw ≤ ngân sách. Tên "-like" nghĩa là **quy tắc phân bổ** của phương pháp đó cài trong cùng khung (cùng backend GPTQ, cùng sổ byte), không phải tái lập toàn phần; điều này được ghi rõ trong protocol.

## 3. Thứ tự đẩy (luồng)

```
t=0   CPU: staging llama3-8b, qwen25-3b trên 8 tài khoản R (16 kernel); 70B p0..p9 trên 2 tài khoản R (20 kernel);
           qlab-shared-v15 (pretok Qwen3, dữ liệu E07/E08) trên acc13.
      GPU T4: v15-ao (E19), v15-kv Qwen3-1.7B-Base, v15-kd Phi-3.5 — không cần staging (internet).
      GPU RTX: v15-wq / v15-w4 / v15-kd / v15-kv cho Qwen3-4B-Base (dataset public, chạy được ngay).
t≈1h  Staging 8B/3B xong → v15-wq, v15-w4, v15-kd, v15-kv, v15-aw cho Llama-3-8B, Qwen2.5-3B.
t≈3h  Staging 70B xong → v15-l70 (2 seed, 2 tài khoản).
t≈2–4h Kết quả đầu tiên → kiểm E00 tự động; tầng 1b (v15-mg, v15-tts, v15-rl) được đẩy khi code xong.
Sau K1/K2/K4/K5/K6: mở tầng 2 theo bảng §VI.4.
```

## 4. Phân tích và cổng

- `analyze_v15.py`: ΔNLL ghép cặp (bootstrap 10k), Holm theo họ, gộp seed DerSimonian–Laird, W/T/L; sinh `RESULTS_V15.md` và cổng K1 (E01), K2-a (E20a), H-BE (E03), H-AO (E19), H-K0 (E04), H-C1 (E11), H-AW (E17), H-70B-S (E02).
- Protocol khoá: `PROTOCOL_V15.md` (commit **trước** job đầu tiên).
- Mỗi kết quả mới: cập nhật `positive_findings/` / `negative_findings/`, lỗi mới vào `experience_faults/`.
