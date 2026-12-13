# Cơ sở tri thức của phiên V1 → V2 → V3 (2026-12-12 → 2026-12-13)

- Mục đích: gom **mọi** thông tin hữu ích của phiên làm việc này để phiên sau tiếp tục được mà không phải hỏi lại. Gồm:
  - kết quả có số liệu;
  - quy ước kỹ thuật;
  - kinh nghiệm vận hành Kaggle;
  - mọi lỗi đã gặp và cách sửa;
  - giả thuyết, suy luận, câu hỏi mở;
  - hướng đi đề xuất.
- Quy tắc bảo mật:
  - Repo công khai, nên tài khoản chỉ ghi bằng alias.
  - Token và tên thật **không bao giờ** được ghi vào repo, log hay memory. Chúng chỉ nằm trong file secrets ở scratchpad (chmod 600).
  - Trước mọi commit phải chạy:
    ```bash
    git diff --cached | grep -Eic -f <scratchpad>/secrets/names_regex
    ```
    Kết quả phải là 0. Regex chứa tên thật, tiền tố token Kaggle và mẫu token HF.

Liên kết nhanh:
- Kế hoạch: [`../plan_v1`](../plan_v1) · [`../plan_v2/PLAN_V2.md`](../plan_v2/PLAN_V2.md) · [`PLAN_V3.md`](PLAN_V3.md).
- Nhật ký quyết định: [`../plan_v1/DECISION_LOG.md`](../plan_v1/DECISION_LOG.md) (D-V1-01..09) · [`../plan_v2/DECISION_LOG_V2.md`](../plan_v2/DECISION_LOG_V2.md) (D-V2-01..21) · [`DECISION_LOG_V3.md`](DECISION_LOG_V3.md).

---

## 1. Dòng thời gian (UTC)

| Thời điểm | Sự kiện |
|---|---|
| 12-12 sáng | Chủ dự án giao Plan V1 (zip) + 4 tài khoản Kaggle + token HF. Dựng plan_v1, `ops/kag.py`, W0 (repo audit, toán, prior-art, runtime) |
| 12-12 | W0-02 prior-art: SDV-KV trùng ~70–75%, FRHTQ trùng ~80%, nên **cả hai bị loại**; sóng 2–4 bị cắt (D-V1-03). Chỉ chạy falsifier SDV trên CPU để có hồ sơ |
| 12-12 ~15:50 | Chủ dự án: soạn V2 với hướng mới, chạy F1 song song; hướng dẫn chấp nhận giấy phép Llama 3.2. Sau đó: chạy tự động 8 h, tiết kiệm token, không giảm chất lượng |
| 12-12 15:55 | D-V2-01: V2 = A (Pareto byte-exact, F2) ‖ B (định luật tương quan theo token của lỗi KV). Trần 36 GPU-h |
| 12-12 16:17 | Thêm 2 tài khoản GPU (v1acc5, v1acc6). Luật mới: chạm giới hạn 5 h thì tạm dừng, reset thì tự chạy tiếp |
| 12-12 16:24 | Probe RTX chạy được (chờ hàng đợi ~85 phút) |
| 12-12 17:25–18:20 | B0 xong 3 mô hình; B2 (phía K) bị bỏ |
| 12-12 17:53 | Staging F2 xong, đẩy F2 eval (RTX, v1acc6) |
| 12-12 19:20 | B1 v1 hỏng (hub kernels), sửa rồi đẩy lại |
| 12-12 21:25 | **G-B1 TRƯỢT**; đăng ký trước R1 (D-V2-17) |
| 12-12 23:20 | **R1 PASS** |
| 12-12 23:45 | Kiểm prior-art cho R1: trùng ~15% |
| 12-13 00:20 | B0 Qwen3.5-2B: ρ 1.74 |
| 12-13 01:20 | F2 xong (19 checkpoint, 18482 s). Tổng kết V2. Tắt scheduled task hằng giờ |
| 12-13 | Chủ dự án: soạn V3 (dither trên mô hình lai) + đổ toàn bộ tri thức lên repo (file này) |

GPU đã dùng: ≈ 6.3 GPU-h trên trần 36 (F2 5.1, B1 0.6, R1 0.5, phần còn lại là probe và các lần khởi động lỗi).

---

## 2. Kết quả có số liệu

### 2.1 V1 (SDV-KV sigma-delta cho V cache; FRHTQ phân bổ finite-rate)
- Cả hai bị loại vì prior-art (W0-02): SDV ~70–75%, FRHTQ ~80%.
- Falsifier SDV (CPU, `plan_v1/w2/W2-SDVF/`). Luật hồi sinh trượt trên cả 3 mô hình:
  - Qwen3-1.7B:
    - Tỉ số 2-bit SD/RTN 1.256 (SD tệ hơn).
    - Tỉ trọng khối lượng (mass share) 3.3%.
    - Chỉ 1.6% số hàng có ρ₁ ≥ 0.68.
    - SDV-β 0.979.
  - Qwen3.5-4B: 0.982; mass share 42.7%; 3/4-bit 1.18 / 1.25.
  - Llama-3.2-3B: 1.187 / 1.156 / 1.15.
- Suy luận:
  - Sigma-delta theo token chỉ có lợi khi lỗi tương quan dương mạnh giữa các token liền kề. Trên mô hình dense thì điều đó không xảy ra.
  - Riêng Qwen3.5-4B có mass share cao (42.7%). Đây là **dấu hiệu đầu tiên** cho thấy mô hình lai khác biệt, và dẫn tới hướng B của V2.

### 2.2 F1: kiểm toán byte chỉ từ header (30 checkpoint Llama-3.1-8B-Instruct; `plan_v2/f1/`)
- Nhãn "4-bit" trải từ **3.999 bpw (EXL2) đến 4.798 bpw (Q4_K_M)** trên lớp linear, và **4.42–6.00 bpw** trên toàn mô hình.
- bpw lớp linear:

  | Định dạng | bpw | Định dạng | bpw |
  |---|---|---|---|
  | GPTQ | 4.165 | AQLM 1x16 | 2.272 |
  | AWQ | 4.156 | AQLM 2x8 | 2.005 |
  | NVFP4 | 4.5 | QTIP | 2.006 |
  | HQQ | 4.5 | AutoRound-2b | 2.568 |
  | MXFP4 | 4.25 | GGUF Q2_K | 2.942 |
  | bnb nf4 | 4.127 | IQ2_M | 2.697 |
  | unsloth-dynamic | 4.427 | Q3_K_M | 3.844 |
  | | | IQ4_XS | 4.274 |
  | | | Q4_K_S | 4.536 |

- Kiểm tra sanity: BF16 = 16.0000.
- Q4_0_4_4 không đọc được (thư viện gguf không hỗ trợ ggml type 31).
- AutoAWQ g64 toàn mô hình là 7.94 bpw, vì các tensor không phải linear giữ độ chính xác cao.
- Gate PASS.

### 2.3 Quy ước dequantizer (đã kiểm trên o_proj layer 0 thật so với BF16; `plan_v2/f2/dequant.py`)
- **GPTQ:**
  - qweight đóng gói theo chiều vào; zeros +1 (bản v1).
  - Hỗ trợ 2-bit qua tham số bits.
- **AWQ:** thứ tự đảo [0,4,1,5,2,6,3,7].
- **NVFP4:**
  - modelopt dùng scale × scale_2.
  - compressed-tensors dùng scale / global_scale.
  - E2M1: nibble thấp là phần tử chẵn.
- **MXFP4 (FP-Quant):**
  - Scale E8M0 là 2^(e−127), và **phải chia 3**. Theo fp_quant 0.3.2 linear.py L196: "abs_max quantization implicitly multiplies by 3.0".
  - Trọng số nằm trong miền Hadamard (khối 32), nên phải áp W @ H.
- **bnb nf4:** nibble cao trước; absmax lồng nhau.
- **HQQ 4bit_u8:** hai nửa theo chiều 0.
- **AQLM:**
  - codes % 2^nbits, cộng các codebook rồi nhân scales.
  - Tương đương `aqlm.utils`.
  - Sai số tương đối cao là do PV-tuning, không phải bug.
- **GGUF:**
  - Tự viết parser header, vì GGUFReader hỏng trên file bị cắt (chỉ tải phần header).
  - Hoàn tác hoán vị q/k của llama.cpp:
    ```python
    w.reshape(n_head, out//n_head//2, 2, in).transpose(1, 2)
    ```
- rel / cos đo được:

  | Định dạng | rel / cos | Định dạng | rel / cos |
  |---|---|---|---|
  | gptq | 0.149 / 0.989 | autoround-2b | 0.366 / 0.933 |
  | gptq-redhat | 0.151 | awq | 0.106 |
  | gptq-mc | 0.183 | awq-gs64 | 0.100 |
  | autoround-4b | 0.117 | nvfp4 | 0.095 / 0.088 |
  | bnb | 0.094 | hqq | 0.091 |
  | mxfp4 | 0.130 | AQLM 2x8 | 0.759 / 0.719 |
  | AQLM 1x16 | 0.617 / 0.814 | Q4_K_M | 0.076 |
  | IQ4_XS | 0.080 | IQ2_M | 0.147 (o_proj lưu dạng IQ3_S) |
  | Q2_K | 0.155 | | |

### 2.4 F2: Pareto byte-exact (19 checkpoint, RTX, 18482 s; `plan_v2/f2/F2_REPORT.md`)
- PPL wiki / c4 và KL c4:
  - bf16: 7.040 / 11.363.
  - Q4_K_M: 7.202 / 11.671, KL 0.0275.
  - Q4_K_S: 7.200 / 11.676.
  - IQ4_XS: 7.228 / 11.764.
  - gptq-hq 7.355; autoround-4b 7.376; awq 7.390.
  - nvfp4-nv 7.390 / 12.063; nvfp4-rh 7.317 / 11.895.
  - bnb-nf4 7.423; bnb-dyn 7.393; hqq 7.451; mxfp4 7.512; gptq-mc 7.715.
  - Q3_K_M 7.511; IQ2_M 9.071; Q2_K 9.371.
  - AQLM 1x16 9.324; AQLM 2x8 10.289.
  - autoround-2b 2101.95: nghi do bug dequant, đã loại khỏi phân tích.
- Luật đảo thứ hạng được cố định **trước** khi có kết quả (D-V2-15):
  - Mốc tham chiếu là thang GGUF (log PPL nội suy theo bpw), sau đó so phần dư ở cùng byte.
  - Kết quả theo đúng luật: 5 lần đảo.
- Phân tích 5 lần đảo:
  - AQLM ↔ Q2_K là **artifact**: thang GGUF 2-bit không đơn điệu (IQ2_M ít byte hơn mà tốt hơn Q2_K).
  - 3 lần đảo trên trục linear ở nhóm 4-bit, mỗi lần chỉ 1–2%:
    - nvfp4-nv so với AWQ: 1.3–1.4%;
    - nvfp4-nv so với bnb-nf4: 1.2–1.9%;
    - bnb-dyn so với bnb-nf4: 1.0–1.2%.
  - Mức 1–2% này ngang với nhiễu giữa hai bản phát hành cùng định dạng: hai bản NVFP4 lệch nhau 1.0% / 1.4%.
- Kết luận: GGUF k/i-quant thống trị mặt Pareto.
  - PPL 7.20–7.23 so với 7.32–7.72; KL 0.03 so với 0.06–0.12.
  - Trên toàn mô hình chúng dùng ít hơn 1.1–1.6 bpw.
  - Chúng "mua" chất lượng bằng độ chính xác hỗn hợp: 4.27–4.80 bpw ở lớp linear.
  - **Hướng A chỉ đáng làm một section protocol + tool, không đáng một bài phương pháp.**
- Đảo trên trục toàn mô hình chủ yếu do độ chính xác của embedding / lm_head (HF giữ BF16, GGUF lượng tử chúng).

### 2.5 B0: ρ_eff (CPU; `plan_v2/b0/`)
- Định nghĩa: ρ_eff = Σ_q ‖Σ_t a_qt e_t‖² / Σ_q Σ_t a_qt² ‖e_t‖².
  - ρ_eff = 1 nếu lỗi độc lập giữa các token.
- Thiết lập:
  - V: per-token, nhóm 128. K: per-channel, khối 128 token.
  - Dither subtractive gieo seed theo vị trí, 3 seed.
  - Ngữ cảnh 4096, 256 truy vấn.
  - Dữ liệu: 8 tài liệu LongBench dev nhúng sẵn (152456 ký tự).
- Kết quả chung: dither cho ρ pooled trong khoảng 0.9995–1.0008 ở mọi mô hình và số bit, khớp lý thuyết (=1). (Bản cũ ghi nhầm 1.000–1.007.) K linear / exact ở 4-bit là 0.998.

| Mô hình | ρV 2-bit | Đầu > 1.5 | V read-out dither/RTN 2/3/4-bit | K exact dither/RTN |
|---|---|---|---|---|
| Qwen3-1.7B | 1.053 | 2.7% | 0.962 / 1.004 / 1.011 | 1.13 / 1.21 / 1.23 |
| Llama-3.2-3B | 1.050 | 2.7% | 0.997 / 0.993 / 0.997 | 1.10–1.22 |
| Qwen3.5-4B (8 lớp attn × 4 KV head) | 2.014 | 25% | 0.652 / 0.897 / 0.989 | 1.07–1.09 |
| Qwen3.5-2B (12 đầu) | 1.742 | 16.7% | 0.735 / 0.932 / 0.976 | 0.997 / 1.04 / 1.05 |

- G-B0 PASS.
- B2 (nhánh K) bị bỏ: lỗi K không tương quan ở cả ba mô hình đầu, và dither làm read-out K chính xác **tệ hơn** 7–23%.

### 2.6 B1: PPL với KV lượng tử mô phỏng (RTX; `plan_v2/b1/`)
- Thiết lập:
  - Ngữ cảnh 2048, 128 cửa sổ wiki và c4.
  - Cấu hình: fp, K16V2, K2V2, K4V2, K3V3, K2V16.
  - So RTN với dither seed d0–d2.
- Kết quả K16V2, wiki / c4:
  - Qwen3-1.7B:
    - fp 16.329 / 22.265.
    - RTN 18.629 / 26.458.
    - Dither 19.021 ± 0.618 / 26.250 ± 0.406.
  - Llama-3.2-3B:
    - fp 7.674 / 10.701.
    - RTN 9.687 / 14.858.
    - Dither 9.822 ± 0.055 / 15.022 ± 0.118.
  - Qwen3.5-4B:
    - fp 9.383 / 13.840.
    - RTN 11.549 / 16.187.
    - **Dither 10.550 ± 0.067 / 15.167 ± 0.028**, tức −14.8σ / −36.2σ.
    - K2V2 trên 4B: 12.149 → 11.042 (wiki), 16.710 → 15.650 (c4).
- Spearman theo lớp (độ lợi lớp vs ρ_eff lớp):
  - 1.7B 0.077; Llama 0.151; 4B 0.476.
  - Gộp: 0.170 (n = 64).
- **G-B1 TRƯỢT**: dither chỉ thắng 1/3 mô hình, và Spearman < 0.5. B3 không chạy.

### 2.7 R1 (đăng ký trước ở D-V2-17): **PASS** (`plan_v2/b1/r1/R1_REPORT.md`)
- Qwen3.5-2B:
  - fp 11.811 / 17.464.
  - K16V2: RTN 16.616 / 23.224, dither 15.090 ± 0.223 / 22.050 ± 0.234 (−9.19% / −5.05%).
  - K2V2: −8.87% / −3.28%. K3V3: −0.73% / −0.63%.
- Qwen3.5-9B:
  - fp 7.761 / 12.033.
  - K16V2: RTN 9.013 / 13.380, dither 8.477 ± 0.065 / 12.845 ± 0.008 (−5.95% / −3.99%, tức −8.2σ / −68.6σ).
  - K2V2: −6.25% / −4.15%. K3V3: −0.83% / −0.50%.
- Phần khoảng cách tới fp được dither đóng (wiki / c4): 2B 32% / 20%; 4B 46% / 43% (bản cũ ghi nhầm 44%); 9B 43% / 40%.
- Thứ tự ρ đồng biến với độ lợi trên 4 mô hình. Mới 4 điểm, nên chỉ là gợi ý.

### 2.8 Prior-art cho hướng R1 (`plan_v2/b1/r1/prior_art_check.md`; mới đọc abstract/tóm tắt)
- Trùng ~15%.
- Gần nhất: 2609.39185, Weyl dither low-discrepancy cho cache trạng thái hồi quy Mamba. Bài này không xét V của attention và không so sánh với dense.
- 2611.38968 **giả định** lỗi KV độc lập theo token trên Qwen3.5. Dữ liệu B0 của ta mâu thuẫn trực tiếp với giả định này.
- Ý tưởng cơ chế xuất hiện rải rác ở 2611.11780, 2609.30950, 2610.15709, 2604.12374.
- Liên quan xa: 2610.36950, 2612.08134, 2610.16289.
- WitCert 2607.28699 và HyperQuant 2606.23406 dùng dither nhưng không báo cáo mô hình lai. **[Đính chính ở §11.1]** HyperQuant thấy dither **có lợi** trên Llama-3.1-8B dense ở 2.0 bps (10.089 → 9.622) khi dùng một mình, và có hại khi kết hợp QJL. Điều này không khớp với kết luận "dense không có lợi" của ta; cần giải thích ở V3.
- **Cần đọc toàn văn ở W0 của V3.**

---

## 3. Giả thuyết, suy luận, câu hỏi mở

1. **Vì sao lỗi V tương quan theo token ở Qwen3.5?** Các ứng viên:
   - (a) **Vector V của các token rất giống nhau.** Khi đó lỗi làm tròn RTN gần như cùng một hàm tất định của giá trị, nên các token cho cùng lỗi, và trung bình attention không triệt tiêu được. Dither biến lỗi thành độc lập.
   - (b) **Attention trải rộng.** Qwen3.5 có `attn_output_gate` (gated attention), được biết là làm giảm attention sink. Khi khối lượng attention phân tán, phần Σ_{t≠t'} a_t a_t' ⟨e_t, e_t'⟩ trở nên lớn. Ở dense, sink (V gần 0) hút phần lớn attention nên lỗi tương quan ít ảnh hưởng.
   - (c) **Hình học:** head_dim 256 với nhóm 128 nghĩa là mỗi token có 2 nhóm min-max mỗi đầu. Các mô hình dense đối chứng có head_dim 128.
   - (d) **Kiến trúc lai:** các lớp Gated DeltaNet đảm nhận phần cục bộ, nên các lớp full-attention (chỉ 1/4) đọc tín hiệu toàn cục, ít đa dạng.
   - V3 tách (a)–(d) bằng H3/H3b.
2. **Vì sao phía K không có lợi?**
   - Lượng tử K per-channel theo khối token đã có lỗi gần độc lập (ρ ≈ 1).
   - Lỗi K đi qua softmax (phi tuyến), nên dither chỉ thêm phương sai.
   - Kết luận: chỉ áp dither lên V.
3. **Vì sao độ lợi chỉ có ở 2-bit?**
   - Ở 3–4 bit, nhiễu bước lượng tử nhỏ so với phần còn lại; ρ ở 3/4-bit gần 1 hơn (0.897 / 0.989 ở 4B).
   - Dự đoán: độ lợi ≈ (1 − 1/ρ) × (phần đóng góp của lỗi V vào ΔPPL).
4. **Spearman theo lớp thấp ở dense** vì ρ ≈ 1 đồng đều, nên không có biến thiên để xếp hạng. Ở 4B, 0.48 là gần ngưỡng.
5. **Lưu ý khi diễn giải:**
   - Lượng tử mô phỏng: không có cửa sổ residual FP; token tự thấy V lượng tử của chính nó; scale lưu FP32. Cả ba làm **phóng đại** độ lợi so với cache thật.
   - Chỉ 128 cửa sổ mỗi dataset.
   - σ chỉ là độ lệch giữa các seed.
   - Tài liệu B0 là LongBench dev; V3 phải dùng tập test cho downstream để tránh rò rỉ.
6. **Hướng A:**
   - Bug autoround-2b chưa sửa. Layer 0 đúng, nên nghi một số lớp khác đóng gói hoặc chia nhóm khác. Cần kiểm theo từng lớp.
   - Thang GGUF 2-bit không đơn điệu, nên luật đảo dựa trên nội suy GGUF không dùng được dưới ~2.7 bpw.
   - Sai số cao của AQLM là do PV-tuning (trọng số được tinh chỉnh lại sau lượng tử), không phải bug.
   - Các mục còn thiếu: EXL2, QTIP.
7. **Các hướng đã loại và lý do** (tránh đề xuất lại):
   - SDV-KV, FRHTQ: prior-art.
   - C2, C3 của V2: loại ở novelty screen (`plan_v2/novelty_screen_v2.md`).
   - B2 (dither phía K): lỗi K độc lập, và dither làm tệ hơn.
   - B3 (định luật độ dài ngữ cảnh): G-B1 trượt.

---

## 4. Kinh nghiệm vận hành Kaggle (đã kiểm chứng trong phiên này)

- **Tầng RTX:**
  - Cấu hình bắt buộc: `machine_shape: NvidiaRtxPro6000` + `competition_sources: ["generalist-gaming-agent"]`, tắt internet.
  - Chỉ mang đúng 1 grant. Không bao giờ lùi về T4/L4.
- **Image RTX (probe 12-12 16:24):**
  - RTX PRO 6000 Blackwell 96 GB, 48 CPU, 177 GB RAM.
  - /kaggle/working 19.5 GB (output tối đa ~20 GB).
  - torch 2.11 + cu130, transformers 5.20.2, Python 3.13.
  - Qwen3.5 cần transformers ≥ 5.27, nên phải cài wheel offline từ dataset/output đã dàn.
- **Hàng đợi:** RTX chờ ~85 phút (probe) đến ~1 h (F2). Mỗi lần push sai mất ~1 h, nên phải smoke test trên CPU trước.
- **CPU:**
  - Mỗi tài khoản tối đa 5 phiên CPU, tính chung với các phiên khác của chủ tài khoản. Chạm giới hạn thì job nằm hàng đợi.
  - Từng phải đẩy bản `-r` sang tài khoản CPU rảnh (D-V2-10). Cách này chỉ dùng **một lần** có ghi log, không được thành thói quen chạy trùng.
- **Output private chỉ tài khoản tạo ra đọc được.** Vì vậy staging asset phải làm theo từng tài khoản (`assets_push.py` nhân kernel asset sang v1acc5/6).
- **API:**
  - CLI không huỷ được kernel. Không bao giờ huỷ RUNNING/UNKNOWN.
  - Gọi API cách nhau ≥ 1.5 s.
  - Khi bị rate-limit ở endpoint status: chặn mọi gọi status 15 phút.
- **Quota:** GPU ~30 h/tuần/tài khoản, làm mới 2026-12-19. Chủ dự án quy định: chạm giới hạn 5 h thì tạm dừng, reset thì tự chạy tiếp.
- **Lịch:** dùng `send_later` / scheduled task, không poll, không sleep. Scheduled task "QV1 hourly run" hiện đang **TẮT**.

### Vai trò tài khoản (alias)

| Alias | Khả năng | Ghi chú |
|---|---|---|
| v1acc1 | GPU | Probe RTX; dự phòng |
| v1acc2 | CPU | Chủ dự án ghi "chỉ 1 phiên" |
| v1acc3 | CPU | Chủ dự án ghi "chỉ 1 phiên" |
| v1acc4 | CPU | |
| v1acc5 | GPU | Asset hướng B (Qwen3.5, wheel), B1, R1 |
| v1acc6 | GPU | Staging + eval F2 (checkpoint Llama-3.1-8B) |

---

## 5. Lỗi đã gặp: không được lặp lại

| # | Lỗi | Nguyên nhân | Cách sửa / luật |
|---|---|---|---|
| 1 | E2BIG khi pip | env var docs 150 KB bị kế thừa sang tiến trình con | `os.environ.pop` trước mọi subprocess; **không đưa payload > 100 KB vào env**; có tuỳ chọn `B0_DOCS_FILE` |
| 2 | ImportError (lẫn module) | import transformers của image trước khi pip nâng cấp | Đọc phiên bản bằng `importlib.metadata`, cài **trước** khi import |
| 3 | B1 v1 chết khi tải mô hình trên RTX | transformers 5.27.1 bật hub kernels mặc định; image có gói `kernels` không tương thích | `USE_HUB_KERNELS=0` + `use_kernels=False` (mất ~1 h hàng đợi) |
| 4 | GGUFReader lỗi | file chỉ tải phần header (bị cắt) | Tự viết parser header |
| 5 | MXFP4 sai hệ số 3 | quy ước của fp_quant | Chia 3 (xem 2.3) |
| 6 | Test fail giả cho IQ2_M | o_proj thật lưu dạng IQ3_S nên sai số nhỏ hơn ngưỡng dưới | Hạ ngưỡng dưới còn 0.03 |
| 7 | Smoke test sai tên tensor GGUF | thiếu hậu tố ".weight" | Parser xử lý mạnh tay hơn |
| 8 | argv quá dài khi test | docs đưa qua env | `B0_DOCS_FILE` |
| 9 | Suýt commit RUNBOOK có tên thật | file vận hành ghi tên tài khoản | grep `names_regex` bắt được; RUNBOOK chỉ để ở scratchpad |
| 10 | Ghi sai log ("0 flips" ở test tổng hợp) | viết trước khi đọc output | Sửa: 8 flips, đúng bằng handicap 3% đã cài. Luật: chỉ ghi số sau khi đọc output |
| 11 | Giờ trong decision log ước sai (16:20) | ước lượng thay vì tra | Sửa thành 15:55 / 15:59. Luật: lấy giờ từ `date -u` hoặc log |
| 12 | clamp TypeError | clamp với tensor max trên torch cũ | Dùng `torch.minimum` |
| 13 | CPU 5-session limit | nhiều phiên trên một tài khoản | Lớp `cpu_limit` trong `kag.py`; rải job sang tài khoản khác |
| 14 | Rate limit status | gọi status dày | Chặn 15 phút |
| 15 | autoround-2b PPL 2102 | **chưa giải quyết** (nghi đóng gói / nhóm ở một số lớp) | Đã loại khỏi F2; sửa ở W0 của V3 |

---

## 6. Chỉ mục mã

| File | Vai trò |
|---|---|
| `plan_v1/ops/kag.py` | Wrapper Kaggle: build / push / status / output / anon. Tầng rtx / cpu. `build` chèn env thành các dòng `os.environ[...]=` ở đầu script |
| `plan_v2/f1/f1_bytes_audit.py` | Kiểm toán byte từ header (safetensors / GGUF) |
| `plan_v2/f2/dequant.py`, `test_dequant.py` | Dequantizer đa định dạng + test trên tensor thật |
| `plan_v2/f2/analyze_f2.py` | Luật đảo (cố định trước kết quả) + báo cáo |
| `plan_v2/kernels/f2_stage.py` | Dàn snapshot HF + manifest sha (+ wheel tuỳ chọn) |
| `plan_v2/kernels/f2_eval.py` | PPL / KL; nhúng dequant qua `#<<DEQUANT>>`; BF16 thường trú để tính KL; ghi nối từng checkpoint |
| `plan_v2/kernels/b0_rho_eff.py` | ρ_eff trên CPU (docs nhúng qua `B0_DOCS_B64`, pop khỏi env) |
| `plan_v2/kernels/b1_kv_ppl.py` | PPL với K/V lượng tử giả qua AttentionInterface "qv1kvq"; phần 2: can thiệp V 2-bit theo từng lớp |
| `plan_v2/ops/{f2_push, assets_push, collect, b1_push, r1_push}.py` | Driver idempotent; `collect.py` chép kết quả vào repo |
| `plan_v2/tests/smoke_f2_eval.py` | Llama tí hon: RTN đóng gói GPTQ + GGUF Q8_0 có hoán vị. PASS: KL 0 / 1e-5, top1 0.96 |
| `plan_v2/b1/analyze_b1.py` | Phân tích B1 / R1 |

**Runbook** (bản ẩn danh; bản có tên thật chỉ ở scratchpad):
1. Thiết lập môi trường:
   ```bash
   export QV1_SECRETS=<scratchpad>/secrets/accounts.json QV1_WORK=<scratchpad>/qv1_work
   ```
2. Chạy `collect.py` → driver push → `status`.
3. Đọc output, áp gate, viết REPORT và D-xx.
4. grep tên → commit → push lên nhánh làm việc.
5. Hết khung giờ thì tắt scheduled task.

---

## 7. Hướng dẫn chấp nhận giấy phép Llama 3.2 (đã gửi chủ dự án)
1. Đăng nhập huggingface.co bằng tài khoản sở hữu token HF dùng cho dự án.
2. Mở trang `meta-llama/Llama-3.2-3B` (và `-Instruct` nếu cần).
3. Điền form: tên, ngày sinh, quốc gia, tổ chức, chức danh. Tick đồng ý "Llama 3.2 Community License", rồi Submit.
4. Chờ duyệt (thường vài phút đến vài giờ). Xem trạng thái ở Settings → Gated repositories.
5. Nếu token là fine-grained, phải bật quyền "read access to contents of all public gated repos".
6. Ghi chú:
   - Hạn chế EU trong giấy phép 3.2 chỉ áp dụng cho mô hình đa phương thức (vision).
   - Gọi API ẩn danh vẫn trả 401; đó là bình thường.

---

## 8. Hướng phát triển đề xuất (xếp theo ưu tiên)
1. **V3: dither V trên mô hình lai** (`PLAN_V3.md`). Ưu tiên kiểm G0 (prior-art toàn văn) và G1 (cache thật), rồi bẻ confound head_dim / cổng (H3b).
2. **Hướng A thành protocol + tool:** sửa autoround-2b, thêm EXL2 / QTIP, công bố bảng byte-exact + script. Làm bằng CPU, song song.
3. **Phụ:**
   - Dùng ρ_eff làm chỉ báo chọn phép biến đổi KV (dither / xoay / centering) theo từng mô hình.
   - Cân nhắc dither cho trạng thái hồi quy (đã có prior-art 2609.39185, nên chỉ so sánh, không làm hướng chính).
4. **Không đề xuất lại** các hướng đã loại ở §3.7.

---

## 9. Bổ sung sau rà soát lần 2 (2026-12-13): các mục còn thiếu ở bản đầu

### 9.1 V1: chi tiết W0/W1 (các file gốc nằm ở `plan_v1/`)
- **W0-01:** đối chiếu 304/304 file của bản handoff, tất cả khớp.
  - Có một hiệu chỉnh: kế hoạch ghi "0 GPU-h", nhưng điều này chỉ đúng với nhánh `main`. Các nhánh khác đã có kết quả GPU thật của các hướng cũ.
- **W0-02 (prior-art):** các bài nguy hiểm nhất đã xác minh có thật trên arXiv: SignRoundV2 / AutoRound, OnPTQ, và bài lượng tử KV kèm recurrent state.
  - SEA / FORQ và CNRG cũng bị loại vì không đủ mới.
  - Các file: `w0/W0-02/novelty_matrix_v1.csv`, `kill_keep_defer.md`, `closest_work_code_audit.md`.
- **W0-03 (toán):** đẳng thức và cận của SDV-KV đúng (17/17 kiểm tra).
  - Nhưng SDV chỉ có lợi khi attention trơn theo trục token, hoặc khi V tương quan.
  - FRHTQ: thuật toán phân bổ đơn giản đã cách tối ưu chỉ 0–4%. Giả thuyết R_crit không có sức dự báo, nên đã bỏ.
- **W1:**
  - Khoá dataset bằng hash, tách dev/test không giao nhau (`w1/W1-01/split_hashes.json`).
  - Packer chính xác theo byte (INT2/3/4/8, MXFP4, NVFP4), sổ đếm byte, trạng thái SDV (`code/qv1/`). 25 test + 6 smoke test qlab_v1 đều PASS.
  - W1-03: chỉ falsifier SDV được đăng ký trước.
- **Trả lời câu hỏi "cần bao nhiêu tài khoản" (tin nhắn 1):**
  - Kế hoạch V1 gốc cần **5 tài khoản GPU**: Wave 2 có 5 job GPU song song; 120 GPU-h / 30 h mỗi tuần ⇒ tối thiểu 4, cộng dư cho chạy lại.
  - Sau khi cắt Wave 2–4 thì không cần thêm.
- **V2 (tin nhắn 3):** cần thêm 1 tài khoản GPU, 2 thì an toàn hơn. Ước lượng dùng 15–20 GPU-h trong 8 h; thực tế dùng 6.3.
- **Tin nhắn 5:** không cần thêm tài khoản.
  - Chỉ cần thêm nếu muốn 3 job GPU song song ở B3 (ngữ cảnh dài). B3 đã không chạy.
- **Một tài khoản mới muốn chạy RTX cần:**
  - đã xác minh số điện thoại (để bật GPU);
  - đã tham gia cuộc thi `generalist-gaming-agent` và chấp nhận luật;
  - có token API mới.
- Quyền RTX chỉ được xác nhận khi push job GPU đầu tiên.

### 9.2 Asset đã dàn trên Kaggle (private, theo tài khoản)

| Alias | Asset |
|---|---|
| v1acc1 | asset V1: Qwen3.5-4B, Qwen3-1.7B, Llama-3.2-3B, data (WikiText-2, C4, LongBench), wheel transformers 5.27.1 offline; probe RTX |
| v1acc5 | `qv1-asset-data`, `qv1-asset-qwen3-17b`, `qv1-asset-qwen35-4b`, `qv1-asset-llama32-3b`, `qv1-w101-splits`, `qv1-r1s-qwen35-2b`, `qv1-r1s-qwen35-9b` (có wheel) |
| v1acc6 | `qv1-asset-data`, `qv1-w101-splits`, 7 kernel staging F2 `qv1-f2s-{bf16,a..f}` (19 checkpoint Llama-3.1-8B-Instruct + BF16, manifest sha) |

- **Llama-3.2-3B được tải từ bản mirror unsloth** (không cần gated). Lý do: lúc đó giấy phép meta-llama chưa được chấp nhận. Kết quả là tương đương về trọng số, nhưng cần ghi rõ trong bài.
- Có thể dùng lại các asset này cho V3: kernel GPU phải chạy trên cùng tài khoản và gắn `kernel_sources` trỏ tới các output đó.

### 9.3 Danh mục kernel đã chạy (alias / slug / tầng)

| Alias | Slug | Tầng |
|---|---|---|
| v1acc1 | qv1-w004-probe-rtx | RTX |
| v1acc1 | qv1-sdvf-{qwen3-17b, qwen35-4b, llama32-3b} | CPU |
| v1acc2 | qv1-b0-qwen317b | CPU (hàng đợi lâu, bỏ, dùng bản -r) |
| v1acc3 | qv1-b0-llama323b | CPU (như trên) |
| v1acc4 | qv1-b0-qwen354b | CPU |
| v1acc5 | qv1-asset-*, qv1-w101-splits, qv1-b0-{qwen317b-r, llama323b-r, qwen352b}, qv1-r1s-* | CPU |
| v1acc5 | qv1-b1-kvppl (v2 sau sửa hub kernels), qv1-b1r-qwen35 (R1) | RTX |
| v1acc6 | qv1-f2s-*, qv1-asset-data, qv1-w101-splits | CPU |
| v1acc6 | qv1-f2-eval | RTX (≈ 5.1 h; ước lượng ban đầu là 4 h) |

### 9.4 Bằng chứng nội bộ từ các nhánh khác của repo (liên quan trực tiếp V3)
- **`experiments/qlab_docs/KV_SD_MECHANISM.md`** (commit `9c2427c`, có trên các nhánh `17`, `claude/adoring-knuth-kq9at3`, …). Thiết lập: T4, emulation nhân quả chính xác, **cửa sổ residual FP B=128**, WikiText-2, 146 × 2048 cửa sổ, Qwen3-1.7B-Base.
  - Sigma-delta phía **K** bùng nổ (PPL 10540 ở 2-bit). Nguyên nhân: "attention hijack" do đuôi dương của sai số score; một vài key nhận score cao hàng chục nat.
  - Phía **V** thì lành: sd 9.57, sdc 9.56, **per-token 9.52**, **FP 9.39** ở 2-bit.
  - **Suy luận quan trọng cho V3 (G1):** khi có cửa sổ residual FP, khoảng cách PPL ở V 2-bit trên mô hình dense chỉ ~1.4% (9.52 so với 9.39). Bản mô phỏng V2 không có cửa sổ và cho khoảng cách ~14% (Qwen3-1.7B: 18.63 so với 16.33).
    - Lưu ý hai phép đo khác nhau ở bản Base/Instruct và số cửa sổ.
    - Dù vậy, điều này cho thấy **bản mô phỏng phóng đại mạnh khoảng cách**, nên phần độ lợi tuyệt đối của dither trong cache thật có thể nhỏ hơn nhiều. G1 là rủi ro số 1.
    - Phải báo cả % khoảng cách đóng (tương đối) lẫn ΔPPL tuyệt đối.
  - Bài học này cũng khớp B0/B2: trên K không được áp nhiễu hay hồi tiếp lỗi, vì softmax khuếch đại đuôi.
- **V17.5 CKVC** (bản phân tích novelty, nhánh khác): bù sai số KV theo objective (A − B)V. Chưa thấy bài nào làm phần lõi. Liên quan tới việc chọn metric: lỗi đầu ra attention thay vì MSE.
- **`experience_faults/`** (có trên các nhánh khác, chưa có trên nhánh này). Các lỗi mới của phiên này được ghi theo đúng định dạng của thư mục đó ở [`EXPERIENCE_FAULTS_V1V2.md`](EXPERIENCE_FAULTS_V1V2.md), để gộp vào sau.

### 9.5 Mâu thuẫn quy tắc hàng đợi — **ĐÃ CHỐT 2026-12-13 (D-V3-03)**
- **CẬP NHẬT 2026-12-13 ~15:10 UTC (D-V3-05): chủ dự án HUỶ quy tắc L4 x4, quay về chỉ dùng RTX PRO 6000** (40 phút, 3 lượt rồi đổi tài khoản, 1 job/tài khoản). Lý do: 3 lượt probe không tài khoản nào ra 4× L4 — 8/9 kernel chạy đều nhận 2× T4 (~30 GB), kernel duy nhất xếp hàng (v3acc2) sau ~30 phút vẫn chưa được cấp L4, đã huỷ. Nguyên nhân chưa xác định: có thể các tài khoản chưa chấp nhận luật cuộc thi gemma trong trình duyệt, hoặc L4 hết chỗ. Các mục L4 bên dưới giữ làm lịch sử.
- Chủ dự án chốt: L4 x4 ưu tiên, huỷ khi QUEUED > 30 phút; tài khoản không có L4 x4 dùng RTX PRO 6000, huỷ khi > 40 phút; 3 lần timeout hoặc 3 lần đẩy lỗi thì đổi tài khoản. Chi tiết và code: `PLAN_V3.md` §5, `plan_v1/ops/gpu_policy.py`. Các đề xuất bên dưới (35 phút, 120 phút) **hết hiệu lực**, giữ lại làm lịch sử.
- Hệ quả cần biết: hàng đợi RTX từng quan sát 60–85 phút, nên với ngưỡng 40 phút có thể phải huỷ/đẩy lại vài lần rồi đổi tài khoản; mỗi lần huỷ mất chỗ trong hàng. Kernel phải resume-safe (`multi_gpu` bỏ qua task đã có file kết quả) để đẩy lại không làm lại phần đã xong.
- Probe 2026-12-13: **v1acc1 không có L4 x4** — metadata L4 + grant gemma nhưng Kaggle **lặng lẽ cấp 2× T4** và chạy ngay; `guard(expect=4, name="L4")` chặn (exit 97, ~1 phút GPU). v1acc5 xếp hàng 22 phút (không bị lùi về T4, dấu hiệu có L4 x4 nhưng chưa xác nhận) rồi **bị huỷ đúng quy tắc 20 phút** lúc 12:19 UTC. Không đẩy lại probe (không đáng tốn 3 lượt). v1acc6 chưa probe. Job V3 thật đầu tiên trên v1acc5/v1acc6 sẽ đóng vai probe nhờ `guard`.
- **Đường huỷ đã kiểm chứng thật** (2026-12-13): `kag.session_id` lấy được session id từ redirect khi kernel còn QUEUED, `kag.cancel` trả `ok`, trạng thái chuyển `CANCEL_ACKNOWLEDGED`. `gpu_policy.tick` coi trạng thái `CANCEL…` là đã huỷ.
- Huỷ được qua kagglesdk (`cancel_kernel_session`, session id lấy từ redirect của DownloadKernelOutput); CLI 2.2.5 không có lệnh huỷ.
- **Nguồn chuẩn (chủ dự án chỉ 2026-12-13): repo HMM-Develop nhánh `hmm-core-localization`, `research/sched/gpu_dispatch.py` + `accounts.py`.** Xác nhận và bổ sung:
  - 3 tầng: RTX = `NvidiaRtxPro6000` + `generalist-gaming-agent` (1 GPU); **L4 x4 = `NvidiaL4` + `gemma-4-developer-agent` (4 GPU)**; T4 x2 = `NvidiaTeslaT4`, không grant (2 GPU).
  - **A96 (05/12):** nếu `competition_sources` chứa cả grant của tầng khác (vd gemma-4 lẫn generalist-gaming) thì Kaggle **lặng lẽ hạ xuống T4 x2** (29/29 kernel ngày 04/12). Vì vậy mỗi kernel chỉ mang **đúng một** grant của tầng đó — preflight bắt buộc kiểm tra điều này.
  - Vì A96, **lần probe v1acc1 hôm trước bị T4 nhiều khả năng là do hết chỗ L4 tạm thời (infra), không phải tài khoản thiếu L4** — HMM coi NO_GPU/T4 là infra → đẩy lại, không loại tài khoản. Đã sửa: v1acc1 (v1acc1) vẫn nằm trong danh sách L4.
  - **2 phiên GPU mỗi tài khoản** (giới hạn Kaggle; HMM D29 chạy 2 phiên L4x4/tài khoản). `gpu_policy.GPU_SLOTS = 2`. (Trước đây ghi 1 phiên/tài khoản theo rule V1 thận trọng — đã nâng theo quyết định D29 của chủ dự án; nói nếu muốn giữ 1.)
  - **Tài khoản không có L4:** `3 tài khoản (ghi theo alias trong account_rules.json; hai trong số đó chỉ chạy T4). Mọi tài khoản khác trong pool đều có L4 x4.
  - L4 x4 VM đo được: 48 vCPU, 189 GB RAM (dư CPU để tiền xử lý song song).
- **Kết quả probe L4 thực tế 2026-12-13** (metadata chỉ mang grant gemma, không trộn A96):
  - v3acc2, v3acc3, v3acc4: **xếp hàng** (dấu hiệu đúng của L4 x4 — không bị lùi về T4); đã huỷ ở mốc 20 phút theo quy tắc, không chạy hết để tiết kiệm.
  - v3acc1, v3acc5, v1acc1: **chạy ngay trên 2× T4** (NO_GPU, guard chặn). Lặp lại nên có thể không chỉ là hết chỗ L4 tạm thời — khả năng các acc này **chưa chấp nhận luật cuộc thi gemma-4-developer-agent trong trình duyệt** (push vẫn thành công, Kaggle lặng lẽ cấp T4). Chủ dự án nên vào kaggle.com/competitions/gemma-4-developer-agent bấm Join/Accept cho 3 acc này.
  - Không loại khỏi danh sách L4 (HMM nói các acc này có L4); chỉ **xếp ưu tiên xuống cuối** trong `account_rules.json` → chính sách thử các acc có tín hiệu L4 trước. Khi chạy job V3 thật, `guard` + đẩy-lại-đổi-acc tự xử lý nếu lại bị T4.
- L4 x4: `machine_shape` là `"NvidiaL4"` cộng grant `gemma-4-developer-agent` (không có `"NvidiaL4X4"`). Cả 6 tài khoản đọc được file của cuộc thi này (kiểm tra lại 2026-12-13; lần kiểm đầu báo "NO" là âm tính giả do regex). Đọc được file chưa chứng minh có GPU; chứng minh bằng probe `kernels/probe_l4x4.py` (đo TFLOPS 4 GPU chạy đồng thời, P2P, VRAM).

#### Lịch sử (trước khi chốt)
- **QUEUED > 35 phút thì huỷ** (QR-A04 ở `experience_faults/experiences_kaggle_platform.md` và note memory "RTX PRO chờ > 35 phút → huỷ…") **so với quan sát của phiên này:**
  - RTX tầng `generalist-gaming-agent` thường xếp hàng **60–85 phút** rồi chạy bình thường (probe, F2, B1, R1).
  - Huỷ rồi push lại thì mất chỗ trong hàng.
  - Wrapper/CLI hiện dùng không có lệnh huỷ.
  - Phiên này giữ nguyên hàng đợi (D-V1-07) và mọi job đều chạy.
  - Đề xuất: ngưỡng huỷ của RTX là **> 120 phút**, và chỉ áp dụng khi đã có tài khoản thay thế đang rảnh. Ngưỡng 35 phút chỉ cho CPU/T4.
- **Quota GPU:** note memory ghi "GPU Kaggle reset theo ngày". Phiên này dùng ~30 h/tuần/tài khoản, làm mới 2026-12-19 (theo ghi nhận trong phiên, chưa đối chiếu lại). Cần xác minh lại khi chạy V3.

### 9.6 Kinh nghiệm vận hành bổ sung
- CLI không xem được log khi kernel còn RUNNING. Giới hạn thời gian kernel là 12 h.
  - Vì vậy job dài phải **ghi kết quả nối dần sau mỗi đơn vị** (như F2 ghi sau mỗi checkpoint) để không mất dữ liệu nếu bị dừng.
- Lịch tự động trong 8 h: một scheduled task mỗi giờ (phút 17) gọi lại phiên.
  - Mỗi lượt làm theo runbook cố định, output ngắn để tiết kiệm token.
  - Lượt đầu tiên sau 01:00 thì tổng kết và tắt lịch.
  - Nếu chạm giới hạn 5 h: dừng, và lượt đầu tiên sau khi reset tự làm tiếp từ state trên đĩa (`qv1_work/*_state*.json`).
- Luật đảo thứ hạng của F2 đã được kiểm trên dữ liệu tổng hợp có cài một phương pháp kém 3%: bắt đúng 8 cặp, mỗi cặp 3.0%, 0 đảo sai.
- Nhận xét prior-art bổ sung:
  - Ý "lỗi tương quan quan trọng hơn độ lớn lỗi" đã có trong các bài về trạng thái hồi quy. Vì vậy ρ_eff chỉ mới **cho KV cache**, không phải nguyên lý mới.
  - Chưa thấy ai làm dither KV trên Qwen3-Next, Kimi-Linear, Nemotron-H hay Jamba.
- **Việc chủ dự án còn phải làm:** tạo lại (revoke) **toàn bộ** token Kaggle (6 tài khoản) và token HF đã dán trong chat.

---

## 10. Bổ sung sau rà soát lần 3 (2026-12-13): nguồn trong scratchpad chưa đưa lên repo

### 10.1 Mã nguồn của prior-art gần nhất: `skytinstone/hybridquant` = arXiv 2611.38968 (MIT, commit `5032cac`)
- Repo đã được clone khi làm W0-02. Đây là bài **lượng tử KV + trạng thái hồi quy (recurrent state) trên Qwen3.5**, đang gửi IEEE TNNLS. Đọc mã và `results/reports/summary.md` cho thấy:
- **Thiết lập KV:**
  - Cả K và V đều per-token, nhóm 128, INT bất đối xứng. Không có K per-channel kiểu KIVI (để sang v2 của họ).
  - Mỗi token được lượng tử **một lần khi ghi** (store-time hook). Không có cửa sổ residual FP.
  - Ngữ cảnh rất ngắn: prefill 256 + decode 256. 20 tài liệu × 3 seed.
- **Họ không có dither**, chỉ có:
  - stochastic rounding (chỉ cho state);
  - error feedback (cho state);
  - `noise_match`: thay lượng tử bằng nhiễu Gauss i.i.d. có cùng RMS.
- **Phép kiểm "lỗi KV độc lập" của họ rất yếu.** Nhiễu-đối-chứng KV chỉ chạy ở ô **KV4 + S4 trên Qwen3.5-0.8B**: +1.061 so với lượng tử thật +1.105 nats.
  - Ô này bị lỗi state 4-bit chi phối (state 4-bit một mình đã +1.05 nats).
  - Không có đối chứng nhiễu cho V-only ở 2-bit.
  - Vì vậy giả định độc lập trong bài **chưa được kiểm ở chế độ mà B0/R1 của ta thấy tương quan** (V 2-bit, ρ_eff 1.7–2.0).
- **Số liệu của họ** (ΔNLL nats so với fp, wiki):

  | Mô hình | KV4 (state fp) | State 4 (KV fp) |
  |---|---|---|
  | Qwen3.5-0.8B | +0.028 | +1.049 |
  | Qwen3.5-2B | +0.011 | +1.808 |
  | Qwen3.5-4B | +0.001 | +0.825 |
  | Qwen3.5-9B | +0.006 | +0.283 |
  | Falcon-H1-1.5B | +0.010 | +0.004 |

  - KV2 trên 0.8B: +0.439. NIAH với KV2: 0.8B còn 0.32 (4K) / 0.54 (16K); 4B còn 0.94 / 0.92.
  - Error feedback cho state giảm trung bình 0.22 nats. Nhiễu Gauss cho state tệ hơn lượng tử thật rất nhiều (+10.0 so với +1.1), tức lỗi state có cấu trúc.
  - GSM8K 4B: KV2 + S8 sụp còn 0.03.
- **Hệ quả cho V3:**
  1. G0: bài này **không** làm dither V và không đo tương quan lỗi V. Nó còn giả định ngược lại. Mức trùng giữ ~15%, nhưng phải trích dẫn và đối chiếu trực tiếp.
  2. Thêm đối chứng **Gaussian noise-match cho V** vào H5. Nếu nhiễu i.i.d. cùng RMS cũng tốt như dither, thì cơ chế chính là "khử tương quan"; dither chỉ là cách làm điều đó với 0 byte và có subtractive.
  3. Có thể dùng repo (MIT) làm harness đối chứng: tái tạo một ô của họ (KV4 / KV2 trên 0.8B) để kiểm tra pipeline của ta.
  4. Falcon-H1 không nhạy với state ⇒ một ứng viên tốt cho H3b (head_dim 128).

### 10.2 Các repo tham chiếu khác đã clone khi làm W0-02 (để dùng lại)

| Repo | Commit | Dùng cho |
|---|---|---|
| jy-yuan/KIVI | `876b4d2` | Tham chiếu cache thật (residual window, K per-channel) cho W2 |
| SqueezeAILab/KVQuant | `57a2383` | Baseline KV (pre-RoPE K, outlier tách riêng) |
| intel/auto-round | `5e39588` | Sửa dequant autoround-2b (định dạng đóng gói 2-bit) |
| turboderp-org/exllamav2 | `7dc12af` | Thêm EXL2 vào F1/F2 (bpw đã đo 3.999) |
| snu-mllab/Q-Palette, Q-Strata | `025f27f`, `ffe87aa` | Prior-art FRHTQ / phân bổ bit |
| dlwns147/amq, Nkniexin/SFMP | `6183349`, `79957ee` | Prior-art mixed precision |
| sinuofan/IJCAI2026-BALANCER | `57775fd` | Prior-art (budget-aware quant + low-rank correction, IJCAI-26) |

- Bản đối chiếu mã đã có: `plan_v1/w0/W0-02/closest_work_code_audit.md`.

### 10.3 Bối cảnh tài khoản
- Các tài khoản Kaggle này đang **dùng chung với các dự án khác** của chủ dự án: có nhiều kernel cũ (họ `qtri-*`, `v17-*`, `qsa-*`, `akv-*`, `cdq-*` và các dự án ngoài lượng tử). Đó là lý do slot CPU của v1acc1–v1acc4 hay bị chiếm và hàng đợi CPU lâu.
- Một số asset cũ (ví dụ `qtri-asset-llama32-3b`, `qtri-asset-data`) nằm trên v1acc2 và v1acc4. Chúng chỉ dùng được cho kernel chạy trên chính tài khoản đó.

### 10.4 Mẹo công cụ
- Tìm arXiv: dùng API `export.arxiv.org/api/query?search_query=...&sortBy=submittedDate`, cách nhau ≥ 3 s. Kết quả phải đối chiếu id thật; chỉ đọc abstract thì phải ghi rõ "abstract-only".
- Kaggle nhiều tài khoản: wrapper truyền token qua env cho từng lệnh, không in token, không ghi file trong repo.
- Dequant GGUF bổ sung: Q3_K_M (ggml type 12) rel 0.0756, cos 0.9986. Bộ test ban đầu đánh FAIL cả hai AQLM vì ngưỡng; AQLM được chấp nhận dựa trên tương đương mã với `aqlm.utils` (D-V2-02).

---

## 11. Bổ sung sau rà soát lần 4 (2026-12-13): quét mọi lỗi trong kết quả công cụ của phiên + đối chiếu novelty screen

### 11.1 Đính chính và điểm quan trọng cho V3
- **Dither như một phương pháp đã có prior-art** (`plan_v2/novelty_screen_v2.md`, C1 ~60%):
  - **WitCert 2607.28699** đã có đúng cơ chế: dither subtractive không lưu, sinh lại khi đọc bằng bộ đếm Philox theo (request, layer, KV head, token, channel).
    - Họ đổi bộ đếm từ vị trí sang cache slot (Sec. 6.2.3).
    - Mục đích của họ là chứng chỉ TV, chỉ cho INT8. Lập luận giữa các token là union bound, không phải trung bình dưới attention. Trùng ~45%.
  - **HyperQuant 2606.23406** (Table 6; bf16 PPL 7.161 trên Llama-3.1-8B-Instruct, 2.0 bps):
    - none 10.089 → dither 9.622;
    - signs 9.896 → signs + dither 9.706;
    - qjl 9.557 → qjl + dither 9.685 (dither có hại khi kết hợp QJL).
    - Dither của họ được bốc mới ở mỗi forward, không gieo seed theo vị trí. Mã ghi dither tốn "~3 dB extra noise variance". Trùng ~45%.
  - **ZenMargin 2611.39144**: ở phía K, nêu "strongly correlated score errors" theo hướng key chủ đạo; sửa bằng centering + Hadamard + residual limb.
  - Các bài xoay/projection dùng chung giữa token (QuaRot-kiểu, …): tính không chệch lấy theo randomness dùng chung, nên các token giống nhau vẫn có lỗi tương quan. KIVI 2402.02750 nói V per-token "confine the error" nhưng không khử tương quan.
  - **Điều còn sống:** định luật tương quan theo token. Lỗi read-out là ‖Σ_t a_t e_t‖:
    - RTN với lỗi tương quan cho lỗi ∝ Σa·√ρ̄;
    - khử tương quan có seed cho lỗi ∝ ‖a‖₂.
  - **Hệ quả:** PLAN_V3 đã sửa cách đặt vấn đề (tên bài, H8 hạ ưu tiên, rủi ro HyperQuant-dense). Không được trình bày dither là phương pháp mới.
- **C5a** (hiệu chỉnh Jensen chính xác cho K dưới dither, ~65%): 2605.26266 đã suy ra hiệu chỉnh sinh chính xác dưới giả định "independent across channels … uniformly distributed". WitCert lưu ý dither subtractive làm nhiễu đều và độc lập với đầu vào. Nhánh này đã bị bỏ cùng B2.
- **HyperQuant thấy dither có lợi trên dense**, trái với hai đối chứng dense của ta.
  - Giả thuyết: lỗi của quantizer 2.0 bps của họ (có xoay/sign dùng chung) tương quan theo token, nên ρ_eff > 1 ngay cả trên dense. Điều đó vẫn khớp với định luật (lợi ⇔ ρ_eff > 1 của **cặp quantizer + mô hình**), chứ không phải "lợi ⇔ kiến trúc lai".
  - V3 kiểm điều này ở W1 (xem PLAN_V3 §7).
- **Tiêu chí loại của C1 trong novelty screen:** loại nếu ρ_eff ≤ 1.5 ở > 90% số đầu, hoặc dither không thắng RTN quá nhiễu seed. Dense: 97.3% đầu ≤ 1.5 ⇒ loại. Qwen3.5: 75–83% đầu ≤ 1.5 ⇒ còn.

### 11.2 Lỗi nhỏ đã gặp và sửa trong phiên (chưa ghi ở §5)

| Thời điểm | Lỗi | Cách sửa / bài học |
|---|---|---|
| 12-12 15:00 | Test W0-03 FAIL: phản ví dụ SDV "alternating" / "single spike" và sổ byte FRHTQ W4g128 = 4.156 | Điều chỉnh rồi chạy lại: 17/17 PASS (chi tiết sửa nằm trong `plan_v1/w0/W0-03/proof_and_counterexample_tests.py` và `run_stdout.txt`; nguyên nhân cụ thể không được ghi lại lúc đó). Bài học: test phản ví dụ nên lấy ngưỡng từ mô hình lý thuyết, không đặt tay |
| 12-12 15:04 | `test_fp4_roundtrip[mxfp4/nvfp4]` FAIL (dung sai) | Sửa test / packer rồi chạy lại: 25 test PASS (nguyên nhân cụ thể không được ghi lại lúc đó) |
| 12-12 15:08 | `test_awq_scale_fold_is_exact[qwen35]` FAIL | Lớp linear-attention của Qwen3.5 (Gated DeltaNet) có projection `in_proj_qkv / z / a / b`, không phải q/k/v. Gộp scale AWQ phải xử lý nhóm này. Đã sửa trong `qlab_v1`; hiện 6/6 smoke PASS. **Mọi mã lượng tử trọng số cho mô hình lai phải kiểm riêng tên lớp linear-attention / Mamba** |
| 12-12 15:14 | `clamp()` TypeError (Tensor, int, Tensor); thiếu `summary.json` | Dùng `torch.minimum`/`maximum`; luôn ghi summary kể cả khi lỗi |
| 12-12 15:41–15:48 | thư viện gguf: `31 is not a valid GGMLQuantizationType` (Q4_0_4_4); `quants.dequantize` NotImplementedError với một số kiểu; reshape `token_embd` sai kích thước (file bị cắt) | Bỏ Q4_0_4_4 (ghi ERROR trong CSV). Chỉ dequant tensor cần (o_proj layer 0) bằng offset từ parser header tự viết. Các kiểu cần cho F2 (Q2_K, IQ2_M, Q3_K_M, IQ4_XS, Q4_K_S/M) sau đó dequant được (`dq.log`) |
| 12-12 15:42 | parse CSV `could not convert string to float: ''`; `'str' object has no attribute 'mkdir'` | Ô rỗng cho hàng lỗi phải được bỏ qua khi tính; dùng `Path(...)` |
| 12-12 15:49 | AQLM-1x16: `KeyError('I16')` (codes int16 trong safetensors) | Ánh xạ dtype I16 → int16 khi đọc header thô |
| 12-12 15:49 | Chọn quy ước bằng biến thể: AQLM `offset0` (rel 0.76) so với `offset128` (cos ≈ 0); MXFP4 `fwd` rel 2.01 nhưng cos 0.993 | **Chẩn đoán:** cos cao mà rel ≈ k − 1 ⇒ sai hệ số scale (MXFP4 lệch 3×). Cos ≈ 0 ⇒ sai đóng gói/offset |
| 12-12 19:17 | Thông báo lỗi B1 v1 chính xác: `ValueError: Kernels are not available. Please install a compatible version (0.19.1 <= version < 0.20.0)` | Xem NEW-20261212-3 |

### 11.3 Chỉ thị của chủ dự án trong phiên (không có bí mật)
1. Đọc hiểu mọi quy định của Plan V1 và triển khai. Tự tạo môi trường và mạng, không hỏi. Mỗi tài khoản chỉ chạy 1 job GPU một lúc (chạy dày sẽ vào hàng đợi). Báo cần bao nhiêu tài khoản.
2. Soạn V2 với hướng mới, chạy F1 song song. Hướng dẫn chấp nhận giấy phép Llama 3.2.
3. Tốn ít token nhất mà không ảnh hưởng độ chính xác và chất lượng. Tự chạy 8 h không hỏi. Ước tính số GPU dự phòng.
4. Thêm 2 tài khoản. Chạm giới hạn 5 h thì tạm dừng; khi reset thì tự chạy tiếp.
5. "Cần thêm acc ko?": không.
6. Soạn V3 (dither trên mô hình lai) và đưa mọi thông tin lên repo, không sót. Kiểm tra lại có sót không (yêu cầu lặp lại 3 lần ⇒ 4 lượt rà: §9, §10, §11).
- Chỉ thị từ memory (các phiên trước) vẫn áp dụng:
  - thời gian của chủ dự án là ưu tiên số 1; chạy CPU + GPU song song;
  - báo ngay các blocker hạ tầng/tài khoản;
  - không lặp lại lỗi cũ (grep `experience_faults/` trước mọi thao tác).

---

## 12. Phụ lục số liệu đầy đủ (sinh tự động từ JSON gốc ngày 2026-12-13, dùng để đối chiếu)

### 12.1 B0: ρ_eff pooled và tỉ số read-out theo số bit (nguồn `plan_v2/b0/*/b0_summary.json`)

| Mô hình | bit | ρV RTN | đầu V>1.5 | ρV dither | V dither/RTN | ρK RTN | đầu K>1.5 | K exact dither/RTN | n đầu |
|---|---|---|---|---|---|---|---|---|---|
| llama32-3b | 2 | 1.050 | 2.7% | 0.9999 | 0.996 ± 0.000 | 1.010 | 0.4% | 1.098 ± 0.023 | 224 |
| llama32-3b | 3 | 1.004 | 0.9% | 0.9998 | 0.993 ± 0.002 | 1.006 | 0.0% | 1.179 ± 0.034 | 224 |
| llama32-3b | 4 | 1.001 | 0.9% | 0.9999 | 0.997 ± 0.002 | 1.003 | 0.0% | 1.221 ± 0.043 | 224 |
| qwen3-17b | 2 | 1.053 | 2.7% | 1.0001 | 0.962 ± 0.000 | 1.013 | 0.4% | 1.135 ± 0.071 | 224 |
| qwen3-17b | 3 | 1.005 | 0.0% | 0.9995 | 1.004 ± 0.001 | 1.000 | 0.0% | 1.209 ± 0.063 | 224 |
| qwen3-17b | 4 | 1.000 | 0.0% | 0.9997 | 1.011 ± 0.002 | 1.005 | 0.0% | 1.229 ± 0.022 | 224 |
| qwen35-2b | 2 | 1.742 | 16.7% | 0.9999 | 0.735 ± 0.002 | 1.011 | 0.0% | 0.997 ± 0.018 | 12 |
| qwen35-2b | 3 | 1.119 | 0.0% | 1.0001 | 0.932 ± 0.001 | 0.991 | 0.0% | 1.044 ± 0.025 | 12 |
| qwen35-2b | 4 | 1.017 | 0.0% | 0.9999 | 0.976 ± 0.001 | 1.007 | 0.0% | 1.050 ± 0.015 | 12 |
| qwen35-4b | 2 | 2.014 | 25.0% | 1.0005 | 0.652 ± 0.001 | 1.017 | 0.0% | 1.070 ± 0.047 | 32 |
| qwen35-4b | 3 | 1.225 | 9.4% | 1.0008 | 0.897 ± 0.001 | 1.010 | 0.0% | 1.084 ± 0.029 | 32 |
| qwen35-4b | 4 | 1.048 | 3.1% | 0.9999 | 0.989 ± 0.001 | 0.991 | 0.0% | 1.094 ± 0.037 | 32 |

### 12.2 B1 + R1: PPL mọi cấu hình (nguồn `plan_v2/b1/b1_*.json`, `plan_v2/b1/r1/b1_*.json`; ctx 2048, 128 cửa sổ)

| Mô hình | cấu hình | ds | fp | RTN | dither (TB ± sd, 3 seed) | Δ% | % khoảng cách đóng |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | K16V2 | wiki | 7.674 | 9.687 | 9.822 ± 0.055 | +1.39 | -7% |
| Llama-3.2-3B | K16V2 | c4 | 10.701 | 14.858 | 15.022 ± 0.118 | +1.10 | -4% |
| Llama-3.2-3B | K2V2 | wiki | 7.674 | 28.398 | 27.917 ± 1.793 | -1.70 | 2% |
| Llama-3.2-3B | K2V2 | c4 | 10.701 | 46.370 | 43.707 ± 1.833 | -5.74 | 7% |
| Llama-3.2-3B | K4V2 | wiki | 7.674 | 9.813 | 10.014 ± 0.069 | +2.06 | -9% |
| Llama-3.2-3B | K4V2 | c4 | 10.701 | 15.116 | 15.324 ± 0.122 | +1.37 | -5% |
| Llama-3.2-3B | K3V3 | wiki | 7.674 | 8.314 | 8.366 ± 0.012 | +0.62 | -8% |
| Llama-3.2-3B | K3V3 | c4 | 10.701 | 12.017 | 12.144 ± 0.034 | +1.06 | -10% |
| Llama-3.2-3B | K2V16 | wiki | 7.674 | 12.537 | 12.787 ± 0.285 | +1.99 | -5% |
| Llama-3.2-3B | K2V16 | c4 | 10.701 | 19.450 | 19.903 ± 0.654 | +2.33 | -5% |
| Qwen3-1.7B | K16V2 | wiki | 16.329 | 18.629 | 19.021 ± 0.618 | +2.10 | -17% |
| Qwen3-1.7B | K16V2 | c4 | 22.265 | 26.458 | 26.250 ± 0.406 | -0.78 | 5% |
| Qwen3-1.7B | K2V2 | wiki | 16.329 | 38.233 | 39.280 ± 3.362 | +2.74 | -5% |
| Qwen3-1.7B | K2V2 | c4 | 22.265 | 48.092 | 50.224 ± 0.587 | +4.43 | -8% |
| Qwen3-1.7B | K4V2 | wiki | 16.329 | 18.805 | 19.294 ± 0.715 | +2.60 | -20% |
| Qwen3-1.7B | K4V2 | c4 | 22.265 | 26.812 | 26.604 ± 0.342 | -0.78 | 5% |
| Qwen3-1.7B | K3V3 | wiki | 16.329 | 16.838 | 17.306 ± 0.400 | +2.78 | -92% |
| Qwen3-1.7B | K3V3 | c4 | 22.265 | 23.257 | 23.584 ± 0.156 | +1.41 | -33% |
| Qwen3-1.7B | K2V16 | wiki | 16.329 | 21.148 | 21.786 ± 0.796 | +3.02 | -13% |
| Qwen3-1.7B | K2V16 | c4 | 22.265 | 28.058 | 29.384 ± 0.324 | +4.73 | -23% |
| Qwen3.5-4B | K16V2 | wiki | 9.383 | 11.549 | 10.550 ± 0.067 | -8.65 | 46% |
| Qwen3.5-4B | K16V2 | c4 | 13.840 | 16.187 | 15.167 ± 0.028 | -6.30 | 43% |
| Qwen3.5-4B | K2V2 | wiki | 9.383 | 12.149 | 11.042 ± 0.124 | -9.11 | 40% |
| Qwen3.5-4B | K2V2 | c4 | 13.840 | 16.710 | 15.650 ± 0.045 | -6.34 | 37% |
| Qwen3.5-4B | K4V2 | wiki | 9.383 | 11.576 | 10.572 ± 0.066 | -8.67 | 46% |
| Qwen3.5-4B | K4V2 | c4 | 13.840 | 16.209 | 15.187 ± 0.033 | -6.31 | 43% |
| Qwen3.5-4B | K3V3 | wiki | 9.383 | 9.705 | 9.627 ± 0.023 | -0.80 | 24% |
| Qwen3.5-4B | K3V3 | c4 | 13.840 | 14.163 | 14.120 ± 0.007 | -0.31 | 13% |
| Qwen3.5-4B | K2V16 | wiki | 9.383 | 9.644 | 9.640 ± 0.008 | -0.04 | 2% |
| Qwen3.5-4B | K2V16 | c4 | 13.840 | 14.087 | 14.086 ± 0.008 | -0.01 | 1% |
| Qwen3.5-2B | K16V2 | wiki | 11.811 | 16.616 | 15.090 ± 0.223 | -9.19 | 32% |
| Qwen3.5-2B | K16V2 | c4 | 17.464 | 23.224 | 22.050 ± 0.234 | -5.05 | 20% |
| Qwen3.5-2B | K2V2 | wiki | 11.811 | 17.970 | 16.376 ± 0.316 | -8.87 | 26% |
| Qwen3.5-2B | K2V2 | c4 | 17.464 | 24.693 | 23.884 ± 0.461 | -3.28 | 11% |
| Qwen3.5-2B | K4V2 | wiki | 11.811 | 16.642 | 15.149 ± 0.224 | -8.97 | 31% |
| Qwen3.5-2B | K4V2 | c4 | 17.464 | 23.307 | 22.138 ± 0.254 | -5.02 | 20% |
| Qwen3.5-2B | K3V3 | wiki | 11.811 | 12.473 | 12.382 ± 0.077 | -0.73 | 14% |
| Qwen3.5-2B | K3V3 | c4 | 17.464 | 18.320 | 18.205 ± 0.096 | -0.63 | 13% |
| Qwen3.5-2B | K2V16 | wiki | 11.811 | 12.206 | 12.186 ± 0.024 | -0.16 | 5% |
| Qwen3.5-2B | K2V16 | c4 | 17.464 | 17.864 | 17.846 ± 0.014 | -0.10 | 4% |
| Qwen3.5-9B | K16V2 | wiki | 7.761 | 9.013 | 8.477 ± 0.065 | -5.95 | 43% |
| Qwen3.5-9B | K16V2 | c4 | 12.033 | 13.380 | 12.845 ± 0.008 | -3.99 | 40% |
| Qwen3.5-9B | K2V2 | wiki | 7.761 | 9.394 | 8.807 ± 0.056 | -6.25 | 36% |
| Qwen3.5-9B | K2V2 | c4 | 12.033 | 13.743 | 13.173 ± 0.009 | -4.15 | 33% |
| Qwen3.5-9B | K4V2 | wiki | 7.761 | 9.026 | 8.492 ± 0.061 | -5.91 | 42% |
| Qwen3.5-9B | K4V2 | c4 | 12.033 | 13.394 | 12.860 ± 0.007 | -3.99 | 39% |
| Qwen3.5-9B | K3V3 | wiki | 7.761 | 7.990 | 7.924 ± 0.013 | -0.83 | 29% |
| Qwen3.5-9B | K3V3 | c4 | 12.033 | 12.273 | 12.212 ± 0.004 | -0.50 | 25% |
| Qwen3.5-9B | K2V16 | wiki | 7.761 | 7.930 | 7.917 ± 0.006 | -0.17 | 8% |
| Qwen3.5-9B | K2V16 | c4 | 12.033 | 12.197 | 12.198 ± 0.002 | +0.01 | -1% |

### 12.3 B1 phần 2: độ lợi theo lớp (V 2-bit chỉ ở một lớp; NLL RTN − NLL dither seed 0; dương = dither tốt hơn)

- Llama-3.2-3B: 28 lớp; tổng +0.0103 nats; lớp lợi nhất L0 +0.0056, L5 +0.0055, L2 +0.0042, L7 +0.0040; số lớp dither tệ hơn: 13
- Qwen3-1.7B: 28 lớp; tổng +0.0036 nats; lớp lợi nhất L16 +0.0118, L0 +0.0088, L27 +0.0088, L26 +0.0078; số lớp dither tệ hơn: 15
- Qwen3.5-4B: 8 lớp; tổng +0.0580 nats; lớp lợi nhất L31 +0.0418, L27 +0.0104, L19 +0.0037, L23 +0.0014; số lớp dither tệ hơn: 2
- Qwen3.5-2B: 6 lớp; tổng +0.0511 nats; lớp lợi nhất L23 +0.0686, L19 +0.0048, L3 +0.0033, L7 +0.0015; số lớp dither tệ hơn: 2
- Qwen3.5-9B: 8 lớp; tổng +0.0418 nats; lớp lợi nhất L27 +0.0243, L31 +0.0140, L7 +0.0021, L23 +0.0013; số lớp dither tệ hơn: 2

## 13. Quan sát mới rút ra từ phụ lục §12 (rà soát lần 5; chưa có trong mọi báo cáo trước)

1. **Độ lợi tập trung ở (các) lớp full-attention CUỐI.**
   - Qwen3.5-4B: lớp 31 (lớp attention cuối) đóng góp +0.042 trên tổng +0.058 nats (~72%).
   - Qwen3.5-2B: lớp 23 (cuối) +0.069, lớn hơn cả tổng +0.051; các lớp khác cộng lại hơi âm.
   - Qwen3.5-9B: lớp 27 và 31 (hai lớp cuối) +0.038 trên +0.042.
   - Dense: độ lợi theo lớp rải rác, gần 0, khoảng nửa số lớp âm.
   - ⇒ Giả thuyết mới **H3c**: tương quan lỗi V (và độ lợi) đến từ lớp attention gần đầu ra. Ở đó V có thể mang một thành phần chung lớn, và attention trải rộng để "tổng hợp" ngữ cảnh.
   - Dự đoán kiểm được:
     - chỉ dither lớp cuối đạt ≥ 70% độ lợi;
     - ρ_eff theo lớp cao nhất ở lớp cuối (đo lại từ `b0_acc.json` ở W1).
   - Hệ quả thực tế: một chính sách bit "lớp cuối được thêm 1 bit cho V" có thể cạnh tranh với dither. Phải đưa vào ma trận H5.
   - Lưu ý: Spearman theo lớp bị chi phối bởi đúng một lớp, nên thống kê theo lớp với 6–8 lớp rất mong manh.
2. **Mô hình lai Qwen3.5 rất bền với K 2-bit, còn dense thì không.** K2V16 (chỉ K 2-bit, KIVI per-channel) tăng PPL wiki:
   - Qwen3.5-4B +2.8%; 2B +3.3%; 9B +2.2%;
   - Llama-3.2-3B +63%; Qwen3-1.7B +30%.
   - Ở K2V2, dense sụp (Llama 28.4, Qwen3-1.7B 38.2 so với fp 7.7 / 16.3), trong khi Qwen3.5 chỉ tệ hơn K16V2 vài %.
   - Khớp với hybridquant (KV4 gần như miễn phí trên Qwen3.5).
   - Giải thích ứng viên:
     - chỉ 1/4 số lớp là attention;
     - cổng đầu ra;
     - head_dim 256 làm per-channel K ổn hơn.
   - Đây là **một hiệu ứng phụ thuộc kiến trúc thứ hai**, đáng báo trong cùng bài: với mô hình lai, ngân sách bit nên dồn sang V. V3 thêm cấu hình K2V3 / K2V2 + dither V vào H5.
3. **Không dither phía K.** Ở K3V3, dither cả K lẫn V làm dense tệ đi (Qwen3-1.7B +2.8% wiki, Llama +0.6%). Trên Qwen3.5, K3V3 chỉ còn −0.3 đến −0.8%. B0 cho thấy dither K làm read-out chính xác của K tệ hơn 7–23%. V3 chỉ dither V; mọi cấu hình có K lượng tử thì K dùng RTN.
4. **K4V2 ≈ K16V2**: chênh < 0.3% trên Qwen3.5 (4B +0.23%, 2B +0.16%, 9B +0.14% wiki), và ~1% trên dense (Llama +1.3%, Qwen3-1.7B +0.9%). K 4-bit per-channel mất rất ít. Cấu hình mặc định cho V3: K4 RTN + V2 (RTN hoặc dither).
5. **ρ_eff ở 3-bit:** Qwen3.5-4B 1.225 (9.4% số đầu > 1.5); 2B 1.119; dense ≈ 1.00. Độ lợi K3V3 nhỏ (−0.3 đến −0.8%) khớp với ρ_eff nhỏ. Thứ tự ρ ↔ độ lợi giữ cả ở 3-bit.
6. **Trên Qwen3-1.7B, dither V ở 3–4 bit hơi tệ hơn RTN** (read-out 1.004 / 1.011; Llama thì vẫn hơi tốt hơn, 0.993 / 0.997).
   - Dự đoán của lý thuyết: khi ρ ≈ 1, khử tương quan không được gì. Dither subtractive cho lỗi đều có phương sai Δ²/12. RTN trên phân bố thực có thể có phương sai nhỏ hơn thế, nên dither mất một ít.
   - ⇒ **Luật chọn:** chỉ bật dither khi ρ_eff đo được > ~1.1.

---

## 14. Bổ sung sau rà soát lần 6 (2026-12-13): đối chiếu toàn bộ F1/F2 với file gốc, lịch kiểm tra

### 14.1 Kết quả đối chiếu
- Đã đối chiếu từng số trong §2.2 (F1) và §2.4 (F2) với `plan_v2/f1/f1_results.csv` và `plan_v2/f2/results/f2_results.jsonl`: **khớp**. Lỗi chép số duy nhất tìm được trong cả 6 lượt rà là ở B1/R1 (4B c4 43% chứ không phải 44%; ρ của dither), đã sửa ở lượt 5.
- **Checkpoint F1 chưa liệt kê ở §2.2:**
  - EXL2 3.0bpw 2.9993; EXL2 4.5bpw 4.4997 (EXL2 4.0bpw: 3.999 linear, 4.94 toàn mô hình);
  - MR-GPTQ nvfp (ISTA) 4.5003; MXFP4 W4A4 GPTQ (amd) 4.25;
  - compressed-tensors w4a16 (RedHatAI) 4.1651; GPTQ 4bit (ModelCloud) 4.162;
  - AutoRound gptq 4bit sym và asym đều 4.162;
  - AutoAWQ int4 gs64 sym 4.3125 linear / 7.94 toàn mô hình.
- Định nghĩa trong F1: `whole_bpw` = tổng byte mọi tensor × 8 / 8.03e9 tham số (gồm embedding + lm_head). Riêng bảng overhead **không mới** (EXL2/llama.cpp và các bài QuIP#/AQLM/QTIP đã đếm codebook).
- **Cỡ tập đánh giá F2:** WikiText-2 test 288 627 token, C4 515 844 token (giống nhau cho mọi checkpoint).
- **KL / top-1 trên wiki** (F2_REPORT chỉ in cho c4):

| checkpoint | KL wiki | top-1 wiki |
|---|---|---|
| gptq-hq | 0.0450 | 0.9120 |
| awq-hq | 0.0487 | 0.9001 |
| autoround-4b | 0.0525 | 0.8992 |
| gptq-mc | 0.0925 | 0.8729 |
| nvfp4-nv | 0.0515 | 0.8993 |
| nvfp4-rh | 0.0430 | 0.9080 |
| mxfp4-fpq | 0.0644 | 0.8847 |
| bnb-nf4 | 0.0548 | 0.8968 |
| bnb-dyn | 0.0455 | 0.9015 |
| hqq-g64 | 0.0572 | 0.8943 |
| aqlm-2x8 | 0.3716 | 0.7527 |
| aqlm-1x16 | 0.2752 | 0.7810 |
| autoround-2b | 5.9961 | 0.1956 |
| gguf-Q4_K_M | 0.0195 | 0.9362 |
| gguf-Q4_K_S | 0.0222 | 0.9316 |
| gguf-IQ4_XS | 0.0256 | 0.9251 |
| gguf-Q3_K_M | 0.0634 | 0.8880 |
| gguf-IQ2_M | 0.2606 | 0.7758 |
| gguf-Q2_K | 0.2917 | 0.7674 |

### 14.2 Lịch kiểm tra (theo yêu cầu "xóa lịch kiểm tra", 2026-12-13)
- Đã xoá các scheduled task do phiên này tạo:
  - "QV1 hourly run" (cron `17 * * * *`, đã tắt từ 01:18);
  - "QV1 R1 push + F2 check";
  - "QV1 GPU fail-fast check" 1 và 2;
  - "QV1 mid-hour check";
  - "Check SDV falsifiers 4B + Llama".
- "Plan V1: probe + falsifier check" (loại một lần, đã chạy xong 12-12 15:39) ban đầu bị bộ phân loại an toàn chặn; sau khi chủ dự án cho phép thì đã xoá. **Đã xoá đủ 7/7 lịch của phiên này.**
- Phiên này **không còn lịch nào sẽ chạy**. Các scheduled task khác trong tài khoản thuộc dự án/phiên khác (ECG, qtri, Round 4, research_v1, Morning brief/Heartbeat) và không được động vào.
- Khi chạy V3, lập lịch mới theo mẫu cũ: một task theo giờ + runbook + state trên đĩa, tắt và xoá khi xong.

