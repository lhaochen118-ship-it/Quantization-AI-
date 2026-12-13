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
- Kết quả chung: dither cho ρ ≈ 1.000–1.007, khớp lý thuyết (=1). K linear / exact ở 4-bit là 0.998.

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
- Phần khoảng cách tới fp được dither đóng (wiki / c4): 2B 32% / 20%; 4B 46% / 44%; 9B 43% / 40%.
- Thứ tự ρ đồng biến với độ lợi trên 4 mô hình. Mới 4 điểm, nên chỉ là gợi ý.

### 2.8 Prior-art cho hướng R1 (`plan_v2/b1/r1/prior_art_check.md`; mới đọc abstract/tóm tắt)
- Trùng ~15%.
- Gần nhất: 2609.39185, Weyl dither low-discrepancy cho cache trạng thái hồi quy Mamba. Bài này không xét V của attention và không so sánh với dense.
- 2611.38968 **giả định** lỗi KV độc lập theo token trên Qwen3.5. Dữ liệu B0 của ta mâu thuẫn trực tiếp với giả định này.
- Ý tưởng cơ chế xuất hiện rải rác ở 2611.11780, 2609.30950, 2610.15709, 2604.12374.
- Liên quan xa: 2610.36950, 2612.08134, 2610.16289.
- WitCert 2607.28699 và HyperQuant 2606.23406 dùng dither nhưng không báo cáo mô hình lai. HyperQuant có kết quả dither lẫn lộn trên Llama-3.1-8B dense, khớp với việc ta thấy dense không có lợi.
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
