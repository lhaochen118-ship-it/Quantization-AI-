# Chẩn đoán: vì sao `tier_row_fisher` thua GPTQ trên SmolLM2-1.7B tại W2g64 và W3g64

Phạm vi: chỉ phân tích offline, trên CPU, đọc `experiments/results/wq-*` (không chạy lại job nào, không sửa `qlab/*.py` hay `results/**`).
Script: `experiments/analysis/smol_diag_*.py` (chạy trong thư mục `experiments/analysis/`; JSON đầu ra nằm cạnh script).
Mọi số liệu tính bằng nats của NLL trung bình theo window (= ln PPL) trên WikiText-2, trừ khi ghi khác. "Tier" là biến thể được chọn theo C4
trong {`tier_row_fisher`, `tier_row_fisher_234`}. "Best GPTQ" là GPTQ tốt nhất trong {act_order=True, act_order=False (`-gptqnoact`)}, cũng chọn theo C4.

---

## 0. Kết luận (TL;DR)

1. **Không có bug trong kế toán byte (mục 4).** Ở mọi cell, bpw của tier ≤ budget, sai khác ≤ 7·10⁻⁴ bpw (bảng 4.1). Tier dùng g128 cho cả ba khâu
   (đo E ở pass 1, chi phí `row_bits_cost(...,128)`, và `qfn → gptq_group(..., group=128)`), còn target gXX chỉ quy định budget. Đây là thiết kế PGRE
   ("ở cùng số byte: tier theo hàng tại g128 so với nhóm đều mịn hơn"), và khớp với code. Có một bất đối xứng nhỏ, có chủ đích và mang tính bảo thủ:
   baseline GPTQ no-act vẫn bị tính 32 bit/cột cho `g_idx` (~0.01 bpw), tức là budget hơi bất lợi cho baseline, không phải cho tier.
2. **Nguyên nhân chính là bất đối xứng act_order, không phải độ hạt (granularity) hay độ dị biệt Fisher.** Pipeline tier bị cố định ở GPTQ **act_order=True**
   (E đo bằng act_order, quantize cuối cũng act_order). Riêng trên SmolLM2, act_order gây hại end-to-end rất nặng: ln PPL(act) − ln PPL(noact) =
   **+0.63 (W3g128), +0.64 (W3g64), +0.54 (W3g32), +1.83 (W2g64), +2.28 (W2g32)**. Trên Qwen3 penalty này ≤ 0 (1.7B: act tốt hơn 0.18–1.1 nats; 4B: ≈0).
   Vì vậy baseline "best GPTQ" của SmolLM2 luôn là bản no-act. Đây là lợi thế best-of-2 mà tier không được hưởng.
3. **So trong cùng họ quantizer (act_order), tier thắng ở mọi cell SmolLM2 với biên độ lớn:** W2g64 **−1.32** [−1.72, −1.00], W3g64 **−0.63** [−0.66, −0.60],
   W3g32 −0.57, W3g128 −0.67, W2g32 −2.68. Cell thua chỉ xuất hiện khi so với GPTQ no-act:
   ΔNLL(tier − best) = [tier − GPTQ_act@g] + [act handicap @g] = −1.319 + 1.831 = **+0.512** (W2g64); −0.627 + 0.635 = **+0.008** (W3g64).
4. **"Vì sao lại là g64":** ở W3, phần lợi của tier gần như bị act-handicap triệt tiêu ở *mọi* group size (biên độ −0.040 / +0.008 / −0.028 cho g128/g64/g32).
   g64 là điểm cán cân lật, vì bước 128→64 là bước granularity hiệu quả nhất tính theo byte: **0.77 nats/bpw** đối với GPTQ, so với 0.72 nats/bpw cho tier
   cùng lượng byte thêm. Ở bước 64→32, granularity bão hòa (0.39 so với 0.45 nats/bpw), nên tier lại thắng. Trên Qwen3, tier luôn hiệu quả hơn (tỉ lệ tier/gran = 1.22–1.63).
5. **Bác bỏ:** (a) SmolLM2 có ít dị biệt khai thác được: Gini toàn cục của marginal value/bit là 0.739, so với 0.745/0.736 của Qwen, và mức giảm proxy dự đoán tương đương Qwen3-4B.
   (b) Trọng số SmolLM2 có cấu trúc outlier trong hàng khiến g64 đặc biệt có lợi: mức giảm sai số RTN khi đi 128→64 là 0.204/0.216 (b2/b3), y hệt Qwen (0.201–0.221);
   mức giảm distortion theo layer (GPTQ no-act, đầu vào FP) 0.21–0.26, cũng như Qwen. (c) Allocation bệnh lý: phân bố bit ở W2g64/W3g64 gần như trùng ba model.
   (d) Thua do vài window đuôi nặng: không đúng, xem mục 5.
6. **Proxy Σ F·E thất bại đúng ở chiều act/no-act:** ở cấp layer (đầu vào FP), act_order *giảm* distortion của SmolLM2 (ln A/N = −0.15 đến −0.20),
   nhưng end-to-end lại *tăng* NLL +0.63. Với Qwen3-1.7B thì ngược lại (proxy nói act tệ hơn +3.25, chủ yếu do layer 2 `down_proj`, nhưng end-to-end act tốt hơn −0.25).
   Proxy cũng không có khái niệm đối thủ g64: `pred_uniform` = None khi g ≠ 128.

---

## 1. Tiền đề: độ dị biệt của Fisher và của marginal value (`smol_diag_dr.py`)

Dùng `dr_curves.pt` của job w3g64. Đối chiếu với job w2g64 cho log-corr(F) ≥ 0.99999999 và log-corr(E₃) = 1.0, tức dr_curves tất định và không phụ thuộc target.

**Bảng 1.1. Trung vị theo ma trận của Gini(F) trong mỗi ma trận** (q, k, v, o, gate, up, down, ALL)

| model | q | k | v | o | gate | up | down | ALL |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.77 | 0.56 | 0.29 | 0.12 | 0.39 | 0.49 | 0.14 | 0.37 |
| Qwen3-4B | 0.75 | 0.56 | 0.30 | 0.11 | 0.41 | 0.43 | 0.12 | 0.38 |
| SmolLM2-1.7B | 0.77 | **0.81** | 0.29 | **0.05** | **0.24** | **0.30** | **0.06** | **0.28** |

Tỉ trọng của top-10% hàng trong tổng F (ALL): 0.27 / 0.29 / 0.24. Gini của F·(E₂−E₃) (ALL): 0.37 / 0.39 / 0.32.

**Bảng 1.2. Thứ thực sự được waterfilling khai thác: dị biệt toàn cục của marginal value trên mỗi bit** (F·ΔE/cols, gộp mọi hàng)

| model | Gini v₂₃ | top-1% | top-10% | Gini v₃₄ |
|---|---|---|---|---|
| Qwen3-1.7B | 0.745 | 0.38 | 0.70 | 0.79 |
| Qwen3-4B | 0.736 | 0.33 | 0.68 | 0.74 |
| SmolLM2-1.7B | 0.739 | 0.32 | 0.72 | 0.75 |

**Bảng 1.3. Phân bố khối lượng Σ F·E₃ theo loại module và theo độ sâu**

| model | q | k | v | o | gate | up | down | đầu / giữa / cuối |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | .02 | .06 | .17 | .03 | .08 | .08 | **.57** (riêng `2.down_proj`: 47%) | .64/.10/.25 |
| Qwen3-4B | .05 | .17 | .27 | .05 | .11 | .14 | .22 | .38/.22/.39 |
| SmolLM2-1.7B | .03 | .05 | **.45** | .04 | .10 | .13 | .20 | .41/.27/.32 |

Gợi ý mức giảm proxy (ln pred_tier/pred_unif_g128, tier đầy đủ) tại budget W3g64: Qwen-1.7B −1.53, Qwen-4B −1.03, **SmolLM2 −1.06**.

→ Trong từng ma trận, F của SmolLM2 kém dị biệt hơn (ở o/gate/up/down), nhưng phần mà allocator khai thác thực sự (marginal value toàn cục và mức giảm dự đoán) **ngang Qwen3-4B**.
Giả thuyết "SmolLM2 thiếu heterogeneity" **bị bác bỏ** với tư cách nguyên nhân: Qwen3-4B có cùng tiềm năng mà vẫn thắng mọi cell g64.
Điểm riêng của SmolLM2 là 45% khối lượng distortion nằm ở `v_proj` (các layer đầu: 2, 3, 4, 5, 8, 9 nằm trong top-8).

## 2. Độ tin cậy của proxy (`smol_diag_proxy.py`)

κ = ΔNLL thực (so với bf16) / Σ F·E dự đoán. Proxy được xây cho đúng một quantizer: GPTQ act_order, g128, đầu vào FP.

**Bảng 2.1. κ**

| model | cell | κ GPTQ-act g128 | κ GPTQ-noact g128 | κ tier-full | κ tier-234 |
|---|---|---|---|---|---|
| Qwen3-1.7B | W3g128 | 0.40 | 0.71 | 1.16 | 0.81 |
| Qwen3-1.7B | W3g64 | – | – | 1.10 | 0.72 |
| Qwen3-4B | W3g128 | 0.63 | 0.63 | 1.38 | 1.06 |
| Qwen3-4B | W3g64 | – | – | 1.31 | 0.96 |
| SmolLM2 | W3g128 | **1.81** | 0.70 | **2.82** | 1.26 |
| SmolLM2 | W3g64 | – | – | 1.74 | 1.23 |
| SmolLM2 | W2g64 | – | – | **4.65** | **4.28** |
| Qwen3-1.7B / 4B | W2g64 | – | – | 2.26 / 3.09 | 1.67 / 1.84 |

Nhận xét:
- (a) κ(tier-full) gấp khoảng 1.4–2.2 lần κ(tier-234) ở mọi model: proxy định giá thấp thiệt hại của hàng 0-bit (thiệt hại không cộng tính). Vì thế C4 gần như luôn chọn `_234`.
- (b) Trên SmolLM2, κ của GPTQ-act gấp 2.6 lần κ của GPTQ-noact (1.81 so với 0.70), trong khi trên Qwen3-4B hai giá trị bằng nhau. Nghĩa là cùng một Σ F·E nhưng end-to-end tệ hơn 2.6 lần khi dùng act_order. Proxy **không nhìn thấy** penalty này.
- (c) Kiểm chứng trực tiếp ở cấp layer (`smol_diag_layer.py`, CPU, 16×512 token C4, đầu vào FP, D = Σ F·(w−q)H(w−q)ᵀ):

| model (layers) | ln D(act)/D(noact) @g128, b2 / b3 | ln PPL act − noact end-to-end (W2g128 / W3g128) |
|---|---|---|
| SmolLM2 (2, 12, 22) | **−0.15 / −0.20** (act tốt hơn ở 12/12 khối) | −0.80 / **+0.63** |
| Qwen3-1.7B (2, 14, 26) | +2.47 / +3.25 (do riêng `2.down_proj` +3.0/+3.8; các khối còn lại −0.1 đến −1.0) | −1.13 / **−0.25** |

  Như vậy proxy xếp hạng act/no-act **ngược dấu** với thực tế trên cả hai model. Penalty act_order của SmolLM2 là hiệu ứng lan truyền tuần tự/phi tuyến
  mà đo distortion theo từng layer với đầu vào FP không bắt được.
- (d) Proxy không xếp hạng được tier với GPTQ-g64, vì E chỉ được đo ở g128 (`pred_uniform` trả None khi g0 ≠ 128). Trong phạm vi nó được định nghĩa
  (tier so với GPTQ-act g128 cùng bit), proxy xếp hạng **đúng dấu ở 21/21 cell** (Q-4B W2g128 −0.004 ≈ hòa). Ở SmolLM2, mức lợi thực tế còn *lớn hơn* dự đoán
  (ln excess-ratio thực −1.06 so với dự đoán −0.69 ở W3g128): allocator vô tình "sửa" một phần pathology act_order bằng cách dồn bit vào `v_proj`.

## 3. Allocation (`smol_diag_alloc.py`)

**Bảng 3.1. Bit trung bình / tỉ lệ weight ở 2 bit theo module, biến thể được chọn**

| cell | model | ALL mean | f(2b) | f(≥4b) | v_proj | k_proj | o_proj | down |
|---|---|---|---|---|---|---|---|---|
| W2g64 | Qwen-1.7B | 2.131 | 0.892 | 0.023 | 3.34 | 2.61 | 2.07 | 2.07 |
| W2g64 | Qwen-4B | 2.133 | 0.887 | 0.020 | 3.42 | 2.83 | 2.03 | 2.16 |
| W2g64 | **SmolLM2** | 2.132 | 0.898 | 0.029 | 3.32 | 2.14 | 2.04 | 2.06 |
| W3g64 | Qwen-1.7B | 3.139 | 0.113 | 0.253 | 3.96 | 3.59 | 3.11 | 3.43 |
| W3g64 | Qwen-4B | 3.141 | 0.118 | 0.259 | 3.99 | 3.78 | 3.12 | 3.46 |
| W3g64 | **SmolLM2** | 3.139 | 0.041 | 0.180 | 3.92 | 2.94 | 3.46 | 3.13 |
| W2g32 (thắng) | SmolLM2 | 2.411 | 0.646 | 0.057 | 3.69 | 2.32 | 2.90 | 2.53 |
| W3g32 (thắng) | SmolLM2 | 3.434 | 0.026 | 0.460 | 3.93 | 3.14 | 3.96 | 3.77 |

Cả hai cell thua đều là `_234`, nên không có hàng nào bị zero hóa (f₀ = 0). Phân bố bit theo độ sâu phẳng (2.12/2.12/2.16; 3.09/3.12/3.21).
Ở budget g64, tier thực chất là "W{b}g128 + nâng ~10% weight (chủ yếu `v_proj`)" ở **cả ba model**, không có gì bệnh lý riêng cho SmolLM2.
Khác biệt duy nhất (k_proj ít bit hơn, o_proj nhiều bit hơn) là hệ quả của Fisher và không đi kèm dấu hiệu thất bại.
→ Giả thuyết allocation bệnh lý (zero-row, dồn bit vào một layer, embedding) **bị bác bỏ**.

## 4. Kế toán byte và group size (`smol_diag_ppl.py`, đọc code `jobs.py`)

Kết quả đọc code:
- Budget: `budget_bpw = bpw_uniform(b0, g0)` = Σ matrix_bits([b0]·r, c, g0, act_order=True)/W. Tức g0 chỉ quyết định budget.
- Tier: pass 1 `gptq_quantize(..., group=128, act_order=True)`; chi phí `row_bits_cost(b, c, 128)` cộng `fixed_tier_overhead = 32c + 20r`; kiểm tra
  `exact_bpw(... 128 ...) ≤ budget`; quantize cuối `gptq_group(mods, H, bits, group=128)` (act_order mặc định = True). Ba khâu nhất quán với nhau ở g128,
  đúng thiết kế PGRE.

**Bảng 4.1. Kiểm tra cân bằng byte (bpw)**

| cell | Qwen-1.7B GPTQ / tier | Qwen-4B | SmolLM2 |
|---|---|---|---|
| W2g64 | 2.2930 / 2.2930 | 2.2897 / 2.2897 | 2.2910 / 2.2910 |
| W3g64 | 3.3086 / 3.3083 | 3.3053 / 3.3051 | 3.3066 / 3.3064 |
| W3g32 | 3.6055 / 3.6054 | 3.6022 / 3.6022 | 3.6035 / 3.6028 |

Max |budget − tier| = 7·10⁻⁴ bpw, luôn về phía tier dùng ít byte hơn. **Không có bug.** Lưu ý nhỏ: baseline no-act vẫn bị tính 32 bit/cột cho g_idx
(≈32/rows ≈ 0.004–0.016 bpw/ma trận, trung bình ~0.01 bpw). Khoản này bất lợi cho baseline, nên không giải thích được việc tier thua.

**Bảng 4.2. Phân rã chính xác ΔNLL(tier − best GPTQ@g) = [tier − GPTQ_act@g] + [GPTQ_act@g − best@g]** (wt2, nats)

| model | W2g64 | W3g128 | W3g64 | W3g32 | W2g32 |
|---|---|---|---|---|---|
| Qwen-1.7B | −0.374 + 0 | −0.081 + 0 | −0.052 + 0 | −0.049 + 0 | −0.541 + 0 |
| Qwen-4B | −0.238 + 0.006 | −0.025 − 0.002 | −0.021 − 0.009 | −0.024 − 0.001 | −0.350 + 0.001 |
| **SmolLM2** | **−1.319 + 1.831 = +0.512** | −0.671 + 0.631 = −0.040 | **−0.627 + 0.635 = +0.008** | −0.566 + 0.538 = −0.028 | −2.676 + 2.275 = −0.401 |

(W4g128 SmolLM2: −0.042 + 0.048 = +0.007, ở mức hòa.)

**Bảng 4.3. Giả thuyết của coordinator: gain_granularity với gain_tier** (gốc chung: GPTQ tốt nhất tại g128 cùng bit)

| model | cell | gain_gran = NLL(best g128) − NLL(best g) | gain_tier = NLL(best g128) − NLL(tier) | tier/gran | nats/bpw gran / tier |
|---|---|---|---|---|---|
| Qwen-1.7B | W2g64 | 1.147 | 1.521 | 1.33 | 8.2 / 10.8 |
| Qwen-1.7B | W3g64 | 0.083 | 0.136 | 1.63 | 0.56 / 0.91 |
| Qwen-1.7B | W3g32 | 0.152 | 0.201 | 1.32 | 0.34 / 0.45 |
| Qwen-4B | W2g64 | 0.924 | 1.156 | 1.25 | 6.6 / 8.2 |
| Qwen-4B | W3g64 | 0.048 | 0.069 | 1.44 | 0.32 / 0.46 |
| Qwen-4B | W3g32 | 0.090 | 0.113 | 1.26 | 0.20 / 0.25 |
| **SmolLM2** | **W2g64** | 3.841 | 3.329 | **0.87** | 27.3 / 23.7 |
| SmolLM2 | W2g32 | 5.480 | 5.881 | 1.07 | 13.0 / 13.9 |
| **SmolLM2** | **W3g64** | 0.115 | 0.106 | **0.93** | 0.77 / 0.72 |
| SmolLM2 | W3g32 | 0.172 | 0.201 | 1.16 | 0.39 / 0.45 |

Byte thêm so với g128: +0.141 (b2) / +0.148 (b3) bpw ở g64, +0.42/+0.45 bpw ở g32.

Giả thuyết đúng ở mức hiện tượng: chỉ SmolLM2 tại g64 có tier/gran < 1. Nhưng *nguồn gốc* của tỉ lệ thấp này không phải vì SmolLM2 "ưa" group mịn hơn:
- **Tính theo NLL tương đối, gain_gran của ba model gần nhau:** 128→64 ở W3 lấy đi 29% (SmolLM2, so với no-act g128), 27% (Q-1.7B), 24% (Q-4B) phần NLL dư so với bf16.
  Cái thấp bất thường là gain_tier của SmolLM2: 27% so với 44% / 34%, vì tier xuất phát từ quantizer act_order bị handicap.
- **Phía weight** (`smol_diag_weights.py`, RTN thứ tự tự nhiên, 512 hàng/ma trận, mọi layer): ln(MSE g128/g64) = 0.204 / 0.206 / 0.201 (b2; SmolLM2 / Q-1.7B / Q-4B);
  b3: 0.216 / 0.221 / 0.213. Kurtosis hàng 3.47 / 3.55 / 4.23. Tỉ lệ nhóm 128 có hai nửa chênh range > 1.5×: 5.7% / 6.0% / 5.5%. **Như nhau.**
- **Phía layer** (`smol_diag_layer.py`, có Hessian): ln D(N128)/D(N64) = 0.26 / 0.21 (SmolLM2 b2/b3). Với Qwen-1.7B, mỗi khối (trừ `2.down_proj`) là 0.21–0.37. **Như nhau.**
  Bước 64→32 cho 0.27/0.26 (SmolLM2), tức log-distortion giảm gần tuyến tính theo log(group), trong khi chi phí byte của bước 64→32 gấp đôi bước 128→64.
  Điều này giải thích vì sao **g64 là điểm hiệu quả nhất của granularity tính trên mỗi byte**, ở mọi model.

Tổng hợp: ở W3, tier SmolLM2 có hiệu quả trên mỗi byte (0.72 nats/bpw) gần bằng granularity (0.77) chỉ vì nó phải trả act-handicap 0.63 nats ở mọi g.
Bước 128→64 rẻ và hiệu quả nhất nên lật cán cân sang dương rất nhỏ (+0.008). Ở g32, granularity bão hòa nên tier lại thắng (−0.028).

## 5. Phân tích theo window (`smol_diag_window.py`)

**Bảng 5.1. d = NLL_tier − NLL_bestGPTQ theo window** (wt2: 148 window với SmolLM2)

| cell | mean [95% CI] | median | P(d>0) | top-5 window / tổng | mean bỏ top 5% | corr(d, NLL_GPTQ) | C4 mean [CI] |
|---|---|---|---|---|---|---|---|
| Smol W2g64 | +0.512 [+0.23, +0.74] | **+0.841** | **0.89** | 0.10 | +0.455 | **−0.97** | +0.098 [−0.23, +0.38] |
| Smol W3g64 | +0.008 [+0.004, +0.013] | +0.006 | 0.60 | 0.31 | +0.005 | −0.01 | +0.013 [+0.009, +0.016] |
| Smol W3g32 (thắng) | −0.028 | −0.026 | 0.08 | – | −0.031 | +0.04 | −0.013 |
| Q-4B W2g64 (thắng) | −0.232 | −0.228 | 0.03 | – | −0.246 | −0.21 | −0.259 |

- **W2g64 là dịch chuyển đồng đều, không phải đuôi nặng.** Median lớn hơn mean, 89% window dương, top-5 window chỉ đóng góp 10%.
  corr = −0.97 nghĩa là tier tương đối tốt hơn ở đúng những window mà GPTQ tệ nhất: cả hai mô hình đều đang **sụp đổ** (PPL 1034 so với 620; bf16 là 8.1),
  và hiệu NLL chủ yếu phản ánh mức "phẳng" của phân phối đầu ra. Trên C4 hiệu này **không có ý nghĩa thống kê** (+0.10, CI chứa 0).
  Nếu chọn biến thể theo wt2 (`tier_row_fisher`, 6.727), mức thua là +0.30. Khuyến nghị: báo cáo W2g64 SmolLM2 như một cell thuộc regime sụp đổ.
- **W3g64 là hiệu ứng nhỏ, có ý nghĩa thống kê nhưng có độ lớn ≈ 0** (+0.008 nats ≈ +0.8% PPL), phân bố khá đều (60% window dương, không có đuôi).

## 6. Kết luận theo giả thuyết

| giả thuyết | kết quả | bằng chứng chính |
|---|---|---|
| H1: SmolLM2 ít heterogeneity khai thác được | **Bác bỏ** (chỉ đúng một phần trong từng ma trận) | Gini v/bit toàn cục 0.739 so với 0.736–0.745; mức giảm proxy W3g64 −1.06 so với −1.03 (Q-4B) |
| H2: proxy Σ F·E sai trên SmolLM2 | **Ủng hộ, ở chiều act/no-act** | κ_act/κ_noact = 2.6 (SmolLM2) so với 1.0 (Q-4B); ở cấp layer act tốt hơn (−0.20) nhưng end-to-end +0.63 |
| H3: allocation bệnh lý (zero-row, dồn bit) | **Bác bỏ** | cell thua là `_234`, f₀ = 0; phân bố bit ở g64 trùng Qwen |
| H4a: bug kế toán g64 | **Bác bỏ** | bpw khớp đến 7·10⁻⁴; g128 là thiết kế |
| H4b: SmolLM2 hưởng lợi từ g64 bất thường (weight/outlier) | **Bác bỏ ở cấp weight/layer**; đúng ở cấp hiện tượng NLL vì handicap | ln MSE 128→64: 0.204 / 0.206 / 0.201; layer 0.21–0.26 ở cả hai model |
| H4c: tier bị cố định act_order, trong khi baseline là best-of{act, noact} | **Ủng hộ mạnh (nguyên nhân chính)** | phân rã bảng 4.2: handicap +0.63/+1.83 ≈ gain của tier; trong cùng họ act, tier thắng mọi cell (−0.04 đến −2.7) |
| H5: đuôi nặng theo window | **Bác bỏ** | W2g64: 89% window dương, top-5 chỉ chiếm 10%; C4 không có ý nghĩa thống kê |

Một câu cho paper: *"On SmolLM2 the row-tier allocator gains 0.57–2.7 nats over GPTQ with the same (act-order, g128) quantizer, but act-order itself costs SmolLM2
0.54–2.3 nats end-to-end, which the layer-wise FP-input Fisher proxy predicts with the wrong sign. The residual is ≈0 at W3 for every group size and tips positive
only at g64, where halving the group is the most byte-efficient granularity step (0.77 nats/bpw vs 0.72 for tiers)."*

## 7. Khuyến nghị sửa

1. **Công bằng protocol (quan trọng nhất):** cho tier được chọn act_order ∈ {True, False} giống baseline. Cụ thể: thêm `act_order` vào `cfg` của pass 1 và
   `qfn`, đo E bằng cùng quantizer, rồi chọn theo C4 như đang làm với biến thể. Phép thử rẻ nhất trên GPU: chạy `tier_row_fisher_234` với act_order=False cho
   SmolLM2 W3g64/W2g64/W3g128. Dự báo: ở W3g64, nếu tier giữ mức lợi tương đối 27–44% trên phần NLL dư của no-act g128 (0.397), gain sẽ là 0.11–0.17,
   so với gran 0.115, tức từ hòa đến thắng. Dự báo này chưa được kiểm chứng.
2. **Chọn act_order theo model bằng một tiêu chí end-to-end** (ví dụ ΔNLL trên 8 mẫu calib của GPTQ uniform act với no-act ở g128). Không dùng proxy theo layer,
   vì nó cho sai dấu trên cả SmolLM2 lẫn Qwen3-1.7B (mục 2c).
3. **Đưa group size vào tập lựa chọn của allocator** (PGRE đầy đủ): mỗi hàng/ma trận chọn (b, g) ∈ {2,3,4}×{128,64,32}, đo E ở các g tương ứng
   (pass 1 tốn thêm khoảng 3×). Khi đó GPTQ-uniform-g64 nằm trong không gian tìm kiếm, nên proxy không còn mù với đối thủ, và tier không thể thua do granularity.
   Ở mức tối thiểu: đo E thêm ở g64 để báo `pred_uniform` cho mọi target.
4. **Bỏ tier 0-bit hoặc phạt nó** (κ_full ≈ 1.4–2.2·κ_234 ở mọi model), hoặc dùng `_kcal`. Thực tế C4 đã gần như luôn chọn `_234`.
5. **Báo cáo:** tách các cell có PPL GPTQ > 100 (SmolLM2 W2g128/W2g64, Qwen W2g128) thành "collapse regime". Ghi rõ baseline là best-of-2 theo act_order.
   Thêm cột "so với GPTQ cùng act_order" để trình bày lợi ích allocation thuần.
6. **Điều tra tiếp (GPU):** vì sao act_order gây hại end-to-end cho SmolLM2 dù có lợi ở từng layer. Gợi ý: so sánh sequential GPTQ act với no-act khi chỉ
   quantize một tiền tố layer, và kiểm tra các kênh massive-activation (top FE₃: `1.down_proj`, `v_proj` các layer 2–9). Có thể thử thêm `static_groups=True`.

## Phụ lục: tệp

- `smol_diag_common.py`: helper (đọc kết quả, dr_curves, bản sao `lagrangian_alloc`/`row_bits_cost`).
- `smol_diag_ppl.py` → `smol_diag_ppl.json`: bảng PPL, bpw, act với no-act, gain_gran với gain_tier.
- `smol_diag_decomp.py` → `smol_diag_decomp.json`: phân rã chính xác.
- `smol_diag_dr.py` → `smol_diag_dr.json`: mục 1 và dự đoán proxy theo budget.
- `smol_diag_proxy.py` → `smol_diag_proxy.json`: κ.
- `smol_diag_alloc.py` → `smol_diag_alloc.json`: mục 3.
- `smol_diag_window.py` → `smol_diag_window.json`: mục 5.
- `smol_diag_weights.py` → `smol_diag_weights_{smol17,q17b,q4b}.json`: granularity phía weight (đọc safetensors từ scratchpad assets).
- `smol_diag_layer.py`, `smol_diag_layer_report.py` → `smol_diag_layer_{smol17,q17b}.json`: probe theo layer trên CPU (import `qlab.py` ở chế độ chỉ đọc,
  calib 16×512; chỉ dùng cho so sánh tương đối).
