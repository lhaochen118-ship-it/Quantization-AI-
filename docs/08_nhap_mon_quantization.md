# 08 — Nhập môn Quantization AI: kiến thức cốt lõi, hướng nghiên cứu và nền tảng cần học

> Dành cho người mới bắt đầu. Đọc từ trên xuống, không cần biết trước về quantization.
> Chỉ cần biết Python cơ bản và đã nghe qua về mạng nơ-ron.
> Muốn đi sâu vào bản đồ nghiên cứu của dự án thì đọc tiếp [`01_survey.md`](01_survey.md).

---

## Mục lục

1. [Quantization là gì? Giải thích bằng một ví dụ đời thường](#1-quantization-là-gì)
2. [Vì sao cần quantization?](#2-vì-sao-cần-quantization)
3. [Các con số trong máy tính: FP32, FP16, BF16, INT8, INT4, FP8, FP4](#3-các-con-số-trong-máy-tính)
4. [Công thức cốt lõi: scale, zero-point, làm tròn](#4-công-thức-cốt-lõi)
5. [Lượng tử hoá cái gì, theo đơn vị nào?](#5-lượng-tử-hoá-cái-gì-theo-đơn-vị-nào)
6. [Kẻ thù số 1: outlier](#6-kẻ-thù-số-1-outlier)
7. [Bản đồ các họ phương pháp](#7-bản-đồ-các-họ-phương-pháp)
8. [Đánh giá một mô hình đã lượng tử hoá thế nào cho đúng](#8-đánh-giá-cho-đúng)
9. [Các hướng nghiên cứu đang mở (cuối 2026)](#9-các-hướng-nghiên-cứu-đang-mở)
10. [Kiến thức nền cần có](#10-kiến-thức-nền-cần-có)
11. [Lộ trình tự học đề xuất](#11-lộ-trình-tự-học-đề-xuất)
12. [Tài liệu đọc theo thứ tự](#12-tài-liệu-đọc-theo-thứ-tự)
13. [Những lỗi người mới hay mắc](#13-những-lỗi-người-mới-hay-mắc)
14. [Bảng thuật ngữ](#14-bảng-thuật-ngữ)

---

## 1. Quantization là gì?

**Ví dụ đời thường.** Bạn đo chiều cao cả lớp bằng thước có vạch tới mm: 165,3 cm; 171,8 cm…
Nếu chỉ được phép ghi số nguyên cm thì 165,3 → 165, 171,8 → 172. Bạn mất một chút độ chính xác,
nhưng mỗi con số giờ gọn hơn, dễ lưu, dễ tính hơn. Đó chính là **lượng tử hoá (quantization)**:

> **Thay các số "liên tục, chi tiết" bằng các số thuộc một tập hữu hạn, ít giá trị hơn,
> sao cho mất mát thông tin là nhỏ nhất có thể.**

Trong AI, "các số" là **trọng số (weights)** và **kích hoạt (activations)** của mạng nơ-ron.
Một mô hình ngôn ngữ lớn (LLM) có hàng tỷ trọng số, mỗi trọng số thường lưu bằng 16 bit.
Quantization nén chúng xuống 8 bit, 4 bit, thậm chí 2 bit hoặc ít hơn.

Câu hỏi trung tâm của cả lĩnh vực chỉ là:

> **Làm sao dùng ít bit nhất mà mô hình vẫn "thông minh" gần như cũ, và thực sự chạy nhanh hơn / tốn ít bộ nhớ hơn trên phần cứng thật?**

---

## 2. Vì sao cần quantization?

| Lợi ích | Giải thích dễ hiểu |
|---|---|
| **Giảm bộ nhớ** | Mô hình 7 tỷ tham số: FP16 ≈ 14 GB → INT8 ≈ 7 GB → INT4 ≈ 3,5 GB (+ một chút cho scale). Từ "cần GPU server" thành "chạy được trên laptop/điện thoại". |
| **Tăng tốc** | Khi LLM sinh từng token, GPU chủ yếu **chờ đọc trọng số từ bộ nhớ** chứ không phải chờ tính toán. Trọng số nhỏ hơn 4 lần → đọc nhanh hơn gần 4 lần. |
| **Tiết kiệm năng lượng** | Di chuyển dữ liệu tốn điện hơn tính toán rất nhiều. Phép nhân số nguyên 8 bit rẻ hơn nhiều so với số thực 32 bit. |
| **Giảm chi phí** | Phục vụ nhiều người dùng hơn trên cùng một GPU; đưa AI lên thiết bị biên (điện thoại, xe hơi, camera) với NPU. |

**Cái giá phải trả:** mỗi lần làm tròn là một sai số nhỏ. Hàng tỷ sai số nhỏ cộng dồn qua
hàng chục lớp có thể làm mô hình "ngu đi" rõ rệt. Toàn bộ nghệ thuật quantization là
**kiểm soát sai số này**.

---

## 3. Các con số trong máy tính

### 3.1 Số nguyên (INT)

- **INT8**: 256 giá trị, từ −128 đến 127.
- **INT4**: 16 giá trị, từ −8 đến 7.
- **INT2**: 4 giá trị. **Ternary (1,58 bit)**: chỉ {−1, 0, +1}.

Số nguyên **cách đều nhau**: khoảng cách giữa hai số liên tiếp luôn bằng 1 (sau khi nhân với scale).

### 3.2 Số thực dấu phẩy động (FP)

Một số FP gồm 3 phần: **dấu (sign)**, **số mũ (exponent)**, **phần định trị (mantissa)**,
giống cách viết khoa học 1,25 × 2³.

| Định dạng | Bit (dấu/mũ/định trị) | Ghi chú |
|---|---|---|
| FP32 | 1/8/23 | Chuẩn huấn luyện truyền thống |
| FP16 | 1/5/10 | Dải giá trị hẹp, dễ tràn số |
| BF16 | 1/8/7 | Dải rộng như FP32, độ chính xác thấp hơn; chuẩn phổ biến cho LLM |
| FP8 E4M3 | 1/4/3 | Giá trị lớn nhất 448; hay dùng cho weights/activations |
| FP8 E5M2 | 1/5/2 | Dải rộng hơn (tới 57344); hay dùng cho gradient |
| FP4 E2M1 | 1/2/1 | Chỉ có các giá trị ±{0; 0,5; 1; 1,5; 2; 3; 4; 6} |

**Điểm khác biệt quan trọng:** số FP **không cách đều** — dày đặc gần 0, thưa dần khi ra xa.
Điều này hợp với phân phối trọng số (đa số gần 0, ít số lớn).

### 3.3 Định dạng "microscaling" (block scaling) — xu hướng phần cứng mới

FP4 trần trụi quá ít giá trị, nên phần cứng mới gắn thêm **một scale chung cho từng khối nhỏ**:

- **MXFP4** (chuẩn OCP Microscaling): khối 32 phần tử FP4 dùng chung một scale dạng lũy thừa của 2 (E8M0).
- **NVFP4** (NVIDIA Blackwell): khối 16 phần tử FP4 dùng chung một scale FP8 (E4M3), cộng thêm một scale FP32 cho cả tensor.

Hiểu rõ các định dạng này là bắt buộc nếu muốn làm nghiên cứu "khớp phần cứng" hiện nay.

---

## 4. Công thức cốt lõi

### 4.1 Lượng tử hoá đồng đều (uniform quantization)

Cho một số thực `x`, ta biến nó thành số nguyên `q`:

```
q     = clamp( round(x / s) + z ,  q_min , q_max )     # lượng tử hoá (quantize)
x_hat = s · (q − z)                                    # giải lượng tử (dequantize)
```

- `s` (**scale**): "kích thước một bước". Bước càng nhỏ → càng chính xác nhưng phủ được dải hẹp hơn.
- `z` (**zero-point**): dịch chuyển để số 0 thực được biểu diễn chính xác.
- `round`: làm tròn tới số nguyên gần nhất.
- `clamp`: cắt các giá trị vượt ngoài dải biểu diễn.
- Sai số lượng tử hoá: `e = x − x_hat`.

**Đối xứng (symmetric):** `z = 0`, `s = max|x| / q_max`. Đơn giản, nhanh.
**Bất đối xứng (asymmetric):** `s = (max x − min x) / (q_max − q_min)`, `z` tính sao cho `min x` ↦ `q_min`.
Tốt hơn khi dữ liệu lệch về một phía (ví dụ đầu ra ReLU luôn ≥ 0).

### 4.2 Ví dụ tính tay

Trọng số: `w = [0,5; −1,2; 0,8; 2,0]`, lượng tử hoá đối xứng.

**INT8** (`q_max = 127`): `s = 2,0 / 127 ≈ 0,01575`

| w | w/s | q | x_hat | sai số |
|---|---|---|---|---|
| 0,5 | 31,75 | 32 | 0,504 | −0,004 |
| −1,2 | −76,2 | −76 | −1,197 | −0,003 |
| 0,8 | 50,8 | 51 | 0,803 | −0,003 |
| 2,0 | 127 | 127 | 2,000 | 0 |

**INT4** (`q_max = 7`): `s = 2,0 / 7 ≈ 0,2857`

| w | w/s | q | x_hat | sai số |
|---|---|---|---|---|
| 0,5 | 1,75 | 2 | 0,571 | −0,071 |
| −1,2 | −4,2 | −4 | −1,143 | −0,057 |
| 0,8 | 2,8 | 3 | 0,857 | −0,057 |
| 2,0 | 7 | 7 | 2,000 | 0 |

→ Xuống 4 bit, sai số lớn hơn khoảng 15–20 lần. Đây là lý do 4 bit trở xuống cần thuật toán thông minh.

### 4.3 Viết thành code (Python/PyTorch)

```python
import torch

def quantize_symmetric(x: torch.Tensor, bits: int = 4):
    q_max = 2 ** (bits - 1) - 1              # INT4 -> 7, INT8 -> 127
    s = x.abs().max() / q_max                # scale
    q = torch.clamp(torch.round(x / s), -q_max - 1, q_max).to(torch.int8)
    return q, s

def dequantize(q, s):
    return q.float() * s

w = torch.tensor([0.5, -1.2, 0.8, 2.0])
q, s = quantize_symmetric(w, bits=4)
print(q, dequantize(q, s))                   # tensor([ 2, -4,  3,  7]) ...
```

### 4.4 Một quy tắc ngón tay cái từ xác suất

Nếu sai số làm tròn phân bố đều trong `[−s/2, s/2]` thì **phương sai sai số = s²/12**.
Mỗi bit thêm vào làm `s` giảm một nửa → sai số bình phương giảm 4 lần (≈ 6 dB / bit).
Công thức nhỏ này là nền của rất nhiều phân tích lý thuyết trong lĩnh vực.

---

## 5. Lượng tử hoá cái gì, theo đơn vị nào?

### 5.1 Đối tượng

| Đối tượng | Đặc điểm | Ký hiệu thường gặp |
|---|---|---|
| **Weights** (trọng số) | Cố định sau huấn luyện, có thể xử lý offline kỹ lưỡng | W4A16 = weight 4 bit, activation 16 bit |
| **Activations** (kích hoạt) | Thay đổi theo từng đầu vào, có outlier lớn, phải xử lý lúc chạy | W8A8, W4A4 |
| **KV cache** | Bộ nhớ "ghi nhớ ngữ cảnh" của LLM; phình to theo độ dài văn bản | KV4, KV2 |
| **Gradients / optimizer states** | Dùng khi huấn luyện low-precision (FP8 training) | — |

### 5.2 Độ mịn (granularity) của scale

| Mức | Ý nghĩa | Ưu / nhược |
|---|---|---|
| Per-tensor | 1 scale cho cả ma trận | Rẻ nhất, kém chính xác nhất |
| Per-channel | 1 scale cho mỗi hàng/cột | Phổ biến cho weights |
| Per-group (group size 32/64/128) | 1 scale cho mỗi nhóm 128 phần tử liên tiếp | Chuẩn cho LLM 4 bit; tốn thêm bit cho scale |
| Per-token | 1 scale cho mỗi token (activations) | Tính lúc chạy |

**Chú ý chi phí ẩn:** group size 128 với scale FP16 tốn thêm 16/128 = 0,125 bit/trọng số.
Vậy "4 bit" thực tế là ~4,125 bit (≈ 4,25 bit nếu có cả zero-point). Paper nghiêm túc phải báo
**số bit thực tế** (bits per weight) chứ không chỉ con số danh nghĩa.

---

## 6. Kẻ thù số 1: outlier

Ví dụ một vector activation: `[0,1; 0,2; −0,1; 50]`. Với INT8 đối xứng, `s = 50/127 ≈ 0,39`.
Ba giá trị nhỏ 0,1; 0,2; −0,1 đều bị làm tròn về **0** → mất sạch thông tin.

Trong LLM, hiện tượng này xảy ra thật: một vài **kênh (channel)** activation có giá trị lớn gấp
hàng chục–hàng trăm lần phần còn lại, và chúng **rất quan trọng** với độ chính xác.
Gần như mọi phương pháp quan trọng từ 2022 tới nay đều là một cách "đối phó với outlier":

- **Tách riêng** outlier, tính ở độ chính xác cao (LLM.int8()).
- **Chuyển độ khó** từ activation sang weight bằng phép nhân scale theo kênh (SmoothQuant).
- **Bảo vệ** các kênh trọng số quan trọng (AWQ).
- **Xoay (rotate)** dữ liệu bằng ma trận trực giao/Hadamard để "trải đều" outlier ra mọi kênh (QuIP, QuaRot, SpinQuant).

Hiểu vì sao phép xoay giúp được cần **đại số tuyến tính**: với ma trận trực giao `R` (`RᵀR = I`),
`W·x = (W·R)·(Rᵀ·x)` — kết quả không đổi, nhưng `Rᵀx` có phân phối "tròn trịa" hơn, dễ lượng tử hoá hơn.

---

## 7. Bản đồ các họ phương pháp

### 7.1 Hai trường phái lớn

| | **PTQ** (Post-Training Quantization) | **QAT** (Quantization-Aware Training) |
|---|---|---|
| Ý tưởng | Lấy mô hình đã huấn luyện, lượng tử hoá luôn, dùng một ít dữ liệu hiệu chỉnh (calibration) | Mô phỏng lượng tử hoá trong lúc huấn luyện để mô hình "quen" với sai số |
| Chi phí | Vài phút – vài giờ, 1 GPU | Đắt như huấn luyện / fine-tune |
| Chất lượng | Tốt ở 8 bit và 4 bit weight-only; khó ở ≤ 3 bit | Tốt nhất ở bit rất thấp |
| Kỹ thuật cốt lõi | Tối ưu sai số từng lớp | **STE** (Straight-Through Estimator) để "đi qua" hàm round không đạo hàm được |

### 7.2 Các phương pháp tiêu biểu nên biết tên

| Nhóm | Phương pháp | Ý tưởng một câu |
|---|---|---|
| Cơ bản | **RTN** (Round-To-Nearest) | Làm tròn thẳng; baseline bắt buộc |
| Bù sai số bậc hai | **GPTQ** | Lượng tử hoá từng cột trọng số, dùng ma trận Hessian `H ≈ XXᵀ` để điều chỉnh các cột chưa lượng tử hoá nhằm bù sai số (kế thừa Optimal Brain Surgeon) |
| Theo activation | **AWQ** | Kênh nào activation lớn thì trọng số tương ứng quan trọng → nhân scale để bảo vệ |
| Làm mịn | **SmoothQuant** | Chia activation cho `s`, nhân weight với `s` theo kênh: `s_j = max|X_j|^α / max|W_j|^(1−α)` |
| Phép xoay | **QuIP / QuIP#**, **QuaRot**, **SpinQuant** | Nhân ma trận trực giao/Hadamard để triệt outlier; SpinQuant học phép xoay |
| Học tham số làm tròn | **AdaRound**, **OmniQuant** | Không làm tròn "gần nhất" mà học xem nên làm tròn lên hay xuống / học clipping |
| Vector quantization | **AQLM**, **QuIP#** (lattice E8), **QTIP** (trellis) | Lượng tử hoá cả nhóm số cùng lúc bằng codebook → mạnh ở 2–3 bit |
| Hỗn hợp độ chính xác | Mixed-precision, **HAWQ** | Lớp nhạy cảm dùng nhiều bit, lớp ít nhạy dùng ít bit |
| KV cache | **KIVI**, **KVQuant** | Key lượng tử hoá theo kênh, value theo token; xử lý outlier trước RoPE |
| QAT | **LSQ**, **LLM-QAT**, **EfficientQAT** | Học luôn bước lượng tử `s`; QAT cho LLM bằng dữ liệu tự sinh / huấn luyện theo khối |
| Từ đầu | **BitNet b1.58** | Huấn luyện mô hình với trọng số ternary {−1,0,1} ngay từ đầu |

### 7.3 Phần mềm & hệ thống triển khai (nên tự chạy thử)

- **Thư viện lượng tử hoá:** `bitsandbytes`, `GPTQModel`/AutoGPTQ, `AutoAWQ`, `llm-compressor`, `torchao`, `Quanto`.
- **Engine suy luận:** `llama.cpp` (định dạng GGUF, chạy CPU), `vLLM`, `TensorRT-LLM`, `SGLang`, `ExLlamaV2`.
- **Kernel:** `Marlin` (W4A16 trên GPU), `CUTLASS`, `Triton`.
- **Đánh giá:** `lm-evaluation-harness`.

---

## 8. Đánh giá cho đúng

| Nhóm chỉ số | Ví dụ | Lưu ý |
|---|---|---|
| Ngôn ngữ | **Perplexity (PPL)** trên WikiText-2, C4 | Dễ đo nhưng **không đủ**: PPL tăng nhẹ vẫn có thể làm hỏng suy luận |
| Tác vụ | MMLU, ARC, HellaSwag, GSM8K, MATH, HumanEval, long-context (RULER…) | Mô hình suy luận (reasoning) đặc biệt nhạy với lượng tử hoá |
| Hiệu năng | Latency, throughput (tokens/s), bộ nhớ đỉnh, năng lượng | Phải đo trên **kernel thật**, không phải "fake quantization" bằng FP16 |
| Kích thước | Bits per weight thực tế, số byte file đã serialize | Tính cả scale, zero-point, phần giữ ở độ chính xác cao |
| Thống kê | Nhiều seed, khoảng tin cậy, kiểm định | Chênh lệch 0,1 PPL có thể chỉ là nhiễu |

> **"Fake quantization"** = quantize rồi dequantize ngay, vẫn tính bằng FP16. Dùng để đo độ chính xác
> thì được, nhưng **không** chứng minh được tốc độ. Muốn claim nhanh hơn phải có kernel thật.

---

## 9. Các hướng nghiên cứu đang mở

Tóm tắt cho người mới; phân tích chi tiết và trích dẫn nằm ở [`01_survey.md`](01_survey.md)
và [`07_idea_bank.md`](07_idea_bank.md). Nhận định chung của dự án: **weight-only 4 bit đã gần
bão hoà** — làm "GPTQ tốt hơn một chút ở 4 bit" khó còn đóng góp mới.

| # | Hướng | Câu hỏi then chốt | Kiến thức nặng nhất |
|---|---|---|---|
| 1 | **Bit cực thấp (≤ 3 bit, 2 bit, ternary)** | Giới hạn lý thuyết ở đâu? Vector/lattice/trellis quantization đi tới đâu? | Lý thuyết thông tin, rate–distortion, hình học lưới |
| 2 | **W4A4 / FP4 / microscaling (MXFP4, NVFP4)** | Khi nào phép xoay giúp, khi nào hại với từng định dạng? Thiết kế thuật toán khớp phần cứng | Biểu diễn số, đại số tuyến tính, kiến trúc GPU |
| 3 | **Lượng tử hoá KV cache & ngữ cảnh dài** | Nén bộ nhớ ngữ cảnh mà không làm hỏng attention; biến đổi theo chiều chuỗi | Attention, xử lý tín hiệu, xác suất |
| 4 | **Mô hình suy luận (reasoning LLM)** | Sai số tích luỹ trên chuỗi suy luận dài; dữ liệu hiệu chỉnh "on-policy"; đo tokens/thành công | Thống kê, quá trình ngẫu nhiên, đánh giá |
| 5 | **Mục tiêu tối ưu tốt hơn** | Thay MSE từng lớp bằng mục tiêu gần với hành vi đầu ra (Fisher, KL, task loss) | Tối ưu hoá, xác suất, thông tin Fisher |
| 6 | **Huấn luyện độ chính xác thấp & scaling law** | FP8/FP4 training; "bao nhiêu bit là tối ưu cho một ngân sách tính toán?" | Tối ưu, thống kê, thực nghiệm quy mô lớn |
| 7 | **Mixed-precision & any-precision** | Phân bổ bit tối ưu giữa các lớp/kênh (bài toán "waterfilling") | Tối ưu rời rạc/lồi, lý thuyết thông tin |
| 8 | **MoE, diffusion, vision, SSM (Mamba)** | Mỗi kiến trúc có kiểu outlier/nhạy cảm riêng | Hiểu sâu kiến trúc đó |
| 9 | **Thiết bị biên & NPU** | Ràng buộc phần cứng thật (Qualcomm Hexagon, Apple ANE): chỉ hỗ trợ một số định dạng/độ mịn | Hệ thống nhúng, C++, đo hiệu năng |
| 10 | **Lý thuyết** | Vì sao LLM chịu được lượng tử hoá? Cận sai số có thể chứng minh được | Xác suất cao chiều, ma trận ngẫu nhiên |

---

## 10. Kiến thức nền cần có

Mức cần: ★ = biết khái niệm, ★★ = dùng thành thạo, ★★★ = phải hiểu sâu, tự suy luận được.

### 10.1 Toán — Đại số tuyến tính ★★★ (quan trọng nhất)

| Chủ đề | Vì sao cần trong quantization |
|---|---|
| Nhân ma trận, vector, chuẩn (norm) | Mọi lớp linear là `y = Wx`; sai số đo bằng chuẩn |
| Ma trận trực giao, phép xoay, **ma trận Hadamard** | Nền của QuIP, QuaRot, SpinQuant |
| Trị riêng, vector riêng, **SVD**, hạng thấp (low-rank) | Phân tích Hessian; bù sai số bằng low-rank (ví dụ LoRA trên mô hình lượng tử hoá) |
| Ma trận xác định dương, phân rã Cholesky | GPTQ dùng Cholesky của nghịch đảo Hessian |
| Bình phương tối thiểu (least squares) | "Tìm trọng số lượng tử hoá sao cho `‖WX − ŴX‖²` nhỏ nhất" chính là bài toán này |

### 10.2 Toán — Giải tích & Tối ưu ★★★

| Chủ đề | Vì sao cần |
|---|---|
| Đạo hàm, gradient, quy tắc chuỗi | Hiểu backprop và STE |
| **Khai triển Taylor bậc 2, Hessian** | Ước lượng mất mát khi trọng số thay đổi: `ΔL ≈ ½ δwᵀ H δw` — nền của OBS/GPTQ/HAWQ |
| Tối ưu lồi, Lagrange, KKT | Bài toán phân bổ bit (waterfilling), tìm clipping tối ưu |
| Tối ưu rời rạc / tổ hợp | Làm tròn là bài toán số nguyên — NP-khó trong trường hợp tổng quát |
| SGD, Adam, ổn định huấn luyện | Cho QAT và low-precision training |

### 10.3 Xác suất – Thống kê ★★★

| Chủ đề | Vì sao cần |
|---|---|
| Phân phối (Gauss, Laplace, phân phối đuôi dày), kỳ vọng, phương sai | Trọng số ~ gần Gauss/Laplace; activation có đuôi dày → chọn định dạng, clipping |
| Kurtosis, outlier, phân vị | Đo "mức độ outlier" — chỉ số dùng khắp nơi trong paper về phép xoay |
| Sai số lượng tử như nhiễu ngẫu nhiên (`s²/12`) | Phân tích lan truyền sai số qua các lớp |
| **Thông tin Fisher, KL divergence** | Đo độ nhạy của đầu ra; mục tiêu tối ưu tốt hơn MSE |
| **Lý thuyết thông tin: entropy, rate–distortion** | Giới hạn lý thuyết: với R bit/phần tử thì sai số nhỏ nhất là bao nhiêu? |
| Thống kê thực nghiệm: khoảng tin cậy, bootstrap, nhiều seed, kiểm định | Phân biệt cải thiện thật với nhiễu; reviewer NeurIPS rất chú ý điểm này |
| Ma trận ngẫu nhiên, xác suất cao chiều (nâng cao) | Lý thuyết "vì sao phép xoay ngẫu nhiên làm phân phối đều hơn" (incoherence) |

### 10.4 Học máy & Học sâu ★★★

- Kiến trúc **Transformer**: attention, MLP, LayerNorm/RMSNorm, residual, **RoPE**, KV cache.
- Quá trình **huấn luyện** và **suy luận** (prefill vs decode).
- Các họ mô hình: Llama, Qwen, Mistral, DeepSeek; MoE; mô hình suy luận; diffusion; ViT.
- Fine-tuning, LoRA/QLoRA, knowledge distillation (dùng nhiều trong QAT).

### 10.5 Kiến trúc máy tính & Phần cứng ★★

| Chủ đề | Vì sao cần |
|---|---|
| Phân cấp bộ nhớ: register → cache/SRAM → HBM/DRAM | Hiểu vì sao "đọc dữ liệu" mới là nút thắt |
| **Mô hình Roofline**, memory-bound vs compute-bound | Decode là memory-bound → weight-only quant tăng tốc; prefill là compute-bound → cần W4A4/FP8 tensor core |
| Kiến trúc GPU: SM, warp, Tensor Core, shared memory | Viết/hiểu kernel lượng tử hoá |
| Biểu diễn số chuẩn IEEE 754, định dạng FP8/FP4/MX | Thiết kế thuật toán đúng với phần cứng |
| NPU, DSP trên thiết bị biên | Ràng buộc thực tế khi triển khai |

### 10.6 Lập trình ★★ → ★★★

| Kỹ năng | Mức | Dùng vào việc gì |
|---|---|---|
| **Python + PyTorch** | ★★★ | 90% công việc nghiên cứu: thí nghiệm, phân tích, hook vào mô hình |
| NumPy, pandas, matplotlib | ★★ | Phân tích, vẽ biểu đồ phân phối/sai số |
| Hugging Face `transformers`, `datasets`, `accelerate` | ★★★ | Tải mô hình, dữ liệu calibration, đánh giá |
| **C++ hiện đại** | ★★ | Hiểu và sửa `llama.cpp`, engine suy luận; viết kernel CPU |
| Tối ưu C++: cache locality, **SIMD** (AVX2/AVX-512, ARM NEON), đa luồng, **bit packing/unpacking** | ★★ | Kernel dot-product INT4/INT8 nhanh trên CPU/điện thoại |
| **CUDA** hoặc **Triton** | ★★ | Kernel GPU cho định dạng mới; nếu claim tốc độ thì bắt buộc |
| CUTLASS, PTX (nâng cao) | ★ | Tận dụng Tensor Core FP8/FP4 |
| Profiling: Nsight Systems/Compute, `perf`, PyTorch profiler | ★★ | Đo đúng latency, tìm nút thắt |
| Git, Linux, Docker, quản lý thí nghiệm (W&B, MLflow) | ★★ | Tái lập kết quả |

Ví dụ nhỏ cho thấy vì sao cần C++/bit manipulation: hai số INT4 được "nhét" vào một byte.

```cpp
#include <cstdint>

// Gói hai giá trị int4 (trong khoảng -8..7) vào 1 byte
inline uint8_t pack_int4(int8_t lo, int8_t hi) {
    return static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
}

// Mở gói và mở rộng dấu (sign-extend) về int8
inline void unpack_int4(uint8_t b, int8_t& lo, int8_t& hi) {
    lo = static_cast<int8_t>(static_cast<int8_t>(b << 4) >> 4);
    hi = static_cast<int8_t>(static_cast<int8_t>(b) >> 4);
}
```

Kernel thật sẽ làm việc này cho hàng chục/hàng trăm phần tử cùng lúc bằng lệnh SIMD hoặc trên
Tensor Core, kết hợp với nhân scale — đó là nơi kỹ năng tối ưu C++/CUDA phát huy.

### 10.7 Kỹ năng nghiên cứu ★★★

- Đọc paper nhanh và phản biện: claim là gì, baseline có mạnh không, đo có công bằng không.
- Thiết kế thí nghiệm: giả thuyết → dự đoán → thí nghiệm rẻ nhất có thể bác bỏ → kết luận.
- Ghi chép tái lập được (seed, version, hash, log). Xem [`04_experimental_protocol.md`](04_experimental_protocol.md) và [`templates/`](../templates/).
- Viết khoa học bằng tiếng Anh.

---

## 11. Lộ trình tự học đề xuất

> Thời gian mang tính tham khảo cho người học bán thời gian; có nền tốt thì đi nhanh hơn.

| Giai đoạn | Thời gian | Học gì | Bài tập tự làm (mini-project) |
|---|---|---|---|
| **0. Nền tảng** | 4–8 tuần | Đại số tuyến tính, xác suất, PyTorch, Transformer | Tự cài một Transformer nhỏ (ví dụ nanoGPT) và huấn luyện trên tập nhỏ |
| **1. Nhập môn quantization** | 2–3 tuần | Mục 3–6 của tài liệu này; Qualcomm white paper; khoá MIT 6.5940 | Viết hàm quantize/dequantize per-tensor/per-channel/per-group; vẽ histogram trọng số và activation của một LLM nhỏ; tìm outlier |
| **2. PTQ cho LLM** | 3–4 tuần | RTN, GPTQ, AWQ, SmoothQuant, phép xoay | Lượng tử hoá một mô hình 0,5–1B tham số bằng RTN vs GPTQ vs AWQ ở 8/4/3 bit; đo PPL + vài tác vụ bằng `lm-evaluation-harness` |
| **3. Hệ thống** | 3–4 tuần | Roofline, kiến trúc GPU, `llama.cpp`, vLLM; C++ SIMD hoặc Triton | Đo tokens/s của cùng mô hình FP16 vs INT4 trên `llama.cpp`; viết một kernel matmul INT8 đơn giản bằng Triton hoặc C++ AVX2 |
| **4. Chuyên sâu** | 4–8 tuần | Chọn 1–2 hướng ở mục 9; đọc 15–30 paper gần nhất của hướng đó | Tái lập (reproduce) một paper; tự viết danh sách "khoảng trống" và 3 giả thuyết |
| **5. Nghiên cứu** | liên tục | Quy trình của dự án: [`00_overview.md`](00_overview.md) → [`06_agent_operating_manual.md`](06_agent_operating_manual.md) | Thí nghiệm có preregistration, baseline mạnh, ghi cả kết quả âm |

---

## 12. Tài liệu đọc theo thứ tự

### Nhập môn (đọc trước)
1. Nagel et al., *A White Paper on Neural Network Quantization* (Qualcomm, 2021) — tài liệu nhập môn tốt nhất.
2. Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference* (2021).
3. Khoá **MIT 6.5940 — TinyML and Efficient Deep Learning** (Song Han): các bài về quantization, có video và bài tập.
4. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (Google, CVPR 2018) — nền của INT8 trong thực tế.

### Paper kinh điển cho LLM
5. Dettmers et al., *LLM.int8()* (2022) — phát hiện outlier features.
6. Frantar et al., *GPTQ* (ICLR 2023).
7. Xiao et al., *SmoothQuant* (ICML 2023).
8. Lin et al., *AWQ* (MLSys 2024).
9. Chee et al., *QuIP* (NeurIPS 2023) và Tseng et al., *QuIP#* (ICML 2024).
10. Ashkboos et al., *QuaRot* (NeurIPS 2024); Liu et al., *SpinQuant* (ICLR 2025).
11. Egiazarian et al., *AQLM* (ICML 2024).
12. Liu et al., *KIVI* (ICML 2024) — KV cache 2 bit.
13. Esser et al., *LSQ: Learned Step Size Quantization* (ICLR 2020) — QAT.
14. Ma et al., *The Era of 1-bit LLMs* (BitNet b1.58, 2024).
15. Rouhani et al., *Microscaling Data Formats for Deep Learning* (2023) — định dạng MX.

### Nền toán tham khảo
- Gilbert Strang, *Introduction to Linear Algebra* / khoá MIT 18.06.
- Boyd & Vandenberghe, *Convex Optimization* (miễn phí online).
- Cover & Thomas, *Elements of Information Theory* (chương về rate–distortion).
- Gersho & Gray, *Vector Quantization and Signal Compression* — "kinh điển" của lượng tử hoá trong xử lý tín hiệu.

### Hệ thống
- Tài liệu CUDA C++ Programming Guide; hướng dẫn Triton.
- Mã nguồn `llama.cpp` (thư mục `ggml`) — học kernel lượng tử hoá CPU thực tế.

Sau khi đọc xong phần này, chuyển sang danh sách paper cập nhật của dự án trong [`01_survey.md`](01_survey.md).

---

## 13. Những lỗi người mới hay mắc

1. **Chỉ báo perplexity.** PPL gần như không đổi nhưng điểm suy luận toán có thể giảm mạnh.
2. **Baseline yếu.** So với RTN thì phương pháp nào cũng thắng; phải so với GPTQ/AWQ/QuaRot… cấu hình tốt nhất.
3. **Quên chi phí scale / phần giữ FP16.** "3 bit" nhưng thực tế 3,5 bit thì so sánh không công bằng.
4. **Claim tốc độ bằng fake quantization.** Không có kernel thật thì không có tốc độ thật.
5. **Dữ liệu calibration lẫn với dữ liệu test** → kết quả đẹp giả tạo.
6. **Chỉ thử một họ mô hình, một kích thước.** Kết luận trên Llama-7B có thể sai trên Qwen hay mô hình 70B.
7. **Chạy một seed.** Chênh lệch nhỏ có thể chỉ là nhiễu.
8. **Làm "cải tiến nhỏ ở W4 weight-only"** — vùng đã bão hoà, khó có đóng góp mới (xem mục 9).

---

## 14. Bảng thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Quantization / lượng tử hoá | Biểu diễn số bằng ít bit hơn |
| Scale (`s`), zero-point (`z`) | Tham số ánh xạ giữa số thực và số nguyên |
| Calibration data | Một ít dữ liệu (vài trăm câu) dùng để đo phân phối activation khi PTQ |
| PTQ / QAT | Lượng tử hoá sau huấn luyện / trong huấn luyện |
| STE | Straight-Through Estimator — coi đạo hàm của `round` bằng 1 khi backprop |
| WxAy | Weight x bit, activation y bit (ví dụ W4A16, W8A8, W4A4) |
| Group size | Số phần tử dùng chung một scale |
| Outlier | Giá trị lớn bất thường, làm hỏng scale |
| Hessian | Ma trận đạo hàm bậc hai — đo độ "nhạy" của loss theo trọng số |
| Rotation / Hadamard transform | Phép biến đổi trực giao để trải đều outlier |
| Codebook / vector quantization | Lượng tử hoá cả nhóm số bằng cách chọn mẫu gần nhất trong một bảng |
| Mixed precision | Mỗi phần mô hình dùng số bit khác nhau |
| KV cache | Bộ nhớ key/value của các token trước, dùng để sinh token tiếp theo |
| Prefill / decode | Giai đoạn đọc prompt (tính nhiều) / sinh từng token (đọc bộ nhớ nhiều) |
| Memory-bound / compute-bound | Bị giới hạn bởi tốc độ đọc bộ nhớ / tốc độ tính toán |
| Kernel | Hàm chạy trực tiếp trên GPU/CPU thực hiện phép tính (ví dụ matmul INT4) |
| Fake quantization | Mô phỏng lượng tử hoá bằng quantize→dequantize, vẫn tính bằng số thực |
| Bits per weight (bpw) | Số bit trung bình thực tế mỗi trọng số, tính cả chi phí phụ |
| Perplexity (PPL) | Độ "bối rối" của mô hình ngôn ngữ; càng thấp càng tốt |
| MXFP4 / NVFP4 | Định dạng FP4 có scale theo khối của OCP / NVIDIA |
