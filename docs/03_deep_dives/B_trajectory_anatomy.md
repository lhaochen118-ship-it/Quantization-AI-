# Hướng B (song song) — Giải phẫu quỹ đạo của model lượng tử hoá

**Tên làm việc của paper:** *Where Quantized Reasoners Go Wrong: An Exact Fork-Level Decomposition of Quantization Damage
in Long-Horizon Generation*

> Câu hỏi trung tâm: **Suy giảm của model lượng tử hoá trên chuỗi sinh dài đến từ đâu?** Có phải từ một số ít quyết định
> "có hại" có thể định vị được (theo token, theo thành phần mô hình), và nếu vậy thì liệu có thể dự đoán và sửa nó với chi phí rất nhỏ?

---

## 1. Phân tích bản chất bài toán

### 1.1 Lượng tử hoá như một bài toán chính sách (policy)
Gọi model FP là chính sách π và model lượng tử hoá là π̃. Với một bài toán x, `J(π) = P(đúng | π)`.
Áp dụng **performance difference lemma** (Kakade & Langford, 2002):

`J(π̃) − J(π) = Σ_t E_{h_t ∼ d^{π̃}} E_{y ∼ π̃(·|h_t)} [ A^π(h_t, y) ]`

trong đó `A^π(h, y) = Q^π(h, y) − V^π(h)` là advantage của token y dưới chính sách FP, tính trên **các trạng thái mà model lượng tử hoá thực sự đi qua**.

### 1.2 Coupled sampling biến tổng thành tổng trên các điểm rẽ nhánh
Dùng Gumbel-max với **cùng nhiễu** g_t cho cả hai model (coupled token generation, 2502.01754): `y_t = argmax(log p(·|h_t) + g_t)`.
Hai quỹ đạo trùng nhau cho đến **điểm rẽ nhánh** τ₁. Từ đó, model lượng tử hoá có thể tiếp tục khớp với model FP chạy từ chính tiền tố của nó,
cho đến điểm rẽ nhánh kế tiếp. Ở các bước không rẽ nhánh, token giống nhau, nên trong ước lượng coupled, đóng góp vào tổng tập trung tại các điểm rẽ nhánh:

`Mất mát ≈ E[ Σ_{điểm rẽ nhánh τ} −A^π(h_τ, ỹ_τ) ]`  →  định nghĩa **độ có hại của điểm rẽ nhánh** `harm(τ) = −A^π(h_τ, ỹ_τ)`.

(Agent phải viết chứng minh chính xác: điều kiện để coupling cho ước lượng không chệch, và phương sai của nó.)

### 1.3 Câu đố mà khung này giải được
- **ONPTQ (2609.36828):** on-policy calibration chỉ trì hoãn điểm rẽ nhánh đầu tiên mà không đổi phân kỳ sau đó. Dự đoán của khung: **số** điểm rẽ nhánh
  không quan trọng; **phân phối của harm** mới quan trọng. Calibration on-policy làm giảm số rẽ nhánh vô hại mà không chạm tới rẽ nhánh có hại.
- **Mâu thuẫn về token inflation:** áp cùng phân rã với "giá trị" là −số token (thay vì đúng/sai). Inflation xuất hiện khi rẽ nhánh rơi vào token do dự
  ("Wait", "Alternatively") tại điểm cam kết có entropy cao; tần suất này phụ thuộc vào cách model được huấn luyện (RL hay distill) và bit-width.
  Đó là lời giải thích được đề xuất cho các kết quả trái ngược (2606.25519, 2606.00206 so với 2504.04823, 2612.01177).
- **Proxy offline thất bại** (2610.05685, 2608.09412): PPL/KL đo trung bình trên token teacher-forced, trong khi mất mát nằm ở đuôi phân phối harm trên trạng thái on-policy.

---

## 2. Phương pháp hiện có và giới hạn

| Nhóm | Đại diện | Giới hạn |
|---|---|---|
| Huấn luyện on-policy | OPD (2609.26708), OnQ, OnlineQAT, Reasoning-QAT | Đắt; không giải thích được **ở đâu** hỏng; cần huấn luyện |
| PTQ on-policy | ONPTQ (MLLM), closed-loop VLA | Giảm số rẽ nhánh nhưng không giảm phân kỳ |
| Quan sát token | ReQAT (token entropy thấp), Meta "think longer" (logit penalty) | Tương quan, chưa có phân rã nhân quả |
| Đánh giá coupled | 2502.01754 | Chưa dùng cho lượng tử hoá; không có phân rã theo advantage |
| Cấp phát precision theo quỹ đạo | TQS (time-series), TASQ, Q-ARVD (diffusion/video) | Không phải LLM reasoning; không có khung advantage |

---

## 3. Giả thuyết

| ID | Giả thuyết | Dự đoán định lượng | Thí nghiệm rẻ nhất |
|---|---|---|---|
| H-B1 | Harm có phân phối đuôi nặng | ≤ 20% số rẽ nhánh chiếm ≥ 60% tổng mất mát accuracy | E-B1 (pilot) |
| H-B2 | Rẽ nhánh có hại tập trung ở token quyết định (chữ số, toán tử, cam kết đáp án) và token do dự | Tỉ lệ token quyết định trong nhóm rẽ nhánh có hại ≥ 3× tỉ lệ nền | E-B1 |
| H-B3 | Harm dự đoán được từ đặc trưng rẻ của model FP tại điểm rẽ nhánh (entropy, margin, loại token, hidden state) | AUROC ≥ 0.8 cho dự đoán rẽ nhánh có hại | E-B2 |
| H-B4 | Có một tập nhỏ thành phần (lớp/head/MLP) gây ra rẽ nhánh có hại | Patching FP activation của top-5% thành phần tại điểm rẽ nhánh loại bỏ ≥ 50% rẽ nhánh có hại | E-B3 |
| H-B5 | Cấp phát precision theo harm (nâng tầng cho thành phần ở H-B4) hồi phục accuracy với chi phí rất nhỏ | +≤ 0.15 bit trung bình hồi phục ≥ 50% khoảng cách AIME/MATH; vượt cấp phát theo Hessian/KL cùng ngân sách | E-B4 |
| H-B6 | Coupled harm-weighted divergence là proxy tốt | Spearman ≥ 0.8 với accuracy cuối trên ≥ 12 cấu hình; vượt PPL, KL, flip rate | E-B5 |
| H-B7 | Token inflation = rẽ nhánh ở token do dự | Phân rã theo độ dài giải thích ≥ 70% mức tăng độ dài; giải thích được các kết quả trái ngược giữa họ model | E-B6 |

---

## 4. Thiết kế thí nghiệm

| Giai đoạn | Thí nghiệm | Thiết lập | Chi phí | Cổng |
|---|---|---|---|---|
| S0 | **E-B0** Harness: vLLM + coupled sampling (Gumbel với seed theo vị trí), lưu logits top-k và hidden state tại điểm rẽ nhánh, rollout FP từ tiền tố bất kỳ | R1-Distill-Qwen-1.5B | 20 GPU-h | Kiểm tra coupling: FP với FP cho 0 điểm rẽ nhánh |
| S1 | **E-B1** Bản đồ rẽ nhánh và harm (k = 4 rollout FP mỗi rẽ nhánh) cho W4A16, W3A16, W4A4, KV4, NVFP4 | 1.5B, 7B; MATH-500 (200 câu), AIME | 200 GPU-h | **G2:** H-B1 |
| S2 | **E-B2** Bộ dự đoán harm (logistic/GBM trên đặc trưng của FP) | Dữ liệu từ E-B1 | 5 GPU-h | H-B3 |
| | **E-B3** Patching nhân quả theo thành phần tại điểm rẽ nhánh | 1.5B, 7B | 150 GPU-h | H-B4 |
| S3 | **E-B4** Cấp phát precision theo harm (dùng các tầng của hướng A), so với: đều, Hessian/KL, SliM-LLM, KVTuner (cho KV), ONPTQ/OPD (tham chiếu có huấn luyện) | 1.5B/7B/14B, Qwen3-8B thinking | 600 GPU-h | **G3:** H-B5 |
| | **E-B5** Kiểm chứng proxy: 12–20 cấu hình × 3 model; so tương quan | | 300 GPU-h | H-B6 |
| | **E-B6** Phân rã độ dài: RL-trained (Qwen3 thinking, QwQ) vs distill (R1-Distill) | | 300 GPU-h | H-B7 |
| S4 | **E-B7** Mở rộng: agent nhiều lượt (tool use, terminal-style) và ngữ cảnh dài (RULER); quỹ đạo dài 32K+ | 7B–14B | 600 GPU-h | — |
| | **E-B8** Chi phí trên mỗi câu trả lời đúng dưới SLO: vLLM, batch 1/16/64, NVML năng lượng; W4A16/W8A8/FP8/NVFP4/KV4 | H100 + Blackwell (nếu có) | 200 GPU-h | — |

**Thống kê:** harm ước lượng bằng Monte Carlo nên phải báo cáo khoảng tin cậy; dùng control variate (giá trị ước lượng của tiền tố FP) để giảm phương sai.
Kiểm tra độ nhạy theo k (số rollout) và nhiệt độ lấy mẫu.

---

## 5. Thất bại có thể và phương án
| Rủi ro | Phương án |
|---|---|
| Harm phân bố đều (H-B1 sai) | Bỏ nhánh cấp phát có mục tiêu; giữ phân rã và proxy như một analysis paper ("damage is diffuse"). Đây vẫn là finding có giá trị |
| Ước lượng harm quá đắt | Lấy mẫu con các rẽ nhánh; dùng bộ dự đoán H-B3 thay cho rollout |
| Patching không định vị được thành phần | Chuyển sang cấp phát theo token-type (KV/activation precision động theo loại token — tham khảo ThinKV) |
| Bị scoop về khung phân rã | Nhấn mạnh phần nhân quả theo thành phần + proxy + kết nối với hướng A |

## 6. Đầu ra
- Harness mã nguồn mở "qlab-trajectory" (coupled sampling, bản đồ rẽ nhánh, harm, chi phí trên mỗi câu trả lời đúng): có giá trị độc lập cho cộng đồng.
- Phân rã chính xác kèm chứng minh, bản đồ rẽ nhánh trên nhiều model và định dạng.
- Phương pháp cấp phát precision theo harm, không cần huấn luyện.
- Giải thích hợp nhất cho các kết quả trái ngược về token inflation.

## 7. Điểm hội tụ với hướng A
Hướng A cần một thước đo distortion đúng cho mức mô hình. Hướng B cung cấp **trọng số theo harm** thay cho c_ℓ của HIGGS:
"waterfilling dưới thước đo quỹ đạo". Nếu cả hai thành công, paper thứ hai (hoặc phần mở rộng journal) là **Trajectory-Aware Tiered Quantization**.
