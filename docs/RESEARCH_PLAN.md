# Kế hoạch nghiên cứu Quantization → NeurIPS 2027

> Vai trò: AI researcher chuyên về model compression. Mục tiêu: đi từ con số 0 đến **một paper NeurIPS (A\*)** cùng **một repo dùng được ngay** trong ~23 tuần (05/12/2026 → deadline NeurIPS 2027, dự kiến giữa tháng 5/2027; **phải kiểm tra lại ngày chính thức** khi call for papers ra).
>
> Tài liệu gồm 3 phần:
> - **Phần A**: quy trình chuẩn từ đầu đến cuối, dùng lại được cho mọi đề tài.
> - **Phần B**: áp dụng quy trình đó: khảo sát lĩnh vực 2026, sinh và chấm điểm đề tài, **chọn một hướng chính**.
> - **Phần C**: đề xuất chi tiết cho hướng chính (giả thuyết, phương pháp, lý thuyết, thí nghiệm, tiêu chí dừng, lịch theo tuần, cấu trúc repo, dàn ý paper).

---

## TL;DR — quyết định

**Hướng chính:** *Trajectory-aware PTQ cho reasoning LLM*. Working title:

> **"Not All Tokens Are Equal Under Quantization: Fisher-Weighted, On-Policy Calibration for Reasoning LLMs"**

**Ý tưởng một câu:** mọi phương pháp PTQ hiện nay (GPTQ, AWQ, QuaRot, SpinQuant, FlatQuant, …) đều tối thiểu hoá sai số reconstruction **chia đều cho mọi token** của một tập calibration **ngắn, ngoài phân phối** (C4/WikiText, prefill). Nhưng một reasoning model sinh ra hàng chục nghìn token, và kết quả cuối chỉ phụ thuộc vào một số ít token "rẽ nhánh" (fork tokens, entropy cao). Ta chứng minh rằng KL ở mức chuỗi giữa model FP và model lượng tử hoá phân rã chính xác thành tổng KL theo từng bước trên quỹ đạo của chính model. Xấp xỉ bậc hai cho thấy trọng số đúng cho mỗi token là **vết Fisher của softmax** tại token đó, tức `1 − Σp²`, gần như bằng 0 ở token tự tin và lớn ở token rẽ nhánh. Từ đó ra một phương pháp **drop-in**: (i) calibration on-policy bằng trace do chính model sinh ra, (ii) Hessian có trọng số theo token `H = X·diag(w)·Xᵀ`, cắm vào GPTQ / rotation / AWQ mà **không tốn thêm chi phí lúc inference**. Đầu ra là checkpoint chuẩn (GPTQ / compressed-tensors) chạy ngay trên vLLM.

**Vì sao chọn hướng này:**
1. **Đúng thời điểm.** Meta có paper *"Quantized Reasoning Models Think They Need to Think Longer, but They Do Not"* (NeurIPS 2026 **oral**). Paper này chẩn đoán đúng hiện tượng (PTQ làm CoT dài ra, tới 52% lỗi là trường hợp model đã tìm ra đáp án đúng nhưng không chốt), nhưng chỉ chữa ở **decoding** bằng logit penalty. Chưa ai chữa ở **gốc**, tức hàm mục tiêu lúc lượng tử hoá. Hai cách bổ sung cho nhau, nên có thể cộng gộp và cùng báo cáo.
2. **Có lý thuyết gọn, đẹp.** Chain rule của KL cộng với Fisher của softmax cho ra trọng số theo entropy mà không cần heuristic. Reviewer NeurIPS thích kiểu "một phân tích đơn giản giải thích được hiện tượng và dẫn ra phương pháp".
3. **Rẻ về compute.** Là PTQ, không cần pretrain. Chạy được với 1–8 GPU. Phần đắt nhất là eval.
4. **Dùng được ngay.** Không đổi format, không cần kernel mới. Hướng này áp dụng được cho W4A16, W3A16, W4A4 / NVFP4 / MXFP4 và KV cache.

**Hướng dự phòng** (xem Phần B.3): (B) *Causal sequence-transform cho KV cache*, mở rộng STaMP của Qualcomm; (C) *Rotation thích ứng theo format cho NVFP4*.

---

# PHẦN A — Quy trình chuẩn đi từ 0 đến paper NeurIPS

Quy trình có 8 giai đoạn. Mỗi giai đoạn có **đầu ra cụ thể** và **cổng quyết định** (go / pivot / kill). Nguyên tắc xuyên suốt: *nhanh chóng giết ý tưởng tồi, đầu tư sâu vào ý tưởng sống sót.*

## A0. Hạ tầng (tuần 1, làm song song với A1)

Mục tiêu là có **pipeline tái lập baseline trong vòng 1 tuần**. Không có pipeline thì mọi ý tưởng chỉ là suy đoán.

| Thành phần | Công cụ đề xuất |
|---|---|
| Thuật toán PTQ | `GPTQModel`, `llm-compressor` (vLLM), code gốc của QuaRot / SpinQuant / FlatQuant, `AutoAWQ` |
| Inference thật (đo tốc độ) | `vLLM` (Marlin W4A16, NVFP4/MXFP4 trên Blackwell), `TensorRT-Model-Optimizer` |
| Eval | `lm-evaluation-harness`, `lighteval` / `evalscope` cho AIME/MATH/GPQA, `LiveCodeBench` |
| Quản lý thí nghiệm | Hydra config + W&B/MLflow, mọi run gắn **git commit hash + seed** |
| Tham chiếu on-device | Qualcomm `AIMET`, nhất là khi muốn kể câu chuyện edge |

**Cổng A0:** tái lập con số baseline đã công bố (ví dụ GPTQ W4g128 trên Llama-3-8B: Wiki2 PPL lệch < 0.1 so với paper). Chưa đạt thì **không** sang bước thí nghiệm ý tưởng.

## A1. Đọc paper có hệ thống (liên tục; tuần 1–2 đọc dồn)

**Nguồn hằng ngày (30–45 phút):** arXiv cs.LG / cs.CL (từ khoá: quantiz*, low-bit, FP4, KV cache, compression), HF Daily Papers, alphaXiv, OpenReview (NeurIPS / ICLR / ICML, bao gồm cả bài bị reject vì chúng cho thấy reviewer chê gì), GitHub trending (vllm, llm-compressor, GPTQModel, FlatQuant, QTIP, ParetoQ).

**Đọc 3 lượt (Keshav):**
1. *5 phút:* title, abstract, hình 1, bảng chính. Trả lời: bài này giải bài toán gì, ở setting nào (W? A? KV? bits? format?), tăng được bao nhiêu điểm?
2. *1 giờ:* phương pháp và thí nghiệm. Ghi lại **giả định ngầm** và **điểm yếu của protocol eval**.
3. *Chỉ với ~10 bài cốt lõi:* đọc code, tự chạy lại, tìm những chỗ code khác với paper.

**Paper matrix** (một bảng, mỗi paper một dòng). Đây là tài sản quan trọng nhất của giai đoạn này:

| Paper | Bài toán | Setting (W/A/KV, bits, format) | Ý tưởng lõi | Giả định ngầm | Baseline đã so | Eval có thiếu gì? | Code? | Điểm yếu / cơ hội |
|---|---|---|---|---|---|---|---|---|

Mục tiêu là có 60–100 dòng sau 2 tuần. Những cột "Giả định ngầm" và "Eval có thiếu gì?" là nơi đề tài xuất hiện.

## A2. Sinh ý tưởng có phương pháp

Dùng 7 "toán tử" sau lên paper matrix để sinh ý tưởng:

1. **Phá giả định:** paper ngầm giả định điều gì? Ví dụ: "calibration trên C4 là đủ", "mọi token quan trọng như nhau", "lỗi mỗi layer là độc lập".
2. **Chuyển setting:** đem phương pháp tốt sang một setting mới mà nó gãy. Ví dụ: dense → MoE; prefill → decode dài; INT4 → NVFP4; LLM → VLA hoặc diffusion LLM.
3. **Giải thích bằng lý thuyết:** một hiện tượng thực nghiệm chưa ai giải thích, chẳng hạn "vì sao rotation hại NVFP4?", hay "vì sao CoT dài ra?".
4. **Hợp nhất:** 3–4 phương pháp hoá ra là trường hợp đặc biệt của một khung chung, và khung đó gợi ra một biến thể tốt hơn.
5. **Phân tích lỗi:** lượng tử hoá rồi xem model *sai ở đâu, theo kiểu nào*. Những bài hay nhất thường bắt đầu từ một biểu đồ chẩn đoán.
6. **Thay đổi phần cứng / format:** Blackwell có NVFP4/MXFP4, Snapdragon NPU có INT4/INT8/INT16. Mỗi format mới làm vô hiệu một số giả định cũ.
7. **Thay đổi workload:** agent nhiều lượt, long context 128K+, test-time scaling (best-of-N, self-consistency).

## A3. Chấm điểm và chọn đề tài

Chấm mỗi ý tưởng theo thang 1–5, có trọng số:

| Tiêu chí | Trọng số | Câu hỏi |
|---|---|---|
| Novelty | 0.20 | Đã có ai làm chưa? (tìm arXiv + Google Scholar + OpenReview trong 30 phút) |
| Impact / tính thời sự | 0.20 | Reviewer năm 2027 có quan tâm không? Industry có dùng không? |
| Có câu chuyện / lý thuyết | 0.15 | Có insight nào gói được trong một câu và một hình không? |
| Khả thi với compute đang có | 0.15 | Có làm xong trong tài nguyên GPU hiện có không? |
| Ít rủi ro bị "scoop" (5 = an toàn) | 0.10 | Các lab lớn (ISTA/Red Hat, Meta, NVIDIA, Qualcomm, Microsoft) có đang làm đúng hướng này không? |
| Tín hiệu pilot nhanh | 0.10 | Trong ≤ 1 tuần có biết được ý tưởng sống hay chết không? |
| Dùng được ngay | 0.10 | Có cần kernel hoặc format mới không? (cần thì trừ điểm) |

## A4. Pilot ("kill fast", 2–3 tuần)

- Chọn **thí nghiệm rẻ nhất có thể bác bỏ giả thuyết**: 1 model nhỏ (1.7B–4B), 1 setting khắc nghiệt (W3 hoặc W4A4), 2 benchmark.
- Đặt trước **ngưỡng thành công bằng số**. Ví dụ: "+2 điểm trung bình trên MATH-500 / AIME so với baseline mạnh nhất, ở cả 2 model". Không đạt thì pivot, không cố cứu.
- Luôn có **control**. Ví dụ: trọng số ngẫu nhiên nhưng có cùng phân phối, để chắc chắn rằng cái tạo ra cải thiện là *thông tin* chứ không phải *nhiễu* hay *thêm dữ liệu*.

## A5. Đào sâu (6–8 tuần)

1. **Phương pháp:** đơn giản hoá đến mức tối thiểu. Mỗi thành phần phải sống sót qua ablation.
2. **Lý thuyết:** ít nhất một proposition hoặc theorem có chứng minh (để ở appendix), kèm kiểm chứng thực nghiệm rằng đại lượng lý thuyết **tương quan** với kết quả thật.
3. **Tổng quát hoá:** ≥ 3 họ model, ≥ 2 kích thước, ≥ 3 setting bit/format, cả dense lẫn MoE.
4. **Phân tích:** những biểu đồ giải thích *vì sao* phương pháp hoạt động, không chỉ cho thấy *rằng* nó hoạt động.

## A6. Scale và hệ thống (3–4 tuần)

Chạy model lớn (32B, MoE 30B-A3B). Đo **tốc độ thật** trên vLLM và **accuracy ở cùng ngân sách compute** (iso-latency / iso-energy). Đây là điểm cộng lớn với reviewer theo hướng systems và là bằng chứng cho "dùng được ngay".

## A7. Viết paper (3 tuần, nhưng bắt đầu từ tuần 8)

- **Hình 1 và abstract viết đầu tiên**, rồi sửa liên tục. Nếu không viết được abstract hấp dẫn thì đề tài còn vấn đề.
- **Mô phỏng reviewer:** tự viết 3 review khó tính (một reviewer theory, một systems, một "đã có paper X làm rồi"), sau đó bổ sung thí nghiệm để chặn trước.
- **Checklist NeurIPS:** error bar, số seed, compute đã dùng, giới hạn, tác động xã hội, license của model và dữ liệu.
- **Tài liệu bổ sung:** code ẩn danh (anonymous GitHub), checkpoint, script tái lập từng bảng.

## A8. Sau khi nộp

Release repo cùng checkpoint trên HF, viết blog hoặc thread, chuẩn bị rebuttal (giữ sẵn GPU cho thí nghiệm bổ sung trong giai đoạn rebuttal). Nếu bị reject thì sửa và nộp ICLR / ICML kế tiếp.

---

# PHẦN B — Áp dụng quy trình: bối cảnh 2026 và chọn đề tài

## B1. Bản đồ lĩnh vực (tính đến 12/2026)

| Mảng | Trạng thái 2026 | Mức độ đông | Cơ hội còn lại |
|---|---|---|---|
| **Weight-only W4/W3** (GPTQ, AWQ, GPTAQ, GuidedQuant, AAAC 2605.08692) | Gần bão hoà ở 4-bit trên benchmark truyền thống | Rất đông | Mục tiêu calibration đúng cho workload mới (reasoning, agent) |
| **W2 / VQ / trellis** (AQLM, QuIP#, QTIP, BCJR-QAT 2605.10655) | QTIP vẫn được coi là SOTA cho PTQ 2-bit | Trung bình | Tốn compute, khó kernel, rào cản cao |
| **W4A4 / rotation** (QuaRot, SpinQuant, DuQuant, FlatQuant, PLoQ 2611.27092) | Rất nhiều biến thể | Rất đông | Chỉ còn cửa nếu có insight mới về *mục tiêu*, không phải *transform* |
| **FP4 microscaling** (MR-GPTQ 2509.23202, block rotation 2511.04214, DuQuant++ 2604.17789, 2611.32873) | Rotation giúp MXFP4 nhưng **không ổn định với NVFP4** (tuỳ model) | Đông, đang nóng | Lý thuyết giải thích khi nào rotation giúp hay hại trong block-scaled format |
| **KV cache** (KIVI, KVQuant, Kitty, OSCAR 2605.17757 cho INT2) | 2-bit gần đạt BF16 trên needle-in-a-haystack | Trung bình | Workload reasoning dài và agent nhiều lượt chưa ai nhắm tới |
| **MoE** (AlphaQ 2606.04980, BitsMoE, GEMQ, KBVQ-MoE, routing consistency 2606.05688) | Bùng nổ giữa 2026 | Đông | Bit allocation đã bị khai thác nhiều |
| **Reasoning models** (2504.04823; Meta 2606.00206 NeurIPS'26 oral; 2606.02011) | **Mới chủ yếu ở mức chẩn đoán.** Cách chữa là ở decoding (logit penalty) | **Còn thưa** | **Chữa ở gốc của PTQ**: mục tiêu ở mức quỹ đạo |
| **QAT / scaling laws** (ParetoQ, 2509.22935 Apple, ICML'26 Chen et al., Quartet) | Đang hình thành | Trung bình | Cần nhiều compute cho pretrain |
| **Qualcomm AI Research** (AdaRound, DFQ, Oscillations-QAT, Quantizable Transformers, FP8-vs-INT8, GPTVQ, LR-QAT, FPTQuant, **STaMP** ICLR'26) | Thiên về on-device, static quant, transform bảo toàn hàm | – | STaMP (biến đổi theo **chiều chuỗi**) chưa được mở rộng cho KV cache causal và streaming decode |

**Hai nhận định chiến lược:**
1. Cộng đồng đã tối ưu gần cạn kiệt **"transform nào"** (rotation, smoothing, affine). Phần ít được đụng tới là **"tối thiểu hoá cái gì, trên dữ liệu nào"**: hàm mục tiêu và phân phối calibration.
2. Workload thực tế năm 2027 là **sinh văn bản dài** (reasoning, agent), nhưng gần như toàn bộ PTQ vẫn được calibrate và đánh giá bằng **PPL trên đoạn văn ngắn**. Khoảng lệch giữa cách đo và cách dùng thật này là mỏ vàng.

## B2. Danh sách đề tài sau khi áp dụng A2

| # | Đề tài | Toán tử | Nov | Imp | Story | Feas | Scoop | Pilot | Deploy | **Tổng** |
|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **Fisher-weighted on-policy PTQ cho reasoning** | Phá giả định, phân tích lỗi, workload mới | 4 | 5 | 5 | 5 | 3 | 5 | 5 | **4.60** |
| 2 | Causal STaMP: sequence-transform cho KV cache khi decode | Chuyển setting (từ Qualcomm) | 4 | 4 | 4 | 4 | 4 | 4 | 3 | 3.90 |
| 3 | Lý thuyết "khi nào rotation giúp hoặc hại" cho block-scaled FP4 và rotation thích ứng | Giải thích lý thuyết, đổi format | 3 | 4 | 4 | 4 | 2 | 4 | 4 | 3.60 |
| 4 | QAT chống dao động (oscillation) cho NVFP4, kế thừa Nagel et al. 2022 | Đổi format | 3 | 4 | 3 | 3 | 3 | 3 | 4 | 3.30 |
| 5 | KV cache có độ chính xác thay đổi cho agent nhiều lượt (prefix cache dùng chung) | Workload mới | 4 | 4 | 3 | 3 | 4 | 3 | 3 | 3.50 |
| 6 | Pretrain "dễ lượng tử hoá" (gated attention, no-op heads) theo hướng Quantizable Transformers | Hợp nhất | 3 | 4 | 4 | 1 | 3 | 2 | 3 | 2.95 |

(Tổng = Σ trọng số × điểm, theo bảng A3. Đề tài 1 thắng nhờ thời điểm, câu chuyện, chi phí thấp và khả năng dùng ngay.)

## B3. Hướng dự phòng (pivot nếu đề tài 1 thất bại ở cổng pilot)

**Dự phòng B: Causal STaMP cho KV cache.** STaMP (Qualcomm, ICLR 2026) áp một biến đổi tuyến tính dọc **chiều chuỗi** để dồn năng lượng activation vào một số ít token, rồi giữ các token đó ở precision cao. Khi decode tự hồi quy, ta không thấy được token tương lai. Ý tưởng là dùng biến đổi theo **block nhân quả** (ví dụ Haar hoặc DCT theo khối 64 token), áp lên K/V khi một block đã đầy, giữ "DC coefficient" ở 8-bit và phần chi tiết ở 2-bit. Có thể gộp với rotation theo chiều channel (OSCAR / QuaRot) thành biến đổi 2D (token × channel). Kiểm tra trên RULER, LongBench và trace reasoning dài. Cần kernel attention tự viết (Triton), nên rủi ro cao hơn.

**Dự phòng C: Rotation thích ứng theo format.** Nhiều bằng chứng cho thấy rotation giúp MXFP4 nhưng không ổn định với NVFP4. Ta có thể lập mô hình sai số kỳ vọng của block-scaled quantizer theo *kurtosis trong block* và *phân phối max*, rồi suy ra một tiêu chí đóng (closed-form) quyết định có xoay hay không, xoay ở kích thước block nào, theo từng layer. Hướng này rẻ, nhưng rủi ro bị scoop cao (nhóm ISTA / Red Hat đang làm rất mạnh mảng này).

---

# PHẦN C — Đề xuất chi tiết cho hướng chính

## C1. Bài toán và giả thuyết

**Setting:** PTQ cho reasoning LLM (sinh CoT dài 4K–32K token). Lượng tử hoá weight (W4/W3 g128), weight + activation (W4A4, NVFP4, MXFP4) và tuỳ chọn KV cache (KV4/KV2).

**Giả thuyết (mỗi giả thuyết đều kiểm chứng được và có thể bị bác bỏ):**

- **H1 (tập trung):** Sai lệch quỹ đạo giữa model FP và model lượng tử hoá **khởi phát chủ yếu tại một số ít token có entropy cao**. Dự đoán: > 70% điểm phân kỳ đầu tiên nằm trong top-20% token theo entropy.
- **H2 (lệch phân phối calibration):** Activation lúc **decode ở vị trí xa** (> 4K) trên **trace của chính model** khác đáng kể (về covariance và outlier) so với activation prefill trên C4 / WikiText. Chỉ riêng việc calibrate on-policy (chưa có trọng số) đã thu hẹp được một phần đáng kể khoảng cách accuracy.
- **H3 (trọng số đúng):** Đánh trọng số token theo Fisher của softmax đầu ra cho thêm cải thiện so với H2, vượt cả các control (trọng số ngẫu nhiên cùng phân phối, trọng số theo độ dài vị trí).
- **H4 (hành vi):** Model được calibrate theo cách này **ít "overthinking" hơn**: CoT ngắn hơn, tỉ lệ "đã thấy đáp án nhưng bỏ" thấp hơn. Vì vậy cải thiện **lớn hơn** khi đo ở cùng ngân sách latency / energy.
- **H5 (bổ trợ):** Phương pháp cộng được với logit penalty của Meta (2606.00206) và với mọi transform (QuaRot, SpinQuant, FlatQuant), vì nó đổi *mục tiêu*, không đổi *transform*.

## C2. Lý thuyết (khung cho Section 3 của paper)

Gọi `P` là policy FP và `Q` là policy đã lượng tử hoá. Với prompt `x` và quỹ đạo `y = (y_1..y_T) ~ P`:

**Proposition 1 (chain rule, chính xác):**
`KL(P(·|x) ‖ Q(·|x)) = Σ_t E_{y_<t ~ P}[ KL(p_t ‖ q_t) ]`, với `p_t = P(·|x, y_<t)`.
→ Mục tiêu đúng ở mức chuỗi là tổng KL từng bước **lấy trên quỹ đạo của chính P**. Đây là lý do cần calibrate *on-policy*: dữ liệu calibration phải được sinh bởi P, trên phân phối prompt mục tiêu, với độ dài thật.
→ Hệ quả: dùng bất đẳng thức Pinsker để chặn trên chênh lệch xác suất ra đáp án đúng (TV) theo căn bậc hai của tổng trên.

**Proposition 2 (xấp xỉ bậc hai):** gọi `δz_t` là nhiễu logit do lượng tử hoá. Khi đó
`KL(p_t ‖ q_t) ≈ ½ δz_tᵀ F_t δz_t`, với `F_t = diag(p_t) − p_t p_tᵀ`.
Ta có `tr(F_t) = 1 − ‖p_t‖²`, đại lượng **≈ 0 khi model tự tin** và lớn ở token rẽ nhánh. Trọng số theo entropy vì vậy *được suy ra* từ lý thuyết, không phải heuristic.

**Proposition 3 (đưa về từng layer):** với layer `ℓ` có input `x_t` và nhiễu weight `ΔW`, tuyến tính hoá đường từ layer đến logit, `δz_t ≈ J_t ΔW x_t`, cho ra:
`Σ_t ½ x_tᵀ ΔWᵀ J_tᵀ F_t J_t ΔW x_t`.
- Xấp xỉ rẻ (thứ tự 0): thay `J_tᵀ F_t J_t ≈ c·w_t·I` với `w_t = tr(F_t)`. Kết quả là **Hessian có trọng số** `H_w = Σ_t w_t x_t x_tᵀ`, cắm thẳng vào GPTQ / GPTAQ (chỉ đổi cách tích luỹ H, gần như không tốn thêm chi phí).
- Xấp xỉ mạnh hơn (thứ tự 1): `w_t = ‖F_t^{1/2} J_t‖²` ước lượng bằng một lần backward với vector ngẫu nhiên (Hutchinson). Cần so sánh hai cách này về độ chính xác và chi phí.

**Định vị so với prior work (cần viết kỹ trong Related Work):**
- *GuidedQuant* (ICML 2025): dùng gradient của end-loss để đánh trọng số theo **kênh output**, trên dữ liệu calibration tĩnh. Ta khác ở chỗ đánh trọng số theo **token**, trên **quỹ đạo on-policy dài**, với mục tiêu là **KL mức chuỗi** và kết quả đánh giá trên reasoning.
- *BRECQ / SqueezeLLM:* Fisher theo **weight**, không theo token, và không có chiều thời gian.
- *Self-calibration / dữ liệu calibration do model tự sinh:* đã có ý tưởng dùng dữ liệu tự sinh, nhưng chưa có trọng số theo Fisher, chưa chạy ở chế độ decode dài, và chưa có lý thuyết mức chuỗi.
- *Meta 2606.00206:* chữa ở decoding. Ta chữa ở gốc và cộng được với họ.
- **Việc bắt buộc tuần 1–2:** tìm kỹ (arXiv, OpenReview, Scholar) với các từ khoá "on-policy calibration", "token-weighted GPTQ", "entropy-weighted quantization", "trajectory-aware quantization", "reasoning-aware calibration". Nếu đã có bài trùng ≥ 70% thì chuyển sang Dự phòng B.

## C3. Phương pháp (tên tạm: **FORQ**, *Fisher-weighted On-policy Reasoning Quantization*)

```
Input: model FP P, tập prompt calibration D (math/code/science, KHÔNG trùng tập test),
       quantizer cơ sở (GPTQ | GPTAQ | QuaRot+GPTQ | FlatQuant | MR-GPTQ cho FP4)
1. Sinh trace:      với mỗi x ∈ D, sinh y ~ P(·|x) bằng vLLM (temperature như khi deploy, max 16K token)
2. Tính trọng số:   chạy lại P trên (x, y), lấy w_t = 1 − ‖p_t‖² (hoặc biến thể Hutchinson)
                    chuẩn hoá: w_t ← w_t / mean(w), cắt ở [w_min, w_max] để ổn định
                    tuỳ chọn: subsample token theo w_t (importance sampling) để tiết kiệm bộ nhớ
3. Lượng tử hoá:    với mỗi layer, H_w = Σ_t w_t x_t x_tᵀ thay cho H = Σ_t x_t x_tᵀ
                    (với rotation/FlatQuant: thay loss MSE bằng MSE có trọng số w_t)
                    (với AWQ: thống kê scale có trọng số w_t)
4. (Tuỳ chọn) FORQ+: vài trăm bước tinh chỉnh scale/zero-point (hoặc LoRA hạng thấp, kiểu LR-QAT)
                    với loss = Σ_t w_t · KL(p_t ‖ q_t) trên trace
5. (Tuỳ chọn) KV:   giữ KV precision cao cho token có w_t lớn (token-level mixed precision)
Output: checkpoint ở format chuẩn → nạp thẳng vào vLLM
```

**Chi phí ước lượng:** bước 1 cho 256 trace × 8K token với model 8B mất khoảng 10–20 phút trên 1 H100. Bước 2 là một forward pass. Bước 3 tốn ngang GPTQ thường. Tổng cộng < 1 giờ cho model 8B.

## C4. Thiết kế thí nghiệm

**Model:**
- Dense reasoning: Qwen3-1.7B / 4B / 8B / 32B (thinking mode), DeepSeek-R1-Distill-Qwen-7B / Llama-8B, thêm một họ khác (Phi-4-reasoning hoặc model reasoning mới nhất đầu 2027).
- MoE: Qwen3-30B-A3B (để kiểm tra tương tác với routing).
- Kiểm tra không thoái hoá: một model instruct không reasoning (Llama-3.1-8B-Instruct).

**Setting bit/format:** W4A16 g128, W3A16 g128, W2 (tuỳ chọn, ghép với QTIP / AQLM), W4A4KV4 INT (ghép QuaRot / FlatQuant), NVFP4 và MXFP4 (ghép MR-GPTQ), KV4 / KV2.

**Benchmark:**
- Reasoning: AIME 2024 / 2025 / 2026, MATH-500, GPQA-Diamond, LiveCodeBench (bản mới nhất, tránh nhiễm bẩn dữ liệu), thêm một benchmark agent hoặc tool-use nếu kịp.
- Không thoái hoá: Wiki2 PPL, MMLU-Pro, IFEval, 0-shot commonsense.
- Long context: RULER (cho phần KV).

**Giao thức chống nhiễu (bắt buộc, vì reviewer sẽ soi):**
- AIME chỉ có 30 bài nên cần **avg@16** (hoặc ≥ 8 mẫu), báo **mean ± std qua 3 seed calibration** và bootstrap CI.
- Cố định prompt template, temperature, top-p và max length giữa mọi phương pháp. Paper 2606.00206 đã chỉ ra rằng nhiều bài trước để lẫn hiệu ứng của prompt và decoding vào kết quả.
- Prompt calibration lấy từ nguồn **tách biệt** với tập test (ví dụ tập train của OpenR1-Math hoặc NuminaMath), và kiểm tra trùng lặp n-gram.

**Baseline:** RTN, GPTQ, GPTAQ, AWQ, GuidedQuant, QuaRot, SpinQuant, FlatQuant, MR-GPTQ (cho FP4), logit-penalty của Meta, và **cùng phương pháp nhưng chỉ đổi dữ liệu calibration** (C4, WikiText, trace on-policy không trọng số). Baseline cuối cùng này là quan trọng nhất để tách đóng góp của H2 và H3.

**Metric:** accuracy; độ dài CoT trung bình; **tỉ lệ correct-then-abandon**; **accuracy ở cùng ngân sách token / latency / energy** (đo trên vLLM, có tính cả việc CoT dài ra); throughput (tokens/s), bộ nhớ.

**Ablation:**
1. Hàm trọng số: `1−‖p‖²` / entropy / Hutchinson / top-1 margin / **ngẫu nhiên cùng phân phối (control)** / đồng nhất.
2. Nguồn dữ liệu: on-policy so với off-policy (trace của model khác, hoặc lời giải do người viết).
3. Số lượng trace và độ dài trace (2K, 8K, 16K): ảnh hưởng của vị trí xa.
4. Temperature khi sinh trace.
5. Áp dụng cho tất cả layer hay chỉ một nhóm (attention / MLP, layer đầu / cuối).
6. FORQ so với FORQ+ (có tinh chỉnh KL): chi phí và lợi ích.
7. Chuyển giao: calibrate trên math rồi test trên code / GPQA (kiểm tra overfit theo domain).

**Các hình "kể chuyện" phải có:**
- **Hình 1:** trên một trace thật, đường entropy theo token và vị trí phân kỳ giữa FP và W3, cho thấy phân kỳ trùng với các đỉnh entropy.
- **Hình 2:** histogram vị trí phân kỳ đầu tiên theo phân vị entropy (kiểm chứng H1).
- **Hình 3:** khoảng cách covariance giữa activation khi decode (theo vị trí) và activation calibration C4 (kiểm chứng H2).
- **Hình 4:** đường Pareto accuracy theo latency hoặc energy ở cùng ngân sách (kiểm chứng H4).
- **Hình 5:** tương quan giữa đại lượng lý thuyết `Σ w_t‖ΔW x_t‖²` và mức tụt accuracy thật, qua nhiều cấu hình (kiểm chứng lý thuyết).

## C5. Ngân sách compute (ước lượng)

| Hạng mục | GPU-hour (H100) |
|---|---|
| Sinh trace và lượng tử hoá (mọi model / setting) | ~80 |
| Eval chính (≈ 150 cấu hình × avg@16 trên AIME + các benchmark khác) | ~600–900 |
| Ablation | ~250 |
| Scale 32B và MoE | ~250 |
| Đo tốc độ và energy | ~30 |
| **Tổng** | **~1.2K–1.5K** |

Nếu chỉ có 1–2 GPU: bỏ 32B, dùng avg@8, giới hạn CoT 16K, và tập trung vào Qwen3-1.7B / 4B / 8B cùng R1-Distill-7B. Vẫn đủ cho một paper vững.

## C6. Tiêu chí dừng / pivot

| Thời điểm | Cổng | Ngưỡng | Nếu trượt |
|---|---|---|---|
| Hết tuần 2 | Novelty | Không có bài trùng ≥ 70% | Chuyển sang Dự phòng B |
| Hết tuần 4 | Pilot H1 + H2 | H1: > 60% phân kỳ ở top-20% entropy. H2: on-policy thắng C4 ≥ +1 điểm | Viết lại thành paper phân tích (analysis paper) hoặc pivot |
| Hết tuần 6 | Pilot H3 | FORQ thắng baseline on-policy không trọng số ≥ +1.5 điểm trung bình (W3 hoặc W4A4, 2 model) và thắng control ngẫu nhiên | Giữ H2 làm đóng góp chính, chuyển trọng tâm sang FORQ+ (KL tuning) |
| Hết tuần 12 | Tổng quát hoá | Thắng trên ≥ 3 / 4 họ model và ≥ 3 setting | Thu hẹp claim cho phù hợp |

## C7. Lịch theo tuần (05/12/2026 → giữa 5/2027)

| Tuần | Ngày bắt đầu | Việc | Đầu ra |
|---|---|---|---|
| 1 | 07/12 | Hạ tầng, tái lập GPTQ / AWQ / QuaRot trên Qwen3-4B. Đọc dồn 40 paper | Pipeline + paper matrix v1 |
| 2 | 14/12 | Tìm kiếm novelty kỹ, đọc code GPTAQ / GuidedQuant / FlatQuant. Pipeline eval reasoning (avg@k, cố định template) | Báo cáo novelty, **cổng 1** |
| 3–4 | 21/12 | Thí nghiệm chẩn đoán H1 và H2 (Hình 1–3) trên 2 model | **Cổng 2** |
| 5–6 | 04/01 | Cài đặt FORQ (GPTQ + trọng số), pilot H3 với control | **Cổng 3**. Bản nháp Hình 1 và abstract |
| 7–8 | 18/01 | Viết chứng minh Prop 1–3, thí nghiệm tương quan lý thuyết (Hình 5). Biến thể Hutchinson | Bản nháp Section 3 |
| 9–10 | 01/02 | Mở rộng sang rotation (QuaRot / FlatQuant) và FP4 (MR-GPTQ). FORQ+ | Bảng chính v1 |
| 11–12 | 15/02 | Mọi model và setting, chạy đủ seed | Bảng chính v2, **cổng 4** |
| 13–14 | 01/03 | Ablation 1–7. Ghép với logit penalty của Meta (H5) | Bảng ablation |
| 15–16 | 15/03 | Scale 32B và MoE. Phần KV cache. Đo tốc độ / energy trên vLLM (Hình 4) | Kết quả hệ thống |
| 17 | 29/03 | Đóng băng thí nghiệm chính. Phân tích hành vi (độ dài CoT, correct-then-abandon) | Section phân tích |
| 18–19 | 05/04 | Viết toàn bộ paper. Mô phỏng 3 reviewer | Bản v1 đầy đủ |
| 20 | 19/04 | Bổ sung thí nghiệm theo review nội bộ. Dọn repo để ẩn danh | Bản v2 |
| 21 | 26/04 | Đọc chéo (nhờ 1–2 người ngoài), sửa hình, viết checklist | Bản v3 |
| 22 | 03/05 | Nộp abstract (thường trước deadline full paper khoảng 1 tuần). Đánh bóng | – |
| 23 | 10/05 | **Nộp paper** + supplementary + code ẩn danh | 🎯 |
| Sau đó | – | Release repo + checkpoint lên HF, đăng arXiv (theo đúng chính sách của NeurIPS), chuẩn bị rebuttal | – |

*Mốc phụ:* nếu kết quả tốt sớm (khoảng tuần 10), có thể nộp workshop hoặc ICML 2027 workshop để nhận feedback sớm.

## C8. Cấu trúc repo (sẽ tạo khi bắt đầu tuần 1)

```
Quantization-AI-/
├── docs/RESEARCH_PLAN.md        # tài liệu này
├── docs/paper_matrix.md         # bảng đọc paper (A1)
├── forq/
│   ├── traces.py                # sinh trace on-policy bằng vLLM
│   ├── weights.py               # tính w_t: fisher_trace / entropy / hutchinson / random-control
│   ├── hessian.py               # tích luỹ H_w có trọng số (hook vào layer)
│   ├── quantizers/              # adapter: gptq, gptaq, awq, quarot, flatquant, mr_gptq
│   ├── forq_plus.py             # tinh chỉnh scale / LoRA với loss KL có trọng số
│   └── export.py                # xuất GPTQ / compressed-tensors cho vLLM
├── eval/
│   ├── reasoning.py             # AIME/MATH/GPQA/LCB, avg@k, bootstrap CI, đo độ dài CoT
│   ├── divergence.py            # phân tích điểm phân kỳ FP-vs-Q (H1)
│   └── efficiency.py            # iso-latency / iso-energy trên vLLM
├── configs/                     # Hydra: model × bit/format × method × seed
├── scripts/reproduce_table{1..N}.sh
└── tests/                       # unit test: H_w với w≡1 phải khớp hệt GPTQ gốc
```

**Kỷ luật kỹ thuật:** sanity test `w ≡ 1` phải tái lập chính xác GPTQ gốc. Mọi bảng đều có script tái lập. Seed và commit hash được log tự động.

## C9. Dàn ý paper (9 trang)

1. **Introduction:** hình 1; nêu khoảng lệch giữa cách đo PTQ hiện nay và workload sinh dài; 3–4 đóng góp.
2. **Background và Related Work:** PTQ layer-wise, transform-based, quantization cho reasoning, calibration data.
3. **Phân tích (Analysis):** Prop 1–3; bằng chứng thực nghiệm cho H1 và H2.
4. **Phương pháp FORQ / FORQ+:** thuật toán, chi phí, tính tương thích.
5. **Thí nghiệm:** bảng chính (model × setting), FP4, MoE, KV, iso-compute.
6. **Phân tích và ablation:** hành vi CoT, control, chuyển giao domain.
7. **Giới hạn và kết luận.**

Appendix: chứng minh, chi tiết eval, toàn bộ bảng theo từng seed, compute đã dùng.

## C10. Rủi ro và cách giảm

| Rủi ro | Xác suất | Giảm thiểu |
|---|---|---|
| Đã có bài làm trùng (đặc biệt sau NeurIPS 2026) | Trung bình | Cổng novelty ở tuần 2. Khác biệt nằm ở lý thuyết mức chuỗi + iso-compute + tương thích FP4 |
| Cải thiện nhỏ ở W4 (vì W4 vốn đã gần lossless) | Cao | Tập trung vào W3, W4A4, NVFP4, KV2 và model nhỏ, nơi khoảng cách lớn. Nhấn mạnh metric iso-compute |
| Eval reasoning nhiễu, kết quả không ổn định | Cao | avg@16, 3 seed, bootstrap CI, cố định template |
| Reviewer cho rằng "chỉ là reweighting, không đủ novelty" | Trung bình | Lý thuyết Prop 1–3 + Hình 5 (tương quan) + FORQ+ + hành vi CoT |
| Thiếu compute | Trung bình | Bản rút gọn ở C5. Ưu tiên model ≤ 8B |
| Trace on-policy khiến model overfit vào domain | Thấp–TB | Ablation 7 (chuyển giao). Trộn prompt đa domain |

---

## Phụ lục: danh sách đọc ưu tiên

**Nền tảng (đọc kỹ, đọc code):** GPTQ; AWQ; SmoothQuant; QuaRot; SpinQuant; FlatQuant; GPTAQ (asymmetric calibration); GuidedQuant; QuIP# / QTIP; AQLM; ParetoQ; KIVI / KVQuant.

**Qualcomm AI Research:** A White Paper on NN Quantization (2021); AdaRound (2020); Data-Free Quantization (2019); Overcoming Oscillations in QAT (2022); Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing (2023); FP8 vs INT8 (2023); Pruning vs Quantization (2023); GPTVQ (2402.15319); LR-QAT (2406.06385); FPTQuant (2506.04985); **STaMP (2510.26771, ICLR 2026)**; Efficient Reasoning on the Edge (2603.16867).

**Mới nhất 2026 (đọc trong tuần 1):**
- Reasoning: 2504.04823; **2606.00206 (Meta, NeurIPS'26 oral)**; 2606.02011
- FP4: 2509.23202 (MR-GPTQ); 2511.04214; 2604.17789 (DuQuant++); 2611.32873
- W4A4 / weight: 2611.27092 (PLoQ); 2605.08692 (AAAC); 2605.10655 (BCJR-QAT)
- KV: 2605.17757 (OSCAR); 2511.18643 (Kitty)
- MoE: 2606.04980 (AlphaQ); 2606.00079 (BitsMoE); 2605.23078 (GEMQ); 2602.11184 (KBVQ-MoE); 2606.05688
- QAT scaling: 2509.22935; 2505.14302; 2505.14669 (Quartet)

> ⚠️ Các con số và kết luận về paper 2026 ở trên được tóm từ abstract và snippet khi khảo sát nhanh. Cần kiểm tra lại với bản full trong tuần 1 (giai đoạn A1).
