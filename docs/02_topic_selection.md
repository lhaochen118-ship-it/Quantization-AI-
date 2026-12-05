# 02 — Xác định, đánh giá và lựa chọn đề tài

> Đầu vào: gap list trong `01_survey.md` §8 và `01b_qualcomm_vinai.md` §4.
> Đầu ra: hướng chính, hướng song song, hướng dự phòng, track kỹ thuật cho repo, kèm pilot 72 giờ và tiêu chí G2.
> Lưu ý: tính mới được kiểm tra tại 2026-12-05. **Agent phải chạy lại kiểm tra trùng lặp ở G2 và hằng tuần sau đó.**

---

## 1. Rubric chấm điểm (thang 1–5)

| Tiêu chí | Trọng số | 5 điểm nghĩa là | 1 điểm nghĩa là |
|---|---|---|---|
| **N** — Tính mới | 0.20 | Câu hỏi hoặc góc nhìn chưa ai đặt ra | Biến thể nhỏ của công trình có sẵn |
| **D** — Chiều sâu khoa học | 0.20 | Có lý thuyết dự đoán được hiện tượng; mở ra hướng mới | Chỉ là mẹo kỹ thuật |
| **P** — Tác động thực tế | 0.20 | Đổi cách triển khai trên phần cứng phổ biến; dùng kernel có sẵn | Không triển khai được |
| **F** — Khả thi (≤ ~5,000 GPU-giờ, 5 tháng) | 0.15 | Pilot trên 1 GPU; model ≤ 14B đủ chứng minh | Cần pretraining hoặc model ≥ 400B |
| **C** — Mức an toàn trước cạnh tranh | 0.10 | Ít nhóm đang làm | Nhiều paper xuất hiện mỗi tháng |
| **E** — Độ rõ ràng của đánh giá | 0.10 | Metric và baseline rõ ràng, rẻ | Đánh giá đắt, nhiễu, gây tranh cãi |
| **A** — Phù hợp chiến lược (on-device / Qualcomm / thế mạnh nhóm) | 0.05 | Khớp trực tiếp | Không liên quan |

Ngưỡng G2: điểm ≥ 3.6 và không tiêu chí nào < 2.

---

## 2. Mười đề tài ứng viên

### T1 — Tiered Waterfilling: cấp phát rate hiện thực được bằng phần cứng, và lý thuyết về "chuyển pha" ở rate thấp (GAP-01, Q3, Q4)
- **Vấn đề:** ở ≤ 3 bit, phương pháp dùng định dạng chuẩn (INT/FP + group scale) sụp đổ. Phương pháp tốt (QTIP, AQLM, LLVQ, CurveTQ) lại cần VQ/trellis/lattice, tức không có tensor core và giải mã tốn kém trên NPU. WaterSIC đạt gần giới hạn nhưng cần **mã hoá entropy**.
- **Nguyên nhân gốc:** định dạng phần cứng áp **số bit bằng nhau** cho mọi toạ độ. Lý thuyết rate–distortion (reverse waterfilling) nói rằng ở rate thấp, cấp phát tối ưu cho **0 bit** những thành phần dưới "mực nước" và dồn bit cho thành phần lớn. Khoảng cách giữa cấp phát đều và waterfilling **nhỏ và gần như hằng số ở rate cao** (vì thế W4 đã gần tối ưu), nhưng **tăng vọt khi rate giảm dưới rate tới hạn R_crit**. Đó có thể chính là "chuyển pha" 2–3 bit quan sát được (ParetoQ, computation collapse).
- **Ý tưởng:** (i) lý thuyết: tính R_crit và độ thất thoát của cấp phát đều từ phổ của từng lớp, rồi **dự đoán** bit-width tại đó model sụp; (ii) phương pháp: **waterfilling vận hành** (dùng đường cong distortion–rate thật của từng định dạng phần cứng) với **K tầng rời rạc** {0 (cắt bỏ có bù lỗi), INT2, INT4/FP4, INT8/FP8}, chạy trên kernel chuẩn; có cận lý thuyết cho mức thất thoát do rời rạc hoá; (iii) thống nhất GPTQ (lượng tử hoá), SparseGPT (về 0) và low-rank + quant (SVDQuant, ResQ) thành các điểm khác nhau của cùng một nghiệm waterfilling; (iv) giải thích cơ chế của "low-bit favors undertrained LLMs" qua độ phẳng phổ (spectral flatness).
- **Tính mới (đã kiểm tra):** WaterSIC và HRQMM-II có waterfilling nhưng dùng mã hoá entropy và chỉ phân tích rate cao; chính các tác giả nói rate thấp còn mở. Great Inversion có khung "allocation-flexible vs shared-scale" nhưng không đề xuất tầng. MicroMix, ResQ, SliM-LLM, Bayesian Bits là các trường hợp đặc biệt hoặc heuristic. **Chưa thấy** lý thuyết chuyển pha từ phổ, phân tích thất thoát của tầng rời rạc, hay tầng 0 bit có bù lỗi. Phải trích dẫn WaterSIC/HRQMM làm nền.
- **Thực tế:** Hexagon (8 Elite Gen 5) hỗ trợ native INT2/INT4/INT8 mixed precision; GPU dùng tổng các GEMM chuẩn (Marlin/Machete/BitBLAS). Là đối trọng "native" cho LLVQ của Qualcomm.
- **Tài nguyên:** phân tích dùng thống kê từng lớp (rẻ); phương pháp chạy cỡ GPTQ (1 GPU cho ≤ 14B); khoảng 1,500–2,500 GPU-giờ cho cả paper.
- **Rủi ro:** R_crit thực tế có thể < 1 bit (lý thuyết chuyển pha không giải thích được 2–3 bit); tầng 0 bit có thể không thắng; QTIP/LLVQ vẫn tốt hơn về accuracy ở 2 bit (khi đó định vị là "tốt nhất trong nhóm dùng kernel chuẩn" và thắng về token/Joule).
- **Điểm:** N 4 · D 5 · P 4.5 · F 4 · C 3.5 · E 4 · A 5 → **4.30**

### T2 — Giải phẫu quỹ đạo: vì sao model reasoning lượng tử hoá rẽ sai, và chi phí trên mỗi câu trả lời đúng (GAP-02, GAP-03, Q8)
- **Vấn đề:** suy giảm trên chuỗi dài không được PPL/KL dự đoán; bằng chứng về token inflation mâu thuẫn nhau; ONPTQ cho thấy on-policy calibration chỉ trì hoãn điểm rẽ nhánh đầu tiên mà không giảm phân kỳ sau đó.
- **Nguyên nhân gốc (giả thuyết):** suy giảm accuracy không tỉ lệ với **số** điểm rẽ nhánh mà với **độ có hại** của chúng. Đa số rẽ nhánh là vô hại (diễn đạt khác đi); số ít ở **token quyết định** (chữ số, toán tử, cam kết đáp án, token do dự như "Wait") mới gây hại. Các proxy hiện tại đo mọi sai lệch như nhau.
- **Ý tưởng:** (i) **coupled sampling** (Gumbel-max với cùng nhiễu) cho model FP và model đã lượng tử hoá để định vị chính xác điểm rẽ nhánh; (ii) **ước lượng phản thực tế** độ có hại: cho model FP chạy tiếp từ tiền tố của model lượng tử hoá, tách mất mát accuracy thành "hại do rẽ nhánh" và "hại do năng lực tiếp diễn"; (iii) **activation patching tại điểm rẽ nhánh** để tìm thành phần (lớp/head) gây ra rẽ nhánh có hại; (iv) cấp phát precision có mục tiêu (+0.1 bit trung bình) dựa trên đó; (v) **coupled divergence rate**: proxy rẻ, dự đoán accuracy reasoning tốt hơn PPL/KL; (vi) metric chi phí trên mỗi câu trả lời đúng dưới SLO.
- **Tính mới:** phương pháp on-policy (ONPTQ, OPD, OnQ, OnlineQAT) đã đông, nhưng chúng **huấn luyện/hiệu chuẩn**, không **giải thích**. ReQAT có quan sát "token entropy thấp" nhưng chưa có phân rã nhân quả. ONPTQ có khái niệm "fork" nên **trùng một phần ở mặt đo lường**. Đóng góp khác biệt nằm ở ước lượng phản thực tế, định vị thành phần nhân quả và proxy dự đoán.
- **Tài nguyên:** đánh giá reasoning đắt (AIME/MATH với k mẫu); khoảng 2,000–3,000 GPU-giờ với model 1.5B–14B.
- **Rủi ro:** độ có hại có thể phân tán (không tập trung) → không có "đòn bẩy" cấp phát; tốc độ scoop cao.
- **Điểm:** N 3.5 · D 4.5 · P 4.5 · F 3 · C 2.5 · E 3.5 · A 3.5 → **3.73**

### T3 — Benchmark lượng tử hoá cho agent nhiều lượt (GAP-04)
Agent dùng tool, SWE/terminal, ngữ cảnh dài, lỗi tích luỹ qua nhiều lượt; so sánh W4A16, W8A8, FP8, NVFP4, KV4. Phù hợp NeurIPS Datasets & Benchmarks.
Đánh giá đắt và nhiễu; độ sâu khoa học vừa phải.
**Điểm:** N 4 · D 3 · P 4.5 · F 2.5 · C 4 · E 2.5 · A 3 → **3.48**. Gộp vào T2 như phần mở rộng đánh giá ("quỹ đạo dài" bao gồm agent).

### T4 — Chuyển đổi định dạng giữa các checkpoint gốc low-bit (GAP-05)
MXFP4 → NVFP4 gần như không mất mát (lồng nhau); NVFP4 → MXFP4, FP4 → INT4 (cho NPU/Ampere) và INT4 → INT2 thì mất mát. Model QAT đã "bền" với nhiễu của lưới nguồn chứ không phải lưới đích.
Thực tế cao, khoa học hẹp. **Điểm:** N 2.5 · D 2 · P 4 · F 5 · C 4 · E 5 · A 4 → **3.55**. **Track kỹ thuật cho repo** (công cụ chuyển đổi có báo cáo sai số); một phần có thể thành mục thí nghiệm của T1 (INT4-native → tiered 2.x bit, so với GSQ).

### T5 — NPU-native: lượng tử hoá tĩnh cho generator one-step bằng score distillation có ý thức lượng tử hoá (Q7, Q1, Q10)
Generator one-step (SwiftBrush, SD-Turbo, DMD2) không có timestep nên scale tĩnh per-tensor dùng được. Distillation VSD/DMD với student W4A8 (hoặc W4A16/INT2-tier) học từ teacher FP. Đo năng lượng trên Hexagon.
Đã có MixDQ (W4A8 PTQ cho SDXL-turbo 1-step), QuantFace, QArtSR, HQ-DM, nhưng **chưa thấy** quantization-aware score distillation cho one-step với ràng buộc tĩnh của NPU.
**Điểm:** N 3.5 · D 3 · P 4 · F 3.5 · C 3.5 · E 3 · A 5 → **3.53**. **Hướng dự phòng** (kích hoạt nếu T1 bị scoop hoặc có quan hệ hợp tác với nhóm VN).

### T6 — So sánh chuẩn hoá các mục tiêu PTQ xuyên lớp và lý thuyết triệt tiêu lỗi (GAP-07)
GPTAQ, Qronos, GuidedQuant, YAQA, QEP chưa từng được so trực tiếp; 2609.11716 cho thấy sự triệt tiêu lỗi xuất hiện trong pretraining.
**Điểm:** N 3 · D 4 · P 3 · F 4 · C 3.5 · E 4 · A 3 → **3.50**. Kết quả phụ: dùng làm trọng số giữa các lớp cho T1.

### T7 — Kiến trúc/optimizer không outlier kết hợp FP4 training (GAP-08)
Cần pretraining ≥ 1B × 100B token cho mỗi cấu hình. **F = 1.5 < 2 → loại** (trừ khi có cụm GPU lớn).

### T8 — MoE frontier 2–3 bit, bảo toàn routing (GAP-09)
Cần model ≥ 235B. **F = 1.5 → loại** làm hướng chính; Qwen3-30B-A3B và gpt-oss-20b được đưa vào ma trận tổng quát hoá của T1.

### T9 — Giao thức chuẩn cho benchmark W4A4 (GAP-10)
Có giá trị cộng đồng nhưng ít tính mới (**3.35**). Đưa vào repo như "qlab-bench".

### T10 — Quantizer có/không chệch dưới softmax cho KV (tranh cãi QJL/TurboQuant)
Đo KL trường hợp xấu nhất. Mảng KV quá đông (**3.48**). Ghi nhận như câu hỏi phụ cho T2 (KV cache trên quỹ đạo dài).

### Các hướng đã cân nhắc và bỏ (kèm lý do)
- **Lattice reduction cho GPTQ**: 2611.01669 cho thấy chỉ thêm ≤ 0.003 bit → đã đóng.
- **On-policy calibration làm phương pháp chính**: 4+ paper trong tháng 9–11/2026 → quá đông.
- **Quantize recurrent state của hybrid**: DAMP, LDD, 2611.12127 → đang đông nhanh.
- **Rotation cho FP4**: 4 nhóm đã đồng thuận về block-rotation cho MXFP4 → bão hoà.

---

## 3. Bảng xếp hạng

| Hạng | Đề tài | Điểm | Vai trò |
|---|---|---|---|
| 1 | **T1 — Tiered Waterfilling** | 4.30 | **Hướng chính (60% tài nguyên)** |
| 2 | **T2 — Giải phẫu quỹ đạo** (gộp T3) | 3.73 | **Hướng song song (25%)**; chung hạ tầng với T1 |
| 3 | T5 — NPU one-step generator | 3.53 | Dự phòng; kích hoạt nếu T1 hoặc T2 bị Kill |
| — | T4 + T9 | — | Track kỹ thuật cho repo (một phần của 15% khám phá) |
| — | T6 | — | Thành phần phụ của T1 (trọng số giữa các lớp) |

**Vì sao T1 đứng đầu, nói ngắn gọn:** khảo sát cho thấy toàn bộ cộng đồng tối ưu sâu **trong** khuôn khổ "số bit bằng nhau" (rotation, rounding, format), trong khi lý thuyết đã chỉ rằng phần thất thoát lớn ở rate thấp nằm ở chính **giả định bit đều**. Phần cứng mới (Hexagon INT2/4/8 mixed precision, Blackwell MX đa định dạng) vừa khiến việc phá giả định này trở nên khả thi. Hướng này có lý thuyết dự đoán được, phương pháp suy ra từ lý thuyết, và triển khai được ngay. Đó là đủ ba trụ Insight / Method / Evidence.

**Vì sao T2 chạy song song:** giai đoạn reasoning làm thay đổi thước đo của cả lĩnh vực; T2 cung cấp (i) bộ đánh giá quỹ đạo dài mà T1 cũng phải vượt qua, và (ii) một đóng góp độc lập kiểu "analysis paper" nếu T1 gặp khó. Hai hướng có thể hội tụ: **waterfilling dưới thước đo distortion đúng**, tức trọng số theo độ nhạy của quỹ đạo thay vì MSE từng lớp.

---

## 4. Pilot 72 giờ (bắt buộc trước G2)

### Pilot T1 (khoảng 30 GPU-giờ)
1. Thu covariance activation Σ (128 × 2048 token) cho mọi lớp linear của Llama-3.2-1B và Qwen3-1.7B.
2. Với mỗi lớp: tính pivot Cholesky (hoặc phổ riêng) × phương sai trọng số; vẽ đường waterfilling D(R); tính **R_crit** và **khoảng cách cấp phát đều so với waterfilling Δ(R)** tại R ∈ {1.5, 2, 2.5, 3, 4}.
3. Cài "tiered GPTQ" thô: cấp phát tầng {0, 2, 4, 8} cho từng khối 128 cột theo Lagrangian, rồi GPTQ với lưới của từng khối; so với GPTQ-2bit-g128 ở cùng bits/weight hiệu dụng (≈ 2.25).
4. **Tín hiệu Go:** (a) R_crit trung vị giữa các lớp ≥ 1.5 bit; **và** (b) tiered thu hẹp ≥ 30% khoảng cách PPL WikiText-2 tới FP16 so với GPTQ đều ở 2.25 bit.
5. **Tín hiệu Kill/Adjust:** R_crit < 1 bit ở đa số lớp → lý thuyết chuyển pha chỉ đúng một phần; chuyển trọng tâm sang **độ lệch của quantizer vô hướng thật ở rate thấp** so với giới hạn R–D (tầng distortion vận hành).

### Pilot T2 (khoảng 40 GPU-giờ)
1. R1-Distill-Qwen-1.5B (hoặc Qwen3-1.7B thinking): FP16 so với W4A16-GPTQ, W3A16-GPTQ và W4A4-QuaRot trên 100 câu MATH-500, coupled sampling, k = 4.
2. Ghi lại mọi điểm rẽ nhánh; với 200 điểm rẽ nhánh ngẫu nhiên, cho model FP chạy tiếp 4 lần từ mỗi tiền tố (FP và Q), rồi ước lượng độ có hại.
3. **Tín hiệu Go:** ≤ 20% điểm rẽ nhánh gây ≥ 60% tổng mất mát accuracy (tập trung); hoặc coupled divergence rate tương quan Spearman ≥ 0.8 với accuracy cuối qua 6 cấu hình.
4. **Tín hiệu Kill/Adjust:** độ có hại phân bố đều → bỏ nhánh "cấp phát có mục tiêu", giữ nhánh proxy và metric chi phí (analysis paper).

### Pilot T5 (chỉ khi kích hoạt)
SD-Turbo 1-step: PTQ W4A8 per-tensor static (AIMET) so với MixDQ; FID/CLIP trên COCO-5k; đo trên AI Hub.

---

## 5. Kiểm tra trùng lặp tại G2 (checklist)
- [ ] arXiv listing 30 ngày gần nhất: "waterfilling", "rate allocation", "mixed-precision" + "LLM quantization"; "fork" + "quantized" + "reasoning".
- [ ] OpenReview ICLR 2027 submissions (đã công khai từ tháng 10/2026): tìm theo từ khoá.
- [ ] "Cited by" của WaterSIC (2603.04956), HRQMM-II (2605.13768), 2611.01669, ONPTQ (2609.36828), ReQAT (2606.15682), LLVQ (2603.11021).
- [ ] GitHub: các repo của IST-DASLab, Cornell-RelaxML và nhóm Polyanskiy; llm-compressor PR về "mixed precision".
- [ ] Ghi kết quả vào `state/decision_log.md`.
