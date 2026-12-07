# 07 — Ngân hàng ý tưởng vòng 2 (2026-12-05): 24 hướng cho NeurIPS

> Cách sinh ý tưởng: đảo các giả định ngầm của văn liệu (bit đều, lỗi độc lập giữa các bước, calibration teacher-forced,
> scale động), mượn lý thuyết từ ngành khác (truyền thông số/tương tự, sigma-delta, extreme-value, performance difference lemma,
> rate–distortion), và giải thích các mâu thuẫn trong `01_survey.md`. Mỗi ý tưởng đã được kiểm tra trùng lặp nhanh (2–3 truy vấn).
> **Verdict:** NOVEL = chưa thấy công trình trùng · PARTIAL = có phần trùng, nêu điểm khác · SCOOPED = đã có.
> Điểm theo rubric `02_topic_selection.md` (N/D/P/F/C/E/A).

## 0. Bảng xếp hạng

| # | Ý tưởng | Cụm | Verdict | Điểm | GPU-h |
|---|---|---|---|---|---|
| A | Tiered Waterfilling (hướng A, 03_deep_dives) | IV | PARTIAL→mở (WaterSIC entropy-coded) | 4.30 | 1.5–2.5k |
| I-4 | **Sigma-delta KV theo trục token** ★ | I | **NOVEL** (đọc kỹ 2607.23390 trước) | 4.43 | 0.3–0.8k |
| I-2 | **Định luật precision theo độ dài ngữ cảnh** ★ | I | PARTIAL — lý thuyết mở | 4.18 | 0.3–0.8k |
| I-1 | **Token là bộ lặp số** ★ | I | PARTIAL — phần lớn mở | 4.03 | 0.8–1.5k |
| V-18 | Cái giá của scale tĩnh + transform gộp được | V | PARTIAL — lý thuyết mở | 4.00 | 0.5–1k |
| IV-17 | Độ nhạy từ trạng thái Adam (không dữ liệu) | IV | **NOVEL** (rủi ro: PQI 2503.01901) | 3.90 | 0.2–0.5k |
| II-6 | Lượng tử hoá xoá post-training (RL/an toàn) | II | PARTIAL — đông lân cận | 3.78 | 0.5–1k |
| I-3 | Bias–variance của quantizer KV dưới softmax | I | PARTIAL — lý thuyết mở | 3.78 | 0.3–0.6k |
| B | Giải phẫu quỹ đạo (hướng B) | — | PARTIAL | 3.73 | 2–3k |
| V-19 | Retrofit attention dễ lượng tử hoá | V | PARTIAL — khá mở | 3.70 | 1–2k |
| III-10 | Lỗi tương quan giới hạn test-time scaling | III | PARTIAL — lý thuyết plateau mở | 3.70 | 0.5–1k |
| IV-14 | Waterfilling bộ nhớ toàn cục | IV | PARTIAL | 3.65 | 0.5–1k |
| V-20 | Scale tĩnh bất biến adapter | V | PARTIAL | 3.65 | 0.2–0.5k |
| VI-22 | Lý thuyết chuyển đổi định dạng QAT | VI | NOVEL (góc lý thuyết) | 3.55 | 0.1–0.3k |
| IV-16 | Chỉ số khả lượng tử hoá, 50+ model | IV | PARTIAL | 3.53 | 0.5–1k |
| V-21 | Transform coding nhân quả cho KV | V | PARTIAL | 3.48 | 0.3–0.8k |
| VI-23 | Lượng tử hoá công bằng ngôn ngữ (tiếng Việt) | VI | PARTIAL | 3.43 | 0.2–0.5k |
| II-7 | Nhiễu lượng tử hoá trong rollout RL | II | PARTIAL | 3.30 | 1–2k |
| III-12 | Nghĩ thấp, trả lời cao | III | PARTIAL | 3.30 | 0.5k |
| II-8 | Kernel lượng tử hoá bất biến theo batch | II | PARTIAL (thiên kỹ thuật) | 3.28 | 0.2–0.5k |
| I-5 | Diffusion LLM: co hay khuếch đại lỗi | I | PARTIAL (bằng chứng ngược) | 3.25 | 0.5k |
| II-9 | RL trên checkpoint gốc low-bit | II | PARTIAL | 3.13 | 2k+ |
| III-13 | Speculative bit-plane | III | SCOOPED (SPEQ, BitNest) | 2.9 | — |
| III-11 | Định luật suy luận tối ưu bộ nhớ | III | SCOOPED (2510.10964) | 2.9 | — |
| IV-15 | Thống nhất eviction + quantization KV | IV | SCOOPED (RDKV 2605.08317, ARKV, RateQuant) | 2.8 | — |
| VI-24 | Tiến hoá chương trình bằng LLM | VI | SCOOPED (QuantForge 2609.34680) | 2.8 | — |

---

## Cụm I — Động lực học của lỗi lượng tử hoá (lý thuyết vòng lặp)

### I-1. "Token là bộ lặp số" (Tokens are repeaters): vòng lặp số và vòng lặp tương tự trong LLM lượng tử hoá
- **Insight:** việc lấy mẫu token là một bộ **tái tạo tín hiệu số**: trạng thái bị "kéo" về một codebook rời rạc ở mỗi bước, nên nhiễu lượng tử hoá chỉ lan truyền khi
  vượt **biên logit (margin)**, giống bộ lặp trong truyền thông số. Ngược lại, các vòng **tương tự** (KV cache tích luỹ, recurrent state của Mamba/GDN, latent reasoning
  dạng Coconut/KaVa, embedding phản hồi liên tục) **không có tái tạo**, nên lỗi tích luỹ.
- **Dự đoán kiểm chứng được:** (a) P(rẽ nhánh) ≈ P(|nhiễu logit| > margin), nên xác suất rẽ nhánh mỗi bước dự đoán được từ phân phối margin của model FP và phương sai nhiễu đo một lần;
  (b) latent reasoning chịu lượng tử hoá kém hơn token CoT ở cùng bit một cách đơn điệu theo số bước latent; (c) hiện tượng GDN state mong manh trong khi Mamba-2 bền
  được giải thích bằng hệ số co (contraction) của vòng tương tự.
- **Phương pháp:** "tái tạo định kỳ" (periodic regeneration): chiếu state/latent về một codebook học được mỗi k bước như một mã sửa lỗi; cấp phát precision ưu tiên vòng tương tự.
- **Thí nghiệm quyết định:** đo hệ số khuếch đại vòng (Jacobian dọc quỹ đạo) cho token loop so với state/latent loop trên Qwen3.5 hybrid và Coconut-style; kiểm tra dự đoán (a) với coupled sampling.
- **Vì sao NeurIPS:** một khung lý thuyết thống nhất cho 4 hiện tượng rời rạc (fork, KV collapse, state fragility, latent reasoning), có dự đoán định lượng. Verdict: PARTIAL, phần lớn mở. Tích luỹ trong vòng tương tự đã được biết riêng lẻ (Nemotron 3 SSM cache; 2609.30950 dùng observability Gramian; 2602.01148 nói định tính về latent CoT). **Chưa có** lý thuyết tái tạo theo biên logit, thí nghiệm lượng tử hoá latent CoT, hay tái lượng tử hoá định kỳ về codebook.

### I-2. Định luật precision theo độ dài ngữ cảnh cho KV cache (extreme-value law)
- **Insight:** truy xuất thành công khi `q·k_target − max_{j≤N} q·k_j > nhiễu lượng tử hoá`. Cực đại của N distractor tăng như `σ√(2 ln N)`, nên **biên thu hẹp theo ln N**.
  Với bit cố định, tồn tại độ dài sụp đổ `N*(b)`, và số bit cần thiết tăng theo `½ log₂ ln N` cộng hệ số chia sẻ (GQA group size, MLA dùng chung latent).
- **Dự đoán:** giải thích "4-bit mất 59% ở > 64K" (2505.20276) và NIAH sụp ở 2.5 bit; dự đoán `N*(b)` trong ±2× trên RULER cho ≥ 3 model.
- **Phương pháp:** precision KV **tăng theo vị trí/độ dài** (length-adaptive): token cũ được nâng hoặc hạ bit khi N tăng; nhân với hệ số GQA/MLA.
- **Thí nghiệm rẻ:** NIAH tổng hợp + RULER, quét bit × độ dài × group size trên 3 model (≈ 150 GPU-h). Verdict: PARTIAL, lý thuyết mở. "Length, Not Bit Width" (poster NeurIPS'26) chỉ quan sát rằng KV quant đẩy vách NIAH ngắn lại 2–3×, không có lý thuyết, không quét số distractor. Lập luận crowding theo log N có ở Scalable-Softmax (2501.19399) nhưng không có lượng tử hoá.

### I-3. Lý thuyết bias–variance của quantizer KV dưới softmax (giải quyết tranh cãi QJL/TurboQuant)
- **Insight:** với attention **nhọn** (entropy thấp, thường gặp trong reasoning dài), nhiễu không chệch nhưng phương sai lớn trên key bị softmax khuếch đại theo hàm mũ
  (`E[e^{X}] > e^{E[X]}`), nên quantizer có chệch nhưng phương sai thấp thắng. Ngưỡng chuyển đổi là một hàm của nhiệt độ/entropy attention.
- **Phương pháp:** chọn quantizer (hoặc trộn residual QJL) theo entropy attention của từng head; chứng minh cận KL trường hợp xấu nhất.
- **Thí nghiệm quyết định:** cùng ngân sách bit, so sánh MSE-quantizer, QJL và hỗn hợp theo entropy trên AIME (nơi K3V2 cho 0 điểm) và LongBench.
- Verdict: PARTIAL (đã có các bản tái hiện thực nghiệm phản bác QJL: 2605.08114, OScaR 2605.19660 `[snip]`; **chưa có lý thuyết theo entropy**).

### I-4. Lượng tử hoá sigma-delta cho KV cache theo trục token
- **Insight:** token được ghi vào KV **tuần tự**, đúng thiết lập kinh điển của sigma-delta. Nếu mang phần dư `e_t` sang token kế tiếp (`Ṽ_t = Q(V_t + e_{t−1})`),
  thì đầu ra attention `Σ a_t Ṽ_t` có lỗi **telescoping**: `Σ (a_t − a_{t+1}) e_t`, bị chặn bởi **total variation của trọng số attention** thay vì tăng như √T.
  Attention trên ngữ cảnh dài thường trơn ngoài các token sink, nên được lợi lớn **mà không tốn thêm bộ nhớ**.
- **Mở rộng:** noise shaping bậc cao khớp với phổ của attention; dùng riêng cho V (key đi qua softmax nên dùng I-3); xử lý token sink riêng.
- **Thí nghiệm rẻ:** V2/K4 với và không có error feedback trên LongBench/RULER/AIME; đo TV(a) để kiểm chứng cận. Verdict: **NOVEL** cho trục token/KV. Phải đọc kỹ 2607.23390 (error feedback theo **độ sâu** residual, có lập luận telescoping) và trích dẫn GPFQ (2010.15979), SPFQ (2309.10975), 2404.08131, Sigma-Delta Quantized Networks (1611.02024).

### I-5. Diffusion LLM (LLaDA/Dream): động lực tự sửa lỗi so với tích luỹ tự hồi quy
- **Insight:** khử nhiễu lặp có thể **co** (contractive), tức sửa được lỗi lượng tử hoá ở các bước sau, trái với tự hồi quy. Văn liệu báo cáo lỗi **tăng** qua các bước → câu hỏi đúng: điều kiện (lịch nhiễu, tỉ lệ mask, remasking) để động lực khử nhiễu co thay vì khuếch đại; giả thuyết phụ: remasking = "tái tạo số" của I-1.
- **Phương pháp:** cấp phát bit theo bước khử nhiễu (thấp ở đầu, cao ở cuối) và theo trạng thái mask. Verdict: PARTIAL, **có bằng chứng ngược**: 2508.14896, DLLMQuant (2508.14090), Quant-dLLM (2510.03274), STaR-Quant (2606.04945 `[snip]`) báo cáo lỗi **tăng** qua các bước. Phải đổi giả thuyết thành "khi nào khử nhiễu co và khi nào khuếch đại" và cấp phát bit theo bước (chưa ai làm).

---

## Cụm II — Lượng tử hoá và post-training

### II-6. "Lượng tử hoá xoá post-training" (Quantization erases post-training) ★
- **Insight:** delta của RL (và cả alignment an toàn) **rất nhỏ và thưa**, nhỏ hơn bước lưới lượng tử hoá. Với RTN/GPTQ, `Q(W_base + ΔW) ≈ Q(W_base)` cho phần lớn trọng số,
  nên PTQ **kéo model RL về gần base**. Điều này giải thích vì sao model RL-trained mất nhiều hơn model distill (2504.04823) và vì sao an toàn suy giảm khi lượng tử hoá.
- **Lý thuyết:** xác suất "sống sót" của delta ≈ |δ|/Δ khi có subtractive dither (không chệch); với RTN nó phụ thuộc vào vị trí của w trong ô lưới. GPTQ error feedback
  bảo toàn delta theo tổng nhưng không theo hướng.
- **Phương pháp:** (a) PTQ **ý thức delta**: mục tiêu giữ `⟨Q(W) − Q(W_base), ΔW⟩` (biết base vì model mở thường công bố base); (b) tầng delta: base ở INT4 cộng delta ở dạng
  thưa hoặc low-rank với precision cao (rất nhỏ); (c) dither có hạt giống (seeded dither) để delta được bảo toàn theo kỳ vọng.
- **Thí nghiệm quyết định:** đo "delta survival" cho các cặp base/RL công khai (Qwen3-Base→Qwen3, DeepSeek-R1-Distill, OLMo-2-Instruct/RLVR) ở 3/4/8 bit;
  tương quan với mất mát AIME/MATH và tỉ lệ từ chối an toàn. Verdict: PARTIAL, lân cận đông. Cơ chế đã được chỉ ra cho **unlearning** (2410.16454, ICLR'25: kiến thức đã quên quay lại 21% → 83% ở 4-bit); DAQ (2603.22324) giữ dấu và cosine của ΔW (FP8); an toàn: Q-resafe (2506.20251). **Còn mở:** đo delta survival trên model RL reasoning, tầng delta thưa, dither có seed. Phải định vị như phần tổng quát hoá của 2410.16454.

### II-7. Lý thuyết nhiễu lượng tử hoá trong rollout RL: thăm dò hay thiên lệch
QeRL nói nhiễu giúp thăm dò; Jet-RL và FP8-RL nói nó gây sụp. Phân rã nhiễu lượng tử hoá trên logit thành **nhiễu nhiệt độ** (tăng entropy, có thể có lợi) và **thiên lệch có cấu trúc**
(lệch importance ratio tăng theo độ dài chuỗi). Dự đoán điều kiện chuyển pha theo độ dài rollout × định dạng × thuật toán (GRPO/DAPO). Phương pháp: hiệu chỉnh chính xác bằng logprob
của chính policy đã lượng tử hoá (có sẵn, không cần mô hình FP). Verdict: PARTIAL (AIS 2605.13907, Calibrated Clipping 2609.22870 `[snip]`; thiếu lý thuyết phân rã).

### II-8. Kernel lượng tử hoá không bất biến theo batch → lệch huấn luyện–suy luận và đánh giá không tái lập
Scale động per-tensor, split-K và chọn kernel theo kích thước batch làm cùng một prompt cho logits khác nhau theo batch. Đo tác động lên RL (off-policy ngầm) và trên benchmark;
thiết kế lượng tử hoá bất biến theo batch (scale per-token/khối cố định, reduction tất định). Verdict: PARTIAL, thiên kỹ thuật: 2609.04748, 2611.32848, 2610.09111 `[snip]`, 2511.17826, QaRL (2604.07853).

### II-9. RL trực tiếp trên checkpoint gốc low-bit (MXFP4/NVFP4/INT4)
Fine-tune có thể gộp giữ nguyên lưới đã có (Scale-QLoRA 2609.04526, merge-aware LoRA), nhưng **RL** trên checkpoint gốc low-bit với đảm bảo về ổn định vẫn mở
(NVIDIA vẫn upcast lên BF16 rồi chạy QAT lại). Verdict: PARTIAL.

---

## Cụm III — Test-time compute

### III-10. Lỗi tương quan giới hạn test-time scaling; lượng tử hoá giải tương quan ★
- **Insight:** self-consistency/best-of-N chỉ trung bình hoá **nhiễu lấy mẫu**, không xoá được **thiên lệch hệ thống** của một model lượng tử hoá duy nhất. Vì vậy đường scaling theo N
  của model lượng tử hoá **bão hoà ở mức thấp hơn** model FP. Khoảng cách tăng theo N, chứ không thu hẹp như kỳ vọng.
- **Phương pháp:** mỗi mẫu dùng một **cách làm tròn khác nhau** cho tập nhỏ trọng số nhạy cảm (lưu thêm ≈ 0.05–0.1 bit dạng "bit lật thay thế", hoặc dither có seed theo mẫu),
  để lỗi giữa các mẫu độc lập và việc bỏ phiếu khử được thiên lệch.
- **Thí nghiệm quyết định:** đường accuracy theo N ∈ {1..64} cho FP so với W3/W4 trên MATH/AIME; đo tương quan lỗi giữa các mẫu. Verdict: PARTIAL: Ex Uno Pluria (2411.14860, NeurIPS'24) ensemble các bản stochastic rounding; 2511.22483 `[snip]` bỏ phiếu giữa các model lượng tử hoá khác nhau. **Chưa có** lý thuyết plateau do thiên lệch tương quan, hay đa dạng làm tròn theo từng mẫu trong cùng một batch decode.

### III-11. Định luật suy luận tối ưu bộ nhớ: (cỡ model, bit trọng số, bit KV, độ dài ngữ cảnh, số mẫu song song)
Mở rộng "Kinetics" và "Scaling Laws for Precision" sang suy luận reasoning dưới một ngân sách bộ nhớ/băng thông cố định. Câu hỏi thực tế: với 24GB nên chạy 32B-W3 hay 14B-W4 + KV4 với 8 mẫu?
Verdict: **SCOOPED phần lớn**: "Not All Bits Are Equal" (2510.10964, ICLR'26) và Kinetics (2506.05333). Chỉ còn phần tăng thêm (trục KV-bit tách riêng).

### III-12. "Nghĩ thấp, trả lời cao" (think low, answer high): precision theo pha sinh
Dùng định dạng lồng nhau (MSB slice) để chạy pha suy nghĩ ở bit thấp và pha trả lời/kiểm tra ở bit cao, chuyển đổi tức thì vì dùng chung bộ nhớ.
Kết hợp với I-1: lỗi ở pha suy nghĩ thường vô hại, lỗi ở token cam kết đáp án mới có hại. Verdict: PARTIAL (DP-LLM, MoBiQuant, ThinKV theo loại suy nghĩ cho KV).

### III-13. Speculative decoding dùng bit-plane lồng nhau
**SCOOPED một phần**: SPEQ (2510.18525), BitNest (2610.02800), ELMoE-3D (2604.14626). Chỉ còn góc lý thuyết: tỉ lệ chấp nhận = 1 − TV, dùng như metric chất lượng lượng tử hoá online, miễn phí. Ưu tiên thấp.

---

## Cụm IV — Cấp phát rate (họ Tiered Waterfilling, hướng A)

### IV-14. Waterfilling bộ nhớ toàn cục: trọng số × KV × state × expert (có trọng số theo tần suất)
Mở rộng A: **một mực nước** cho mọi thứ chiếm bộ nhớ hoặc băng thông. Lỗi từ các nguồn cộng gần như tuyến tính (2611.38968). Với MoE, trọng số distortion là xác suất routing và chi phí
băng thông khi offload cũng nhân theo tần suất. Verdict: PARTIAL (MxMoE, KVTuner, HOBBIT làm từng phần, heuristic).

### IV-15. Thống nhất KV eviction và KV quantization: waterfilling theo token với thăng/giáng hạng online
Eviction = tầng 0 bit; số bit ∝ log(độ quan trọng attention); trong reasoning dài, độ quan trọng thay đổi nên cần **thăng hạng** (lưu residual nhỏ). Verdict: **SCOOPED**: RDKV (2605.08317 `[snip]`), poster NeurIPS'26 "KV Cache Compression via Attention Output Distortion Minimization", RateQuant (2605.06675), ARKV (2603.08727).

### IV-16. Chỉ số "khả lượng tử hoá" (quantizability index) và điều tra 50+ model mở
Vì sao Qwen khó hơn Llama? Dùng thống kê phổ rẻ (R_crit, AM/GM của hướng A; QKV bias, QK-norm, RoPE base, token/param) để dự đoán suy giảm PTQ trên 50+ model;
kiểm tra nhân quả bằng các ablation pretraining nhỏ. Phù hợp Datasets & Benchmarks track. Verdict: PARTIAL: 2510.06213 (ICLR'26, liên hệ LR decay với lỗi PTQ), 2408.15301 (vì sao Llama-3-70B khó). Chưa có predictor trên 50+ model.

### IV-17. Độ nhạy không cần dữ liệu từ trạng thái optimizer
Moment bậc hai của Adam ≈ Fisher đường chéo ở cuối pretraining (OLMo có công bố optimizer state). Nhà phát triển model có thể **công bố bản đồ độ nhạy** cùng checkpoint. Verdict: **NOVEL** cho phần Adam-v (YAQA chỉ nhắc qua). Rủi ro: PQI (2503.01901) cho thấy proxy gradient/Hessian đánh giá thấp mất mát → phải hiệu chỉnh.

---

## Cụm V — On-device / Qualcomm

### V-18. Lý thuyết "cái giá của scale tĩnh" và transform gộp được tối thiểu hoá nó
Mất mát rate của scale per-tensor tĩnh so với per-token động ≈ hàm của biến thiên dải động giữa các token (token sink, massive activation). Đưa ra transform gộp được (kiểu FPTQuant)
tối ưu trực tiếp số hạng này, kèm đo trên Hexagon. Verdict: PARTIAL, lý thuyết mở: Quant.npu (2605.20295, static hoàn toàn với rotation học được, không có lý thuyết), MergeQuant (2503.07654), FPTQuant, SASQ `[snip]`.

### V-19. Gắn lại kiến trúc dễ lượng tử hoá vào model đã pretrain (retrofit gated attention / clipped softmax)
Distill ngắn (vài tỉ token) để loại bỏ attention sink và massive activation, sau đó W8A8/W4A8 tĩnh không cần rotation. Đây là follow-up trực tiếp của Quantizable Transformers (Qualcomm) và Gated Attention (NeurIPS'25 best paper). Verdict: PARTIAL, khá mở: mọi biến thể gated/clipped đều train từ đầu (2505.06708, 2510.09017, 2601.22966, TWEO 2511.23225). Gần nhất không cần huấn luyện lại: CushionCache (2406.12016), PrefixQuant. Chưa thấy chuyển attention của LLM đã pretrain bằng distillation ngắn cho NPU tĩnh.

### V-20. Scale tĩnh bất biến với adapter cho triển khai đa adapter trên NPU
Khi chuyển LoRA/SHiRA, phân phối activation đổi nên scale tĩnh sai. Đề xuất: scale phủ tập adapter (robust range) có lý thuyết, hoặc bảng scale theo adapter kèm chi phí chuyển đổi. Verdict: PARTIAL (chưa thấy công trình trực tiếp; độ sâu vừa phải).

### V-21. Transform coding nhân quả theo trục chuỗi cho KV (STaMP cho decode)
DCT/wavelet theo khối token **nhân quả**: khối đã đóng được biến đổi rồi lượng tử hoá với waterfilling theo hệ số. Liên quan CacheGen (nén KV để truyền qua mạng) và STaMP. Verdict: PARTIAL.

---

## Cụm VI — Định dạng, công bằng, khám phá tự động

### VI-22. Lý thuyết chuyển đổi định dạng cho checkpoint QAT
Model QAT bền với **nhiễu của lưới nguồn**, không phải lưới đích. Phát biểu chuyển đổi (NVFP4 → MXFP4, FP4 → INT4 cho NPU, INT4 → tiered 2.x) như lượng tử hoá có thông tin phụ:
đã biết ô lưới nguồn của mỗi trọng số. Có cận sai số và thuật toán. Verdict: NOVEL ở góc lý thuyết (chỉ có PR kỹ thuật), độ sâu vừa phải.

### VI-23. Lượng tử hoá công bằng ngôn ngữ (tiếng Việt và ngôn ngữ ít tài nguyên)
Token hiếm có biên logit nhỏ hơn (I-1), nên lượng tử hoá hại ngôn ngữ ít tài nguyên nhiều hơn. Dự đoán định lượng từ tần suất token, phương pháp cấp phát theo biên.
Verdict: PARTIAL (Marchisio et al. 2024 đã quan sát; thiếu lý thuyết và phương pháp). Lợi thế riêng: benchmark tiếng Việt.

### VI-24. Khám phá thuật toán lượng tử hoá bằng tiến hoá chương trình với LLM
**Gần như SCOOPED**: QuantForge (2609.34680). Chỉ còn góc "hàm thưởng = khoảng cách rate–distortion lý thuyết" để tránh overfit benchmark. Ưu tiên thấp.

---

## Danh mục paper đề xuất (kết hợp ý tưởng thành câu chuyện lớn)
| Paper | Ghép | Thông điệp |
|---|---|---|
| **P1 (chính)** | A + IV-14 + IV-16 | "Vách 2–3 bit là hệ quả của cấp phát đều; waterfilling theo tầng phần cứng vượt qua nó" |
| **P2** | I-1 + B + III-12 | "Token là bộ lặp số: lý thuyết thống nhất về nơi lỗi lượng tử hoá tích luỹ, cùng phân rã chính xác theo điểm rẽ nhánh" |
| **P3** | II-6 (+ an toàn) | "Lượng tử hoá xoá post-training, và cách giữ lại nó" |
| **P4 (rủi ro scoop thấp nhất)** | I-4 + I-2 (+ I-3) | "Định luật precision theo độ dài cho KV, và sigma-delta KV không tốn thêm bộ nhớ" |
| **P5** | III-10 (+ III-11) | "Lỗi tương quan giới hạn test-time scaling của model lượng tử hoá" |
| **P6 (on-device)** | V-18 + V-19 | "Lượng tử hoá tĩnh không rotation cho NPU" |
