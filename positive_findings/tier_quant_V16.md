# Kết quả dương — tier quant V16 (wave 2, DIRECTIONS_V16.md)

Số liệu đầy đủ: `experiments/qlab_docs/RESULTS_V16.md`, `experiments/results_v16.json`, `experiments/results/v16-*`.

### V16-P1 — Lỗi của tier trên Qwen3 là do LỆCH MIỀN của Fisher, không do phương sai; Fisher từ WikiText-2 train sửa được
- **Bằng chứng (D1/D7, 3 seed):** E và Hessian giữ nguyên (C4), chỉ đổi Fisher.
  - Qwen3-4B-Base W3g128: tier +0,020 so với GPTQ; `tierF__wikitext2` −0,038 [−0,041, −0,036]; oracle −0,037. Lấp được 1,02 khoảng tier→oracle.
  - Qwen3-4B-Base W2g64: lấp 0,94. Qwen3-1.7B-Base: lấp 0,80.
  - Tăng mẫu C4 từ 128 lên 512 chuỗi không giúp (lấp 0,02–0,28), nên nguyên nhân là lệch chứ không phải phương sai.
  - Spearman theo hàng với Fisher oracle: WikiText 0,98–0,99, C4 0,92–0,96.
- **Không chỉ là overfit miền:** trên Qwen3-4B, Fisher WikiText còn cải thiện **PPL C4** (W3: 15,39 → 15,04; W2: 40,9 → 34,3).
- **Trên Qwen2.5-3B:** giữ được ≥ 100% lợi của tier.
- `tierF__wikitext2` là biến thể duy nhất đạt cả 3 tiêu chí headline của DIRECTIONS_V16 §6.
- **Cảnh báo công bằng:** đang chạy D24 (GPTQ cũng calib WikiText-2) và D25 (zero-shot) trước khi claim.

### V16-P2 — AWQ làm base cứu tier trên Qwen3-4B-Base W3 (seed 0, là seed xấu)
- AWQ base: GPTQ 9,685, tier 9,418. Trên base thường cùng seed: tier 11,13, GPTQ khoảng 9,7. Mới có một seed.

### V16-P3 — Công bằng (D24): khi MỌI phương pháp calib cùng miền (WikiText-2 train), tier thắng GPTQ ở mọi ô, kể cả Qwen3
- **Bằng chứng (ΔNLL tier − GPTQ):**
  - Qwen3-4B-Base W3g128: 9,199 → 8,936, −0,029 [−0,031, −0,027], 3 seed.
  - Qwen3-4B-Base W2g64: 27,93 → 19,96, −0,336.
  - Qwen2.5-3B W3: −0,054.
  - Llama-3-8B W3: 7,88 → 7,40, 1 seed.
- PPL C4 (ngoài miền) của tier cũng tốt hơn GPTQ cùng calib: 15,37 so với 15,72 (Qwen3 W3); 49,4 so với 81,5 (W2).
- **Hàm ý:** "Qwen3 anomaly" không phải giới hạn của phân bổ theo hàng. Đó là hệ quả của việc Fisher nhạy với miền calib hơn nhiều so với Hessian GPTQ.

### V16-P4 — Zero-shot (D12/D25, Qwen3-4B-Base W3g128 seed 0, là seed xấu): median-of-means Fisher trên C4 cứu được tác vụ
- **TB 6 tác vụ** (acc_norm/acc; arc_e, arc_c, hellaswag, piqa, winogrande, lambada):

  | Phương pháp | TB |
  |---|---|
  | bf16 | 0,697 |
  | GPTQ | 0,659 |
  | tier (C4) | 0,607 (arc_e 0,603) |
  | `tierF__c4_mom` | **0,677** (arc_e 0,773, arc_c 0,508) |
  | `tierF__wikitext2` | 0,672 |
  | `tierF__c4_seqnorm` | 0,652 |

- **Hàm ý:** median-of-means (không dùng thông tin miền eval) loại được vài chuỗi C4 chi phối Fisher. Một seed; PPL của MoM trên Qwen3-4B đang chờ job `v16w3-agg-q4b-*`.

### V16-P5 — HEADLINE: Fisher chuẩn hoá theo chuỗi (seqnorm) trên C4, không cần dữ liệu cùng miền, sửa được Qwen3 và không làm hại mô hình khác
- **Cách làm:** mỗi chuỗi calib được chuẩn hoá về tổng năng lượng gradient bằng 1 trước khi lấy trung bình, nên không chuỗi nào chi phối được Fisher. Hessian và đường E giữ nguyên (C4).
- **Bằng chứng (D23, 3 seed; ΔNLL so với GPTQ):**
  - Qwen3-4B-Base W3g128: tier +0,020 → seqnorm **−0,051** [−0,054, −0,048] (PPL 9,71 → 9,23). Tốt hơn cả oracle (9,35): lấp 1,24 lần khoảng tier→oracle.
  - Qwen3-4B-Base W2g64: 46,45 → 31,56 (tier 37,41), lấp 0,54.
  - Qwen3-1.7B-Base: −0,073 (tier −0,077).
  - Qwen2.5-3B: −0,075 (tier −0,073).
- Đạt cả 3 tiêu chí headline mà **không dùng thông tin miền eval**. `c4_true_seqnorm` cũng đạt. `wikitext2_seqnorm` tốt nhất (lấp 1,04 khoảng) nhưng dùng dữ liệu cùng miền.
- **Cơ chế:** Fisher gộp theo token bị vài chuỗi C4 chi phối. Trên Qwen3-4B seed 0, top-1% hàng giữ 70% khối lượng; Qwen2.5 chỉ khoảng 30%. Chuẩn hoá theo chuỗi là ước lượng M bền vững trên đơn vị chuỗi.
- **Còn chờ:** Llama-3-8B (`v16w3-agg-l8`), Llama-3.2-3B, GSM8K instruct (`v16w3-gsm`).

### V16-P6 — Xác nhận seqnorm (wave 4): zero-shot 3 seed, GSM8K instruct, Llama-3-8B W3
- **Zero-shot** (Qwen3-4B-Base W3g128, TB 6 tác vụ, seed 0/1/2):

  | Phương pháp | seed 0 | seed 1 | seed 2 | TB |
  |---|---|---|---|---|
  | GPTQ | 0,659 | 0,654 | 0,652 | 0,655 |
  | tier | 0,607 | 0,660 | 0,662 | 0,643 |
  | **seqnorm** | 0,652 | 0,673 | 0,682 | **0,669** |
  | MoM | 0,677 | 0,668 | 0,671 | 0,672 |

- **GSM8K** (Qwen3-4B instruct W3g128, calib C4, 3 seed, 1319 câu):
  - GPTQ 79,3%, tier 65,5%.
  - **seqnorm 77,0%**, PPL wt2 15,56 so với GPTQ 15,67. Lấy lại khoảng 84% mức mất của tier.
  - `mixgsm_seqnorm` 77,8% (PPL 16,5).
- **Llama-3-8B W3 seed 0:** seqnorm 7,754 so với tier 7,801 (tốt hơn), oracle 7,738.
- **W4 Qwen3-4B-Base:** mọi phương pháp ngang nhau (8,21–8,24), không hại.

### V16-P7 — Llama-3.2-3B W3g128 (seed 0, T4 fp16): seqnorm tốt nhất
- PPL wt2: GPTQ 17,67 · tier 11,54 · **seqnorm 11,28** · wikitext2_seqnorm 11,93 · oracle 12,54 · MoM 15,07 · true_seqnorm 17,03.
- Seqnorm không làm hại họ Llama ở W3. Ngược lại, MoM và true_seqnorm không ổn định trên mô hình này, nên chỉ giữ seqnorm làm phương pháp chính.
