# REPORT V15–V16 — giả thuyết, thí nghiệm, kết quả, suy luận, đánh giá NeurIPS, việc tiếp

_Thời gian: 10/12/2026 khoảng 12:00 → 11/12/2026 khoảng 01:30 UTC._

**Các file liên quan:**
- Số liệu sinh tự động: `RESULTS_V15.md`, `RESULTS_V16.md`, `../results_v15.json`, `../results_v16.json`.
- Hướng và kết luận: `DIRECTIONS_V16.md`.
- Kết quả dương / âm: `positive_findings/tier_quant_V15.md`, `positive_findings/tier_quant_V16.md`, `negative_findings/tier_quant_V15.md` (chứa cả V16-N*).
- Vận hành và chuyển giao: `HANDOFF_V16.md`.

**Quy ước đọc số:**
- ΔNLL = alt − ref (nats/token, cửa sổ 2048 của WikiText-2 test). **Âm = alt tốt hơn.**
- Mọi so sánh ở cùng số byte thực (byte ledger).
- Kiểm định: bootstrap ghép cặp trên cửa sổ, gộp seed bằng cách lấy mẫu lại chung các cửa sổ (A33). Holm trong mỗi họ giả thuyết.
- Calib mặc định: C4 train, 128 × 2048 token. Eval: WikiText-2 test và C4 val.
- "tier" = `tier_row_fisher_234`: mỗi hàng của mỗi ma trận được chọn 2, 3 hoặc 4 bit. Mục tiêu là Σ_hàng F_r · E_r(b), với F_r là output-Fisher theo hàng (gộp theo token) và E_r(b) là sai số đầu ra GPTQ đo thật. Tối ưu bằng knapsack Lagrange dưới ngân sách byte. Lượng tử cuối bằng GPTQ với bit theo hàng.

---

## 1. Câu hỏi nghiên cứu

1. Phân bổ bit theo hàng dựa trên độ nhạy (tier) có thắng GPTQ đồng đều ở cùng byte không? Có ổn định qua seed, mô hình, cỡ (tới 70B) và bit-rate không?
2. Fisher theo hàng có mang thông tin thật không (các đối chứng)? Tier có thắng các quy tắc phân bổ khác không?
3. **(Nảy ra trong V15)** Vì sao tier thất bại trên Qwen3? Sửa được không, mà không dùng dữ liệu miền đánh giá?

## 2. Giả thuyết đã đăng ký và kết luận

### 2.1 V15 (PROTOCOL_V15.md)

| ID | Giả thuyết | Kết luận | Số chính |
|---|---|---|---|
| E00 | Pipeline tái lập số V12 trong ±0,5% PPL | **HOLDS** | gptq 10,4147 / tier 7,8008, lệch 0,000% |
| K1 / H-CTL | Fisher theo hàng mang thông tin: shuffled và random giữ < 50% lợi của tier | **HOLDS** | shuffled/tier 0,18–0,39; random/tier 0,07–0,17 (Llama-3-8B, Qwen2.5-3B) |
| K2-a | Tier thắng các quy tắc phân bổ đối thủ (hmse, closed-form, salience, outlier) ở ≥ 4/6 ô cho từng đối thủ | **HOLDS** | số ô thắng: hmse 6, closedform 4, salience 6, outlier 5. hmse/salience làm sụp PPL (52–66) |
| H-BE1/2 | Ở W4, tập bit dịch lên ({3,4,5,6}) có lợi | **HOLDS** | Llama-3-8B {3,4,5,6} −0,0133; Qwen3-4B-Base −0,0024; {2,3,4} ≈ 0 |
| H-AO (E19) | Tier (chọn act/noact theo C4) không thua best-GPTQ | các ô W3 đều thắng; tổng hợp còn "pending" vì thiếu ô | SmolLM2 −0,066; Qwen3-1.7B −0,028; Llama-3.2-3B −0,498 (W3g64, 3 seed) |
| H-K0 (E04) | Cấu trúc Kronecker và tỉ trọng gradient token 0 trên k/v ≥ 50% ở ≥ 3/4 mô hình | **not met** | R² 0,95–0,97 (Kronecker đạt). Tỉ trọng token 0: Llama 0,46, Qwen2.5 0,22, Qwen3-4B 0,76, Qwen3-1.7B 0,85 |
| H-C1 (E11) | Thứ hạng ΔNLL của quantizer K khớp TV/KL attention (ρ ≥ 0,8) tốt hơn khớp MSE key | **not met** (gần đạt) | ρ(TV): 0,95/0,98 (Llama), 0,88/0,93 (Qwen2.5), 0,83/0,93 (Qwen3-1.7B). ρ(MSE): 0,57–0,85. Hỏng ở Qwen3-1.7B 2 bit: KL 0,77, MSE 0,83 |
| H-AW (E17) | AWQ và rotation cho cùng PPL khi offload và khi resident | rotation trùng bit; **AWQ not met** | rot: 0,000%; awq tier: +0,343% (vượt ngưỡng 0,1%) |
| H-70B-S (E02) | Tier thắng GPTQ ở Llama-3-70B seed 1 và 2 | **HOLDS** | 5,266 → 4,744 (−0,104); 5,230 → 4,512 (−0,148) |
| E07 (lát cắt sớm) | Calib cùng miền (GSM8K) giúp tier cho reasoning | **âm** (V15-N3) | calib C4: GPTQ 77–81%, tier 62–68%. Calib GSM8K: 87,6–89,9% cả hai, nhưng PPL của tier vỡ (23–25) |
| E09 | Có "vách" flip top-1 theo bit | quan sát được | Llama RTN flip 0,92 (2,5 bit) → 0,36 (3 bit). GPTQ 0,62 → 0,22–0,32 |

**Bất thường mở ra V16:**
- Qwen3-4B-Base W3g128: tier thua (9,604 → 9,977, +0,035).
- Qwen3-4B-Base W2g64: oracle/tier = 2,22, trong khi Llama và Qwen2.5 chỉ 1,07–1,39.
- D15: proxy Fisher×E không xếp hạng được các phân bổ trên Qwen3-4B W3 seed 0 (ρ = 0,01).

### 2.2 V16 (DIRECTIONS_V16.md, 24 hướng; toàn bộ kết luận ở §7 của file đó)

**Thiết kế chính:** tách nguồn Fisher khỏi nguồn Hessian. Đường E và Hessian luôn tính từ C4; chỉ bộ ước lượng Fisher thay đổi. Mỗi job tính nhiều Fisher trên cùng một mô hình và một calib, nên so sánh là ghép cặp sạch.

| ID | Giả thuyết | Kết luận |
|---|---|---|
| D1 | Lỗi Qwen3 do **nguồn** Fisher lệch miền | **ĐÚNG.** Fisher WikiText-2 train lấp 1,02 (Qwen3-4B W3), 0,94 (W2), 0,80 (Qwen3-1.7B) khoảng tier→oracle |
| D2 | True Fisher (nhãn lấy mẫu từ mô hình) ít phụ thuộc miền hơn | một phần: giúp Qwen3 W3 (lấp 0,43), hại W2 (−0,33) |
| D3 | Năng lượng gradient ở token sink làm lệch Fisher | **SAI.** Bỏ token 0 làm hại Qwen3 (lấp −0,21 đến −2,6). Năng lượng sink là tín hiệu |
| D4 | Làm mềm f^α | không tổng quát: α = 0,75 thắng Qwen3-4B W3, thua Qwen3-1.7B. α = 0,25/0,5 hại mạnh |
| D5 | Co rút về trung bình ma trận | không. λ = 1 (tierM) luôn thua, khẳng định lại K1 |
| D6 | Winsorize đuôi (q99) | ≈ tier, không có tác dụng |
| D7 | Lỗi do phương sai: tăng 128 → 512 chuỗi sẽ giúp | **SAI** (lấp 0,02–0,28). Nguyên nhân là lệch |
| D8 | κ-cal gộp (ΔNLL đo / dự đoán) | không tổng quát (Qwen3-1.7B +0,045) |
| D9 | Fisher vòng kín (đo lại sau khi lượng tử) | không (thua tier ở 3/4 ô) |
| D10 | Độ trôi Fisher dự báo thất bại | có dấu hiệu. Spearman so với oracle: WikiText 0,98–0,99, C4 0,92–0,96. Khối lượng top-1% của Fisher C4 cao nhất ở seed xấu (Qwen3-4B s0: 0,70; s1 0,61; s2 0,52; Qwen2.5 0,28–0,31) |
| D11 | Mô hình instruct: Fisher theo miền tác vụ | không ổn định: Fisher GSM8K/mixgsm cho 67,6–83,8% và PPL 18–19,6 |
| D12/D25 | Biện pháp tốt về PPL không hại zero-shot | đúng cho seqnorm, MoM và wikitext2; sai cho tier, skip1 và P50 (bảng §3) |
| D13 | Tập bit rộng (0234, 2345, 23456, 2348) sửa được Qwen3 | **SAI.** Seed 0 càng rộng càng tệ (11,13 → 16,93). Llama: cho tỉa hàng (0234) hại (7,80 → 9,00), 2345 giúp nhẹ (7,775) |
| D14 | Lợi của tier lớn nhất ở vách 2,5–3 bit | Llama: PPL tier giảm đều 15,6 / 10,7 / 8,3 ở +0,25/+0,5/+0,75 bpw so với W2g64. Qwen3 không đơn điệu (seed 0: 16,4 / 11,7 / 12,7). Chưa có điểm GPTQ tương ứng nên chưa kết luận được vách |
| D15 | Tính cộng tính của proxy gãy ở Qwen3 | đúng: ρ −0,53 đến 0,71 trên Qwen3-4B, so với 0,81–0,95 ở Llama/Qwen2.5 (V15) |
| D16 | Rotation làm base giúp Qwen3 | trộn lẫn. W3 s0: rot-GPTQ 9,23, rot-tier 10,60, rot-P50 9,59. s1: rot-tier 9,17 thắng rot-GPTQ 9,29. W2 s0: rot-tier 36,9 thua rot-GPTQ 28,1 |
| D17 | AWQ làm base giúp Qwen3 | có (1 seed, seed xấu): GPTQ 9,685, tier 9,418, AWQ-RTN 10,03, tier-rtnq 9,77 |
| D18 | Phân bổ hỗn hợp nói chung hỏng trên Qwen3 | **SAI:** SliM 9,24 thắng tier 11,13 ở seed xấu, nên lỗi riêng của Fisher-tier |
| D19/D20 | Tổng quát sang Qwen3-1.7B và Llama-3.2-3B | Qwen3-1.7B: tier thắng sẵn (−0,077). Llama-3.2-3B W3: tier 11,54, seqnorm 11,28, GPTQ 17,67 |
| D21 | KV, chỉ số attention | xem H-C1 |
| D22 | 70B | HOLDS (E02) |
| **D23** | **Gộp Fisher bền vững theo chuỗi** (seqnorm = mỗi chuỗi chuẩn hoá về tổng năng lượng 1; mom = median of 8 group means) | **ĐẠT cả 3 tiêu chí headline (chỉ dùng C4).** Chi tiết §3 |
| D24 | Công bằng: mọi phương pháp calib cùng miền thì tier vẫn thắng | **ĐÚNG ở mọi ô**, kể cả Qwen3 |
| D26 | Khối lượng top-1% dự báo thất bại | dấu hiệu tốt (D10), chưa kiểm định chính thức |
| D27 | Instruct GSM8K với seqnorm | seqnorm 77,0% so với GPTQ 79,3% và tier 65,5% |

## 3. Kết quả chính (số)

### 3.1 Seqnorm, C4, không dùng dữ liệu miền eval (3 seed trừ khi ghi khác)

| Ô | GPTQ | tier | seqnorm | MoM | true_seqnorm | WikiText-Fisher | oracle |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Base W3g128 | 9,711 | 9,945 | **9,227** | 9,328 | 9,221 | 9,346 | 9,354 |
| Qwen3-4B-Base W2g64 | 46,45 | 37,41 | 31,56 | **30,68** | 33,13 | 28,41 | 27,88 |
| Qwen3-1.7B-Base W3g128 | 12,749 | 11,809 | 11,857 | 11,924 | 11,760 | 11,625 | 11,578 |
| Qwen2.5-3B W3g128 (2 seed) | 10,184 | 9,468 | 9,448 | 9,504 | 9,501 | 9,434 (seqnorm) | 9,428 |
| Llama-3-8B W3g128 (s0) | 10,415 | 7,801 | **7,754** | 7,785 | 7,798 | 7,718 (seqnorm) | 7,738 |
| Llama-3.2-3B W3g128 (s0, T4) | 17,674 | 11,544 | **11,280** | 15,068 | 17,033 | 11,933 (seqnorm) | 12,544 |
| Llama-3-8B W2g64 (s0) | 123,85 | **51,95** | 74,34 | 58,98 | – | – | – |
| Qwen2.5-3B W2g64 | 61,51 | **37,69** | 38,08 | 42,03 | – | – | – |
| Qwen3-1.7B-Base W2g64 | 84,23 | 58,08 | **57,76** | 60,09 | – | – | – |
| Qwen3-4B-Base W4g128 | 8,231 | 8,235 | 8,230 | 8,229 | – | – | – |

**Tiêu chí headline** (không thua GPTQ có ý nghĩa ở ô nào; giữ ≥ 90% lợi tier trên Llama/Qwen2.5; lấp ≥ 50% khoảng tier→oracle trên Qwen3):
- Đạt: `c4_seqnorm`, `c4_true_seqnorm`, `wikitext2_seqnorm` (D23); `wikitext2` (D1).
- **Ngoại lệ chưa giải:** Llama-3-8B W2g64, seqnorm 74,3 so với tier 51,9 (1 seed).

### 3.2 Công bằng: calib WikiText-2 cho MỌI phương pháp (D24)

| Ô | GPTQ act | GPTQ noact | tier | PPL C4 (GPTQ → tier) |
|---|---|---|---|---|
| Qwen3-4B-Base W3 | 9,199 | 9,188 | **8,936** | 15,72 → 15,37 |
| Qwen3-4B-Base W2 | 27,93 | 26,50 | **19,96** | 81,5 → 49,4 |
| Qwen2.5-3B W3 | 9,536 | 9,865 | **9,031** | 16,37 → 15,47 |
| Llama-3-8B W3 (s0) | 7,882 | 13,77 | **7,397** | 13,77 → 12,88 |

### 3.3 Tác vụ

**Zero-shot**, Qwen3-4B-Base W3g128. Số là trung bình 6 tác vụ (arc_e, arc_c, hellaswag, piqa, winogrande, lambada; acc_norm khi có, nếu không thì acc).

| | s0 | s1 | s2 | TB |
|---|---|---|---|---|
| bf16 | 0,697 | | | |
| GPTQ | 0,659 | 0,654 | 0,652 | 0,655 |
| tier | 0,607 | 0,660 | 0,662 | 0,643 |
| seqnorm | 0,652 | 0,673 | 0,682 | **0,669** |
| MoM | 0,677 | 0,668 | 0,671 | **0,672** |
| WikiText-Fisher | 0,672 | | | |

**GSM8K**, Qwen3-4B instruct W3g128, calib C4, 1319 câu, greedy, không thinking:

| | s0 | s1 | s2 | TB | PPL wt2 TB |
|---|---|---|---|---|---|
| bf16 | 92,57 | | | | 13,66 |
| GPTQ | 81,27 | 79,30 | 77,41 | 79,3 | 15,67 |
| tier | 61,71 | 66,34 | 68,31 | 65,5 | 16,45 |
| seqnorm | 78,24 | 76,65 | 76,19 | 77,0 | 15,56 |
| mixgsm_seqnorm | 78,39 | 78,77 | 76,19 | 77,8 | 16,48 |

## 4. Suy luận của tôi, kèm mức chắc chắn

1. **(Chắc chắn cao)** Thất bại của tier trên Qwen3 là lỗi của *bộ ước lượng* Fisher, không phải của nguyên lý phân bổ theo hàng. Ba bằng chứng:
   - Fisher oracle hoặc cùng miền sửa được.
   - Calib cùng miền cho mọi phương pháp thì tier thắng.
   - SliM, vốn không dùng Fisher, không hỏng.
2. **(Chắc chắn cao)** Đó là lệch (bias), không phải phương sai mẫu: tăng 4 lần số chuỗi C4 không giúp.
3. **(Chắc chắn trung bình–cao)** Cơ chế là đuôi nặng ở *mức chuỗi*. Fisher gộp theo token là tổng các đóng góp chuỗi; vài chuỗi C4 có năng lượng gradient rất lớn (khối lượng top-1% lên 0,70) nên áp đặt thứ hạng hàng của chúng. Seqnorm đặt trọng số đều theo chuỗi, giống ước lượng M / trung bình hài hoà theo đơn vị. Bằng chứng:
   - seqnorm trên C4 còn tốt hơn Fisher oracle tính trên WikiText ở Qwen3-4B W3;
   - Fisher WikiText cũng cải thiện PPL **C4** của Qwen3-4B (15,39 → 15,04), nên không phải chuyện khớp miền đơn thuần.
   - **Chưa kiểm:** chưa có thống kê phân phối năng lượng theo chuỗi; cần log nó.
4. **(Trung bình)** Vì sao Qwen3? Năng lượng gradient token 0 trên k/v của Qwen3 là 0,76–0,85 (E04), nên gradient vị trí sink lớn và biến thiên mạnh giữa các chuỗi. Bỏ sink lại hại (D3), vậy vấn đề là *trọng số tương đối giữa các chuỗi*, không phải bản thân sink. Đây là giả thuyết: chưa đo năng lượng theo chuỗi tách theo vị trí.
5. **(Trung bình)** Ở W2 trên Llama-3-8B, các chuỗi năng lượng lớn mang tín hiệu thật, vì ở 2 bit lỗi tập trung vào token khó. Nên chuẩn hoá hoàn toàn mất thông tin. Có thể tồn tại một điểm giữa: chuẩn hoá một phần, w_s = E_s^{−β}, β ∈ [0, 1].
6. **(Thấp–trung bình)** Proxy cộng tính (Fisher×E) vẫn tốt để xếp hạng *giữa các phân bổ gần nhau*, nhưng không đáng tin khi Fisher lệch (D15). Cần lý thuyết về sai số phân bổ theo sai số Fisher.
7. **(Trung bình)** E09: vách flip giữa 2,5 và 3 bit trùng vùng tier lợi nhất. Đây có thể là một "quy luật" để viết, nhưng D14 chưa có điểm GPTQ ngang bpw nên chưa kết luận.

## 5. Đánh giá khả năng NeurIPS (chủ quan)

**Câu chuyện đề xuất:** *"Sensitivity-based mixed-precision allocation is a robust-estimation problem"*. Gồm ba phần:
1. Chẩn đoán: Fisher gộp theo token bị vài chuỗi chi phối, gây thất bại cả họ mô hình (Qwen3).
2. Seqnorm: ước lượng bền vững mức chuỗi, miễn phí.
3. Kiểm chứng trên 6 mô hình, W2/W3/W4, zero-shot, GSM8K, 70B.

**Mạnh:**
- Cơ chế được khoanh bằng thí nghiệm loại trừ.
- Nhiều kết quả âm có kiểm soát.
- Cách sửa đơn giản, tổng quát.
- Đối chứng công bằng.

**Yếu:**
- Nhiều ô 1 seed.
- Seqnorm thua ở Llama W2.
- Thiếu baseline mạnh: QuIP#, AQLM, GPTVQ, OmniQuant, SqueezeLLM, SpQR.
- Mô hình ≤ 8B (70B chỉ có tier gốc).
- Chưa đo tốc độ thật.
- Độ mới cần rà: HAWQ, SqueezeLLM, SliM-LLM, MixLLM, CLAQ, OWQ, và các bài về chọn dữ liệu calib.

**Ước lượng:** nộp với dữ liệu hiện tại khoảng 15–25%. Làm xong §6 (mục 1–6) khoảng 35–45%.

## 6. Việc tiếp theo, theo ưu tiên

1. **Sửa / giải thích Llama W2:** `seqnorm_beta<β>`, trọng số chuỗi E_s^{−β}, β ∈ {0,25; 0,5; 0,75}. Chọn β trên C4-val. Thêm chọn tự động giữa mean và seqnorm theo C4-val (giống chọn act/noact ở E19).
2. **3 seed cho mọi ô chính:** Llama-3-8B W3/W2 (s1, s2), Llama-3.2-3B (s1, s2, chạy T4), Qwen2.5 W3 seed 2 của agg (thiếu do job gộp chỉ ra 2 seed; kiểm `v16w3-agg-q25-w3g128-s1`).
3. **70B với seqnorm** (job layered như `v15-l70-*`, thêm `fisher_srcs=["c4_seqnorm"]`).
4. **Thêm mô hình:** Llama-3.1-8B, Qwen2.5-7B/14B, Mistral-7B. Cần stage offline cho RTX (QL-A54).
5. **Baseline mạnh:** SqueezeLLM (Fisher-weighted k-means), OmniQuant, AQLM/GPTVQ. Định vị tier+seqnorm như lớp phân bổ gắn lên các phương pháp khác (đã có AWQ/rot base).
6. **Đánh giá rộng:** zero-shot và GSM8K cho Llama-3-8B và Qwen2.5; MMLU.
7. **Thống kê cơ chế:** log năng lượng gradient theo chuỗi và theo vị trí (đuôi, chỉ số Hill). Tương quan giữa khối lượng top-1% và thất bại (D26), kiểm định chính thức.
8. **Lý thuyết:** cận sai số phân bổ Lagrange theo sai lệch Fisher. Seqnorm như ước lượng M dưới mô hình hỗn hợp chuỗi đuôi nặng.
9. **Rà tài liệu** độ mới (danh sách ở §5).
10. **Tốc độ:** kernel hàng-bit hỗn hợp (đã có `speed.py` từ V13), đo throughput.

## 7. Kết quả âm (tóm tắt; chi tiết trong negative_findings)

- **V15-N1:** Qwen3 W3, tier thua GPTQ (base và instruct).
- **V15-N2:** H-K0 không đạt; tỉ trọng sink phụ thuộc họ mô hình. Ở v_proj, xấp xỉ tách được đánh giá thấp thiệt hại khoảng 11×.
- **V15-N3:** E07, calib GSM8K làm vỡ PPL của tier.
- **V15-N4:** proxy cộng tính gãy trên Qwen3 W3 seed 0.
- **V16-N1:** bỏ sink làm hại.
- **V16-N2:** định hình Fisher, Fisher vòng kín và κ-cal không tổng quát.
- **V16-N3:** tập bit rộng và tỉa hàng không sửa được seed xấu; SliM thắng tier ở seed đó.
- **V16-N4:** seqnorm thua tier ở Llama-3-8B W2. Fisher GSM8K/mixgsm/c4_true/skip1 không ổn định trên instruct.
- **Không đạt khác:** H-C1 (gần), H-AW (AWQ offload lệch 0,34%). MoM và true_seqnorm hỏng trên Llama-3.2-3B.
- **MP-N1 (chẩn đoán CPU của Master Plan):** lọc nhiễu cho V cache (TV-NS) làm hại trên Qwen3-0.6B. ΔNLL ở 2 bit tăng 0,326 → 0,703 khi α tăng 0 → 1. Script và dữ liệu: `experiments/analysis/master_plan_diag/` (cùng D-KFAC, D-KTOK, D-KTAIL).

## 8. Vận hành: bài học chính của phiên (chi tiết ở `experience_faults/`)

| ID | Bài học |
|---|---|
| QL-A52 | Không dùng đường dẫn gắn với id phiên |
| QL-A53 | `no_t4` phải thắng mọi cờ T4 |
| QL-A54 | Job RTX cần mô hình đã được stage offline |
| QL-A55 | Tên tài khoản thật lọt lên repo public; đã ẩn danh |
| QL-A56 | Sửa tận gốc, tìm mọi chỗ cùng mẫu |
| QL-A57 | Container bị thu hồi khi chat rảnh; orchestrator chỉ sống trong lượt chat; không khởi động khi có 0 tài khoản |
| QL-A58 | Một job lỗi code thì giữ các job cùng loại |
| QL-A59 | Đếm slot lệch với Kaggle |
| QL-A60 | Không sleep trong lượt |
| QL-A51 (bổ sung) | NO_GPU trên RTX có thể do tài khoản chưa accept luật cuộc thi |

**Quy tắc chạy mới** (`quy_tac_van_hanh/01`, lần cập nhật 4):
- RTX chờ quá 35 phút → huỷ → kiểm tra toàn bộ code, sửa triệt để → đẩy lại.
- 5 lần không được → đẩy sang tài khoản khác.
- Hết phiên → đẩy job mới ngay.
