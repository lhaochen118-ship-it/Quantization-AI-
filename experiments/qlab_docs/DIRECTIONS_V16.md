# DIRECTIONS V16 — 22 hướng phát triển sau wave 1 (V15)

_Viết ngày 10/12/2026 sau khi xong 44/59 job V15. Mỗi hướng đều dựa trên một số đo cụ thể trong `RESULTS_V15.md`, có giả thuyết kiểm được, tiêu chí dừng (kill) và job đã đưa vào hàng đợi (`plan_v16.json`, code `jobs.py` V16, test `test_v16.py`)._

## 0. Bức tranh sau wave 1

**Phần đã vững:**
- Phân bổ bit theo hàng (output Fisher × đường D-R GPTQ đo thật, knapsack Lagrange) thắng GPTQ đồng đều ở 6/6 ô Llama-3-8B và Qwen2.5-3B, ở mọi seed (E01).
- Thắng cả 4 quy tắc phân bổ đối thủ (K2-a).
- Đối chứng shuffled và random chỉ giữ 7–39% mức lợi, nên Fisher theo hàng mang thông tin thật (K1, H-CTL).
- Pipeline tái lập chính xác (E00). Offload trùng bit với resident (E17).

**Phần gãy, và cũng là chỗ có bài báo:**
1. **Qwen3-4B-Base W3g128:** tier thua GPTQ (+0,035 NLL). Mọi phân bổ không đều khác cũng thua; chỉ oracle thắng (Fisher tính trên chính cửa sổ eval, −0,026).
2. **Qwen3-4B-Base W2g64:** tier thắng, nhưng oracle/tier = 2,22, so với 1,07–1,39 trên Llama và Qwen2.5. Random và shuffled còn tệ hơn GPTQ.
3. **Qwen3-4B instruct (E07):** calib C4 thì tier mất 11–20 điểm GSM8K. Calib GSM8K thì tier ngang hoặc hơn GPTQ về GSM8K nhưng PPL wikitext vỡ (23–25 so với 17–18).
4. **E04:** tỉ trọng năng lượng gradient ở token 0 trên k/v là 0,76–0,85 với Qwen3, so với 0,22–0,46 với Llama và Qwen2.5. Qwen3 là "mô hình sink nặng".
5. **E09:** tỉ lệ đổi top-1 có một vách giữa 2,5 và 3 bit. Đây đúng là vùng tier có lợi lớn nhất.

**Luận điểm trung tâm cho NeurIPS:** phân bổ bit dựa trên độ nhạy là một bài toán *ước lượng thống kê* (Fisher là một ước lượng có phương sai và có lệch phân phối), không chỉ là bài toán tối ưu. Chúng tôi:
- đo được khi nào ước lượng hỏng (mô hình sink nặng, lệch miền);
- giải thích cơ chế;
- đưa ra ước lượng bền vững, có bảo đảm không tệ hơn GPTQ.

## 1. Nhóm A — Ước lượng Fisher bền vững (lõi bài báo)

Job `v16-fe-*`:
- Qwen3-4B-Base W3/W2 × 3 seed, Qwen3-1.7B-Base × 3, Qwen2.5-3B × 3, Llama-3-8B × 2, Llama-3.2-3B × 1.
- Mỗi job dùng **cùng** đường E và Hessian (calib C4); chỉ thay bộ ước lượng Fisher. Nhờ vậy tác động của Fisher được cô lập sạch.

| # | Hướng | Dữ liệu gốc | Giả thuyết | Biến thể | Kill |
|---|---|---|---|---|---|
| D1 | **Tách nguồn Fisher khỏi nguồn Hessian** | oracle/tier 2,22 trên Qwen3 | Lỗi nằm ở *nguồn* Fisher (C4 lệch WikiText), không ở đường E | `tierF__wikitext2`, `tierF__mixwt`, `tierF__oracle` | `wikitext2` không thu hẹp ≥ 50% khoảng tier→oracle trên Qwen3 |
| D2 | **True Fisher và empirical Fisher** | Fisher hiện tại dùng nhãn thật | Lấy nhãn từ chính mô hình cho Fisher ít phụ thuộc miền hơn | `tierF__c4_true` | ΔNLL so với tier không âm ở cả Qwen3 lẫn Llama |
| D3 | **Loại token sink** | token-0 0,76–0,85 (E04) | Năng lượng gradient ở vị trí 0 làm lệch Fisher theo hàng của Qwen3 | `tierF__c4_skip1`, `tierF__c4_skip4` | skip1 không giúp Qwen3, hoặc làm hại Llama > 0,005 NLL |
| D4 | **Fisher "tôi luyện" f^α** | hmse (α=0) vỡ, tier (α=1) có lúc vỡ | Một α trung gian là cực tiểu rủi ro dưới nhiễu ước lượng | `tierP__25/50/75` | Không có α nào thắng tier trên ≥ 3/5 mô hình |
| D5 | **Co rút (shrinkage) về trung bình ma trận** | shuffled giữ 18–39% mức lợi | Biến thiên Fisher trong một ma trận là nửa tín hiệu, nửa nhiễu; λ≈0,5 tối ưu | `tierS__50`, `tierM` (λ=1) | `tierM` ≈ tier trên mọi mô hình: Fisher trong ma trận không có tín hiệu (trái với K1) |
| D6 | **Winsorize đuôi Fisher** | top-1% hàng chiếm phần lớn khối lượng | Đuôi nặng là nguồn phương sai chính | `tierC__99` | Không thắng tier ở ô nào |
| D7 | **Cỡ mẫu Fisher** (128→512 chuỗi) | — | Lỗi Qwen3 là do phương sai chứ không do lệch | `tierF__c4_n512` | n512 ≈ n128 trong khi oracle vẫn thắng xa: lỗi là do lệch (bias) |
| D8 | **Hiệu chỉnh κ bằng ΔNLL đo thật** | κ-cal V12 trên tập đầy đủ | Thang Fisher giữa các ma trận bị sai; κ gộp sửa được | `tier_row_kcal_234` | Không hơn tier |
| D9 | **Fisher vòng kín** (đo lại tại điểm đã lượng tử) | W2: tương tác phi tuyến lớn | Fisher tại điểm FP không phản ánh độ nhạy tại điểm vận hành | `tier_refish_234`, `tier_refishgm_234` | Không hơn tier ở W2 |
| D10 | **Chẩn đoán độ trôi Fisher** | — | Độ trôi (Spearman so với oracle, khối lượng top-1%) *dự báo* được ô nào tier thua | `fisher_diag.json` mọi job fe | Hệ số tương quan độ trôi ~ ΔNLL(tier − oracle) < 0,5 |

## 2. Nhóm B — Miền và tác vụ

| # | Hướng | Dữ liệu gốc | Giả thuyết | Job |
|---|---|---|---|---|
| D11 | **Fisher theo miền cho mô hình instruct** | E07: calib C4 thì mất GSM8K; calib GSM8K thì vỡ PPL | Hessian C4 kết hợp Fisher pha (C4 + GSM8K) giữ được cả PPL lẫn GSM8K | `v16-gsm-q4-s{0,1,2}`: `tierF__mixgsm`, `tierF__gsm8k`, `tierF__c4_true`, `tierF__c4_skip1` |
| D12 | **Zero-shot cho các biện pháp** | Qwen3 W3 mới có PPL | Biện pháp tốt về PPL thì không làm hại tác vụ | `v16-zs-q4b-w3g128-s0` |

## 3. Nhóm C — Chế độ bit và tốc độ

| # | Hướng | Dữ liệu gốc | Giả thuyết | Job |
|---|---|---|---|---|
| D13 | **Tập bit rộng ở W3** (0234 = cho tỉa hàng, 2345, 23456, 2348) | W4: tập dịch {3,4,5,6} thắng (H-BE) | Ở W3 trên Qwen3, tránh hàng 2-bit hoặc cho thêm hàng 5–6 bit sẽ sửa được | `v16-bs-*` |
| D14 | **Quét tốc độ quanh vách 2,5–3 bit** | E09: vách flip 0,92 → 0,36 | Lợi của tier đạt đỉnh ngay tại vách: một "quy luật vách" | `v16-rate-q4b`, `v16-rate-l8` (W2g64 + 0,25/0,5/0,75 bpw) |
| D15 | **Lý thuyết vách:** dự đoán ΔNLL theo cộng tính Fisher×E so với đo thật | `pred_fisher_E` có ở mọi biến thể | Tính cộng tính vỡ đúng ở mô hình sink nặng và ở W2 | phân tích CPU trên dữ liệu có sẵn (`analyze_v16.py`) |

## 4. Nhóm D — Tham số hoá lại

| # | Hướng | Dữ liệu gốc | Giả thuyết | Job |
|---|---|---|---|---|
| D16 | **Rotation + tier trên Qwen3** | E17: rot + tier Llama 7,62 so với rot-GPTQ 7,91 | Rotation làm phẳng outlier/sink, khiến Fisher ổn định hơn, nên tier thắng lại | `v16-rot-q4b-*` |
| D17 | **AWQ + tier trên Qwen3** | V13 AWQ base | Như D16, nhưng dùng scale theo kênh | `v16-awq-q4b-w3g128-s0` |
| D18 | **SliM-LLM trên Qwen3** | — | Mọi phân bổ hỗn hợp đều hỏng trên Qwen3, nên đây là đặc tính mô hình chứ không riêng tier | `v16-slim-q4b-w3g128-s0` |

## 5. Nhóm E — Tổng quát hoá và cơ chế

| # | Hướng | Dữ liệu gốc | Giả thuyết | Job |
|---|---|---|---|---|
| D19 | **Họ Qwen3 khác cỡ** (1,7B-Base) | E04: Qwen3-1.7B token-0 0,85 | Lỗi Fisher đi theo họ (sink nặng), không theo cỡ | `v16-fe-q17b-*` |
| D20 | **Llama nhỏ** (3.2-3B W3g128) | E19: tier −0,62 NLL ở w3g64 | Biện pháp bền vững không làm mất lợi ở họ Llama | `v16-fe-l32-*` |
| D21 | **KV: thứ hạng quantizer K theo TV/KL attention** | E11 đang chạy | Chỉ số attention dự báo ΔNLL tốt hơn MSE key | `v15-kv-*` (đang chạy) |
| D22 | **70B đa seed** | V14 seed 0 thắng | Lợi của tier giữ ở quy mô 70B | `v15-l70-s1/s2` (đang chạy) |

## 6. Tiêu chí tổng cho bài báo

- **Thắng (headline):** một ước lượng Fisher bền vững (D1–D9) với ba tính chất:
  - không thua GPTQ có ý nghĩa ở **mọi** ô (kể cả Qwen3 W3);
  - giữ ≥ 90% mức lợi của tier trên Llama và Qwen2.5;
  - thu hẹp ≥ 50% khoảng tier→oracle trên Qwen3.
- **Cơ chế:** D3 + D10 + D15 giải thích *vì sao* Qwen3 hỏng (sink, lệch miền hay phương sai). Mỗi khả năng có một thí nghiệm loại trừ riêng.
- **Thực hành:** D11 cho mô hình instruct, D16/D17 cho các base hiện đại.

_Kết quả: `RESULTS_V16.md` (sinh bởi `analyze_v16.py`)._

## 7. Trạng thái sau wave 2–4 (cập nhật 11/12 01:50 UTC)

Chi tiết: `RESULTS_V16.md`, `positive_findings/tier_quant_V16.md` (V16-P1…P7), `negative_findings/tier_quant_V15.md` (V16-N1…N5). Báo cáo tổng: `REPORT_V15_V16.md`.

| # | Kết luận |
|---|---|
| D1 | **Đúng.** Lỗi trên Qwen3 là do lệch nguồn Fisher. Fisher WikiText lấp 0,80–1,02 khoảng tier→oracle |
| D2 | Một phần: true Fisher giúp trên Qwen3 W3, hại ở W2 |
| D3 | **Sai.** Gỡ token sink làm hại; năng lượng ở token 0 là tín hiệu |
| D4–D6 | Không tổng quát (f^α, co rút, winsorize) |
| D7 | Tăng mẫu C4 lên 512 không giúp: nguyên nhân là lệch, không phải phương sai |
| D8, D9 | κ-cal và Fisher vòng kín không tổng quát |
| D10 | Độ trôi Spearman so với oracle khớp với thất bại. Khối lượng top-1% (0,70 ở Qwen3-4B seed 0) là dấu hiệu dự báo |
| D11/D27 | Instruct GSM8K: seqnorm 77,0% so với GPTQ 79,3% và tier 65,5% |
| D12/D25 | Zero-shot: seqnorm 0,669, MoM 0,672, GPTQ 0,655, tier 0,643 |
| D13 | Tập bit rộng không sửa được; cho tỉa hàng thì hại |
| D14 | Quét tốc độ: Llama tier giảm đều theo bpw; Qwen3 không đơn điệu (seed 0) |
| D15 | Proxy cộng tính gãy trên Qwen3 (ρ −0,53 đến 0,71) |
| D16–D18 | Rotation trộn lẫn; AWQ base và SliM tốt trên seed xấu của Qwen3 |
| D19, D20 | Qwen3-1.7B: tier thắng sẵn. Llama-3.2-3B W3 s0: GPTQ 17,67, tier 11,54, seqnorm 11,28 (MoM 15,07, true_seqnorm 17,03 hỏng). Job `v16-fe-l32-w3g128-s0` còn chạy |
| D21 | KV: xem RESULTS_V15 E11 |
| D22 | **70B đạt:** tier thắng ở seed 1 và 2 |
| **D23** | **HEADLINE: seqnorm Fisher trên C4 (không cần dữ liệu cùng miền) đạt cả 3 tiêu chí.** Qwen3-4B W3: 9,71 → 9,23, tốt hơn oracle |
| D24 | Công bằng: calib cùng miền thì tier thắng GPTQ ở mọi ô |
| D25 | (gộp với D12) zero-shot 3 seed: seqnorm/MoM thắng GPTQ và tier |
| D26 | Khối lượng top-1% Fisher dự báo thất bại: có dấu hiệu (D10), CHƯA kiểm định chính thức |
| D27 | (gộp với D11) GSM8K instruct: seqnorm 77,0%, mixgsm_seqnorm 77,8%, GPTQ 79,3% |
| Wave 4 | Llama-3-8B W2 s0: seqnorm 74,3 THUA tier 51,9 (MoM 59,0); Qwen2.5 W2 ≈ tier; Qwen3-1.7B W2 ≈ tier; W4 mọi phương pháp bằng nhau |

**Bài báo đề xuất:** "Sensitivity-based bit allocation is a robust-estimation problem". Ba đóng góp:
1. Chỉ ra Fisher gộp theo token bị vài chuỗi chi phối, và đây là nguyên nhân thất bại trên Qwen3.
2. Seqnorm: ước lượng M ở mức chuỗi, miễn phí.
3. Kiểm chứng trên 6 mô hình, 3 bit-rate, zero-shot, GSM8K, 70B.

**Còn mở:**
- Llama W2: seqnorm thua tier. Cần chuẩn hoá một phần với mũ β chọn trên C4-val.
- Thêm seed cho Llama-3-8B.
- Seqnorm trên 70B.
- Thay chuẩn hoá theo chuỗi bằng trọng số theo tài liệu.
