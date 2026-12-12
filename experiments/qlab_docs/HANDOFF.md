# HANDOFF — Quantization-AI, vòng thực nghiệm V10 → V14 (07–10/12/2026)

> **Mới nhất (V15–V16, 11/12/2026):** xem `HANDOFF_V16.md` và `REPORT_V15_V16.md` (seqnorm Fisher — hướng hiện tại).

Tài liệu chuyển giao đầy đủ cho người, hoặc phiên, làm tiếp. Nội dung gồm:
- bối cảnh và phương pháp;
- mọi giả thuyết đã đăng ký và kết quả của chúng;
- phát hiện dương, âm, null;
- các phân tích chẩn đoán;
- suy luận của tôi, kèm mức độ chắc chắn;
- hướng phát triển;
- rủi ro khi viết bài;
- cách chạy lại;
- toàn bộ bài học hạ tầng.

**Nguyên tắc đọc số:**
- ΔNLL = phương pháp mới − tham chiếu. Đơn vị là nats, tính trung bình theo cửa sổ 2048 token của WikiText2-test. **Âm nghĩa là phương pháp mới tốt hơn.**
- Mọi so sánh ở **cùng số byte thực** theo sổ byte (byte ledger). Sổ tính scale, zero, `g_idx` act-order, 16 bit/hàng cho hoán vị và 4 bit/hàng cho tier id.
- Kiểm định: bootstrap ghép cặp trên các cửa sổ (10k lần), Holm trong mỗi họ giả thuyết. Khi có nhiều seed, các cửa sổ được lấy mẫu lại chung giữa các seed (A33).
- Calibration: C4, 128 × 2048 token, seed bằng seed của job. Đánh giá: WikiText2-test và C4-val ở độ dài 2048.

## 0. Bản đồ tài liệu

| Muốn biết | Đọc |
|---|---|
| Bối cảnh, lộ trình 12 bước, khảo sát, ý tưởng ban đầu | `README.md`, `integration/INTEGRATED_MASTER_PLAN.md`, `docs/01_survey.md`, `docs/02_topic_selection.md`, `docs/03_deep_dives/`, `docs/07_idea_bank.md`, `state/` |
| Protocol đã khóa (giả thuyết, luật quyết định) | `experiments/qlab_docs/PROTOCOL_V11.md` … `PROTOCOL_V14.md`; V10: `RUN_PLAN_V10.md` |
| Kết quả (do script sinh ra) | `RESULTS_V10.md` (+ `RESULTS_V10_INTERPRETATION.md`), `RESULTS_V11.md`, `RESULTS_V12.md`, `RESULTS_V13.md`, `RESULTS_V14.md`, `results_v14.json` |
| Chẩn đoán | `analysis/SMOL_DIAGNOSIS.md`, `analysis/V11_AUDIT.md`, `analysis/ZS_CHECK.md`, `analysis/THEORY_V14_EXPLORATORY.md`, `KV_SD_MECHANISM.md` |
| Kế hoạch V14 (lý do của từng quyết định tối ưu thời gian) | `PLAN_V14.md` (rev. 3) |
| Lỗi và bài học (A1–A48, B1–B13, C1–C4) | `experience_faults/`, `experience_good/` ở gốc repo (ID `QL-A*`, `QL-B*`, checklist `QL-CHK-*`); bảng chuyển ID ở `LESSONS_LEARNED.md` |
| Dữ liệu thô | `experiments/results/<job id>/` (khoảng 280 job) |

---

## 1. Phương pháp

### 1.1 `tier_row_fisher` / `tier_row_fisher_234`: phân bổ bit theo hàng bằng Fisher đầu ra

1. **Fisher đầu ra theo hàng:** f_r = E_x ‖∂L/∂y_r‖², với y_r là đầu ra của hàng r trong một ma trận Linear. Tính bằng backward trên 128 mẫu calibration.
   - Fisher tất định (`fisher_det`, từ V13): tích lũy fp32, cho kết quả trùng từng bit giữa các lần chạy.
   - Không tất định gây hỗn loạn: A35 cho thấy Fisher dao động 2% làm 0,01–0,03% số hàng đổi số bit, và PPL của Llama-3.2-3B nhảy từ 12,6 lên 14,6.
2. **Đường cong D-R theo hàng** (pass 1): E_r(b) là sai số đầu ra của hàng r khi lượng tử ở b bit (GPTQ act-order, nhóm g128), đo trên đầu vào thật của lớp.
3. **Bộ phân bổ:** min Σ_r f_r E_r(b_r) với ràng buộc Σ chi phí ≤ ngân sách byte của cấu hình đều (uniform) cùng ô. Giải bằng Lagrangian/waterfilling rời rạc.
   - T2: lời giải chỉ cách cận đối ngẫu tối đa 1,9 phần triệu, tức tối ưu cho chính mục tiêu proxy.
4. **Lượng tử thật:** mỗi hàng lượng tử ở số bit được gán (`_234` nghĩa là tập {2, 3, 4}), các hàng được nhóm theo tier, GPTQ chạy tuần tự theo lớp.
   - Biến thể `_rtnq` dùng lượng tử RTN có zero-point (kiểu AWQ).
   - Biến thể `tier_row_fisher` (không có `_234`) cho phép tier 0, tức bỏ hẳn hàng. Đây là phương án dự phòng khi ngân sách quá thấp.
5. **Sổ byte:** ma trận có hàng trộn nhiều mức bit tốn thêm 16 bit/hàng cho hoán vị và 4 bit/hàng cho tier id.
   - Baseline GPTQ act-order bị tính `g_idx`, 32 bit/cột. Khi baseline tốt nhất là no-act, phần này hơi bất lợi cho baseline, khoảng ≤ 0,01 bpw (V11_AUDIT).
   - Mọi job assert bpw(tier) ≤ ngân sách.

### 1.2 `tier_slim` (V14): phân bổ 2-D, theo hàng × theo nhóm cột

- SliM-LLM gán bit theo nhóm cột dựa trên độ nổi bật của kích hoạt (SBA, salience-weighted calibration). tier gán theo hàng.
- `tier_slim` chạy SliM trong mỗi tier hàng: mẫu bit cột của SliM được giữ, mỗi tier dịch các mức bit đó lên hoặc xuống. Sổ byte dùng chung (`BudgetTracker`, 20 bit/hàng cho ma trận trộn).
- Có tìm kiếm nhanh mẫu SliM (`slim_sequential_fast`), được gate S10 kiểm tra trùng khớp với bản tham chiếu trong mọi job.
- `tg` là kích thước nhóm của tier (64 hoặc 128).

### 1.3 Hạ tầng tính toán

- **Offload engine (V14)** cho mô hình lớn hơn GPU:
  - n lớp đầu nằm trên GPU; các lớp còn lại nằm trong RAM host đã ghim (pinned), được đưa lên GPU qua hook, kèm prefetch trên stream phụ.
  - `resident(layer)` dùng cho các bước theo lớp.
  - Fisher dùng checkpointing theo lớp.
  - Kết quả trùng từng bit với chạy toàn bộ trên GPU (gate trên Qwen2.5-3B).
- **Nạp mô hình theo lớp** (`load_model_layered`): mỗi lớp một file safetensors, kiểm sha256, đọc tuần tự nhiều luồng; khoảng 1,1 GB/s từ gcsfuse.
- **Kernel Triton** (`speed.py`): GEMV/GEMM bit trộn.
  - V13 có kernel fused.
  - V14 có `qgemm_tier` / `qgemm_tier_lohi`: mặt phẳng 2 bit giữ thứ tự hàng gốc; các mặt phẳng bit cao được cộng thêm ở một bước riêng.

---

## 2. Toàn bộ giả thuyết đã đăng ký và kết quả

| Phiên bản | Giả thuyết (khóa trước khi chạy) | Kết quả | Số chính |
|---|---|---|---|
| V10 | tier thắng best-GPTQ {act, noact} cùng byte (3 mô hình × 7 ô) | Qwen3-1.7B thắng 7/7; Qwen3-4B 5 thắng, 2 hòa; **SmolLM2 3 thắng, 2 thua, 1 hòa, 1 sụp** | W2g64: −0,37 / −0,23 / **+0,51** |
| V10 FORQ | Chọn calibration theo Fisher-output tốt hơn chọn ngẫu nhiên, margin hay on-policy | **NULL** (mọi p ≥ 0,14) | Calibration cùng miền GSM8K: 0,265 → 0,72 |
| V10 KV | Sigma-delta (noise shaping) cho KV tốt hơn per-token / per-channel | **Âm**: K sụp (PPL 10⁴); V không thắng | K per-channel tốt nhất |
| V10 CNRG | Tương tác giữa các block là cộng tính | Một phần: R² 0,87–0,89 cộng tính; 0,99 khi thêm tương tác cặp | Block cuối gấp 4× block đứng thứ hai |
| V11 C1 | Mỗi mô hình mới: ≥ 4/6 ô thắng có ý nghĩa, 0 thua | Qwen2.5-3B HOLDS; Phi-3.5 HOLDS; **Llama-3.2-3B không đạt (2/6)** | Phương sai giữa các seed lớn (A35) |
| V11 C2 | Trung vị ΔNLL gộp < 0 trên 18 ô xác nhận | **HOLDS** | 17/18 âm, sign test p = 1,5e-4 |
| V12 H8 | Llama-3-8B: ≥ 3/4 ô thắng | **Không đạt** (2 thắng; W4 hòa; W2g128 không khả thi với {2,3,4}, A34) | W2g64 123,9 → 75,2; W3g128 10,42 → 7,85 |
| V12 HZ | Zero-shot (6 tác vụ): tier ≥ GPTQ | **HOLDS** (7/8 ô thắng) | +1,0 đến +3,9 điểm; Phi-3.5 W3 −0,1 (n.s.) |
| V13 H-ORTH-AWQ | tier cộng thêm được trên AWQ (GPTQ trên nền AWQ) | **Không đạt** (5 thắng, 1 thua: Llama-2-13B W4 +0,003) | |
| V13 H-ORTH-ROT | … trên rotation | **HOLDS** (5/5) | Llama-3-8B W2g64 96,8 → 39,9 |
| V13 H-ORTH-RTN | … trên AWQ-RTN (`_rtnq`) | **HOLDS** (5/5); 13B W4 hòa | Llama-3-8B W2g64: AWQ-RTN 1,4e6 → 31,2 |
| V13 H-SLIM | tier không kém SliM-LLM | **Không đạt** (thua Qwen2.5-3B W2g64 +0,32) | Thắng 4 ô còn lại |
| V13 H-13B | Llama-2-13B tier thắng | **HOLDS** (2/2) | |
| V13 H-DET | Fisher tất định | **HOLDS** (34/34 trùng từng bit) | |
| V13 VAL | Tái lập số Llama-3-8B đã công bố | Đạt | |
| V14 H-70B | Llama-3-70B W3g128, 4 cặp: ≥ 3 thắng, 0 thua | **HOLDS: thắng 4/4** (cặp AWQ-RTN −0,035; trên C4 ngược chiều, xem §5) | 5,276 → 4,560 (−0,146) |
| V14 H-70B-ZS | Zero-shot 70B không kém hơn | **HOLDS**: +2,70 điểm [+2,13; +3,28] | Thắng 6/6 tác vụ |
| V14 VAL-70B | bf16 ∈ [2,80; 2,95]; GPTQ ≤ 6,5; AWQ ≤ 6,0 | Đạt cả 3 | 2,856 / 5,276 / 4,786 |
| V14 H-2D | tier_slim thắng SliM (≥ 3/4 ô) | **HOLDS (4/4)** | 8B W2g64: 50,5 → 20,3 |
| V14 H-2D-b | tier_slim thắng tier đơn | 4/4 thắng; **W2g64 chưa cùng byte** (xem N9) | |
| V14 H-SEED8B | Llama-3-8B, 3 seed gộp | **HOLDS** | W2g64 −0,91; W3g128 −0,136 |
| V14 H-SPEED | Kernel ≤ 1,05 × uniform ở M = 1, RTX và L4 | **Lần đăng ký trước trượt ở W2g64 (1,216 / 1,241)**; đạt sau khi khóa (N10) | |
| V14 T1 | ΔL ≈ ½ Σ f_r E_r: ρ ≥ 0,8 và cross-row ≤ 0,2 | ρ đạt (0,90); **cross-row trượt (0,32)** | |
| V14 T2–T4 | (thăm dò trên dữ liệu cũ, kiểm tra ngoài mẫu trên V14) | T2 đạt; T3 proxy rời rạc ρ = 0,60; T4: sự phân tán của f còn nguyên sau AWQ và rotation | Chưa chạy trên job V14 |

---

## 3. Phát hiện DƯƠNG

1. **tier thắng GPTQ ở cùng byte trong dải 2–3 bit, trên nhiều họ mô hình.**
   - Các mô hình: Qwen3, Qwen2.5, Phi-3.5, Llama-3.2-3B, Llama-3-8B, Llama-2-13B, Llama-3-70B.
   - W3g128 Llama-3-8B: −0,136 (3 seed); W2g64: −0,91.
   - Ở 70B, W3g128: 5,28 → 4,56. Khoảng cách tới bf16 (2,86) thu hẹp khoảng 30%.
2. **Lợi thế lên được đến 70B mà không giảm;** tương đối còn tăng: ΔNLL −0,146 ở 70B so với −0,02 ở 13B W3.
3. **Lợi thế chuyển thành độ chính xác tác vụ:** V12 HZ thắng 7/8 ô; 70B: +2,7 điểm, thắng 6/6 tác vụ (ARC-c +4,7, ARC-e +4,7).
4. **Trực giao với rotation và với AWQ-RTN:**
   - Rotation thắng 5/5; AWQ-RTN 5/5; AWQ-GPTQ 5/6.
   - 70B trên nền rotation: 7,25 → 4,62. Trên nền AWQ-GPTQ: 5,30 → 4,72.
   - Cơ chế (T4): rotation không làm thay đổi sự phân tán của f_r, đúng như lý thuyết vì đó là phép tái tham số chính xác; AWQ làm nó tăng.
5. **Phân bổ 2-D (tier × SliM) vượt SliM-LLM ở cả 4 ô (3 seed):** Qwen2.5-3B W2g64 27,4 → 18,2; Llama-3-8B W2g64 50,5 → 20,3; W3g128 −0,09 đến −0,12.
   - Điều này đảo ngược thất bại H-SLIM của V13.
6. **Bộ phân bổ là tối ưu chứng minh được cho mục tiêu của nó** (T2): cách cận đối ngẫu ≤ 1,9e-6 trên 146 job.
7. **Proxy rời rạc dự đoán được mức lợi** (T3: ρ = 0,60, p = 5e-5, trên 43 job). Dạng đóng liên tục log(AM/GM) thì không (ρ = 0,07).
   - Kết luận: lợi ích được quyết định bởi phân bổ rời rạc có kẹp vào {2,3,4}, không chỉ bởi độ phân tán.
8. **T1: thứ hạng ΔL đo được khớp với ½ Σ f E** (ρ = 0,90, Llama-3-8B, RTN từng ma trận).
9. **Tái lập được số công bố** của Llama-3-8B (V13) và Llama-3-70B (V14). Bộ chấm zero-shot của mình trùng lm-eval 0.4.13 từng mẫu (0/150 sai khác mỗi tác vụ, ZS_CHECK).
10. **Kỹ thuật:**
    - Fisher tất định.
    - Offload engine trùng từng bit.
    - Chạy được 70B trên một GPU 96 GB và 188 GB RAM: mỗi job 1–4 giờ.
    - Kernel bit trộn ngang tốc độ uniform ở M = 1 (sau tối ưu): RTX 1,013 / 1,005; L4 1,043 / 1,000.
11. **Calibration cùng miền rất quan trọng** (V10 FORQ): GSM8K, Qwen3-1.7B W3, accuracy 0,265 → 0,72 khi calibration trên GSM8K thay vì C4. Ở 0,265, 54% câu trả lời bị cắt cụt.
12. **KV cache** (V10):
    - Key nhạy hơn value nhiều: 2 bit, lượng tử V chỉ làm ΔNLL tăng +0,01–0,02; lượng tử K làm tăng +0,10 (per-channel) đến +0,56 (per-token).
    - K per-channel kiểu KIVI là tốt nhất; DCT theo khối và top-k kém hơn.
    - Sai số K tăng theo vị trí trong ngữ cảnh: per-token 2 bit tăng từ 0,34 lên 1,22 nats giữa đoạn [0, 512) và [4k, 8k). V gần như phẳng.

## 4. Phát hiện ÂM / NULL / giới hạn

1. **SmolLM2-1.7B thua ở W2g64 (+0,51) và W3g64 (+0,008).** Đã chẩn đoán trong `analysis/SMOL_DIAGNOSIS.md`.
   - **Nguyên nhân:** bất đối xứng act-order. Pipeline tier bị cố định ở GPTQ act-order. Riêng trên SmolLM2, act-order làm hại end-to-end +0,5 đến +2,3 nats, nên baseline tốt nhất là bản no-act.
   - So trong cùng họ act-order, tier thắng mọi ô SmolLM2 với biên độ lớn (W2g64 −1,32).
   - Đã **bác bỏ**: phân tán Fisher hẹp (Gini 0,739 ≈ Qwen), outlier trong hàng, phân bổ bệnh lý, vài cửa sổ đuôi.
   - Bài học: proxy ở mức lớp còn dự đoán sai chiều tác động của act-order so với end-to-end.
2. **Không có lợi ở 4 bit.**
   - W4 hòa ở mọi mô hình; Llama-3-8B W4g128 +0,0005 (n.s.).
   - 13B AWQ-GPTQ W4 thua nhẹ (+0,003, có ý nghĩa). Đây là lý do H-ORTH-AWQ không đạt.
   - Nguyên nhân: E(b) giảm khoảng 4× mỗi bit nên ở 4 bit không còn gì để phân bổ lại, trong khi vẫn trả phụ phí sổ byte.
3. **W2g128 là chế độ sụp.**
   - Mọi phương pháp cho PPL hàng trăm đến hàng nghìn. {2,3,4} không khả thi về ngân sách (A34); chỉ phương án dự phòng có tier 0 chạy được.
   - Thắng ở đây vô nghĩa và không dùng làm claim. Llama-3-8B W2g128 với phương án dự phòng: −0,13, n.s.
4. **Trọng số MSE thay vì Fisher thì sụp** (`tier_row_mse` sụp ở mọi ô V10). Phân bổ theo lớp (`tier_layer_fisher`) kém phân bổ theo hàng.
5. **Llama-3.2-3B không đạt C1 (V11).** Phương sai giữa các seed lớn, do Fisher không tất định khiến phân bổ nhảy (A35). Fisher tất định từ V13 đã sửa nguồn nhiễu này.
6. **tier đơn thua SliM-LLM ở Qwen2.5-3B W2g64** (+0,32, V13). Trục nhóm cột quan trọng ở mô hình này. 2-D sửa được (P5).
7. **Phi-3.5 W3g128 zero-shot** không cải thiện (−0,1 điểm, n.s.) dù PPL thắng.
8. **FORQ null.** Lợi ích đến từ miền dữ liệu, không từ cách chọn mẫu. Không claim FORQ.
9. **H-2D-b ở W2g64 chưa cùng byte.** tier_slim dùng 2,32–2,34 bpw, tier đơn 2,29. Phần thắng (−0,73 / −1,27) một phần có thể do byte dư.
   - Dữ liệu liên quan có sẵn từ V13 deviation 1: **tier đơn chạy ở đúng số byte của SliM** (2,321 bpw).
     - Qwen2.5-3B W2g64: vẫn **thua SliM** (+0,16 với tg64, +0,25 với tg128; 3 seed, có ý nghĩa).
     - Llama-3-8B: thắng nhưng không có ý nghĩa (−0,08 và −0,12; p = 0,15).
   - Suy ra [Suy]: lượng byte dư khoảng 0,03 bpw **không đủ** để giải thích vì sao 2-D vượt SliM (Qwen 27,4 → 18,2). Trục cột là thành phần thực sự.
10. **H-SPEED đăng ký trước: trượt ở W2g64** (RTX 1,216; L4 1,241).
    - Chỉ đạt sau 2 vòng tối ưu sau khi khóa protocol:
      - không gian autotune mở rộng với BLOCK_K = 64, nhờ đó uniform cũng nhanh hơn khoảng 20%;
      - chọn cấu hình ở mức cả lớp, giống nhau cho mọi phương pháp;
      - mặt phẳng 2 bit giữ thứ tự hàng gốc, bỏ hoán vị đầu ra (chiếm 11% thời gian lớp).
    - L4 W3g128 chỉ dư khoảng 0,7%. M = 8/32, 13B/70B và E2E **chưa đo lại**.
    - Ở V13, kernel fused chậm hơn uniform 1,18–1,43 lần.
11. **T1 cross-row 0,32 > 0,2.** Xấp xỉ các hàng độc lập chỉ đúng về thứ hạng, không về độ lớn.
12. **Dạng đóng liên tục log(AM/GM) không dự đoán được mức lợi** (T3, ρ = 0,07).
13. **Sigma-delta KV:** trên K sụp. Cơ chế đã xác minh: đuôi dương của sai số score tăng 4–13×, vài key chiếm toàn bộ softmax mass. Giả thuyết sink token và mất mức zero đã bị bác bỏ. Trên V an toàn nhưng không thắng per-token.
14. **Nhóm tier 64 không khả thi ở W2g64** (phụ phí vượt ngân sách). Ô được quyết bằng tg128.
15. **Fisher 70B sau AWQ lệch nhiều trên các hàng q/k/gate.** Sai khác L1 tương đối trung vị 0,50, lớn nhất 11,2, trong khi rotation lệch 0. Kỳ vọng là gần bằng. **Chưa giải thích**: có thể do clipping AWQ thay đổi hàm, hoặc do lỗi đường offload + phát lại AWQ. Cần kiểm tra.
16. **GPTQ trên nền rotation ở 70B kém bất thường:** 7,25 so với 5,28 khi không rotation. Ở 8B và 13B, rotation giúp GPTQ. Chưa giải thích.

## 5. Cặp thứ 4 của H-70B (tier_rtnq vs awq_rtn trên nền AWQ): ĐÃ XONG

- Kết quả: `v14-l70-a2`, chạy bù sau lỗi A48.
- WikiText2: awq_rtn 4,786 → tier_rtnq **4,622**. ΔNLL −0,035 [−0,048; −0,020], p (Holm) 1,4e-6. Cùng byte: 3,1484 bpw.
- **H-70B: thắng 4/4, thua 0 → HOLDS.**
- **Lưu ý:** trên C4-val, cặp này **xấu hơn** (8,656 → 8,739). Đây là cặp duy nhất mà hai bộ đánh giá ngược chiều nhau.
  - Mức lợi trên nền AWQ-RTN cũng nhỏ nhất trong 4 cặp, nhất quán với N15 (Fisher sau AWQ lệch).
  - Phải báo cáo trung thực trong bài. Hướng 2 ở §7 (kiểm tra Fisher sau AWQ) càng trở nên quan trọng.
- Phân bổ bit theo khối lượng trọng số: 2 bit 12%, 3 bit 76%, 4 bit 12%. Số bit trung bình: v_proj 3,99, q_proj 2,31.

---

## 6. Suy luận của tôi: cơ chế và diễn giải

Mức độ chắc chắn ghi trong ngoặc. [Đo] = có số liệu trực tiếp; [Suy] = nhất quán với dữ liệu nhưng chưa kiểm định riêng; [Giả thuyết] = cần thí nghiệm.

1. **Cơ chế cốt lõi là độ nhạy đầu ra rất không đều giữa các hàng.**
   - ΔL ≈ ½ Σ_r f_r E_r. f_r có đuôi dày: sd của log f là 2,3–4,4 [Đo, T4]. Dồn bit cho hàng nhạy lợi hơn phụ phí 20 bit/hàng.
   - Bộ phân bổ tối ưu đúng mục tiêu này [Đo, T2]. Phần sai lệch còn lại nằm ở proxy, không ở thuật toán.
2. **Lợi thế giảm theo số bit.**
   - Vì E(b) ~ 4^(−b): ở 4 bit, tổng sai số nhỏ đến mức phân bổ lại không đáng phụ phí [Đo, N2].
   - Dự đoán [Giả thuyết]: lợi thế ở mức bpw giữa 3 và 4 (ví dụ 3,5) giảm đơn điệu. Ngưỡng hòa vốn khoảng 3,5–3,8 bpw.
3. **Proxy đúng thứ hạng nhưng sai độ lớn** [Đo, T1/T3].
   - Sai số tương quan giữa các hàng cùng head hoặc cùng lớp (cross-row 0,32), và lan qua các lớp sau. CNRG V10 cũng thấy tương tác dương có hệ thống, nghĩa là hỏng chồng hỏng.
   - Hệ quả [Suy]: mô hình Fisher theo khối (per-head) sẽ dự đoán tốt hơn. Có thể cho phân bổ tốt hơn ở 2 bit, nơi tương tác mạnh nhất.
4. **Trực giao với rotation và AWQ** [Đo T4 + Suy].
   - Rotation và AWQ thay đổi hình dạng E_r(b), tức phân phối trong hàng. tier thay đổi b_r.
   - Sự phân tán f mà tier khai thác vẫn còn sau hai phép biến đổi này, nên lợi ích cộng dồn.
5. **2-D mạnh ở 2 bit** [Suy].
   - Ma trận độ nhạy theo phần tử xấp xỉ tích ngoài: độ nhạy đầu ra theo hàng × độ nổi bật đầu vào theo cột. 1-D chỉ khai thác một trục.
   - Ở 2 bit cả hai trục đều phân tán mạnh. Qwen W2g64 cho thấy trục cột có thể còn quan trọng hơn trục hàng (N6).
6. **SmolLM2:** thất bại là do chọn baseline (best-of-2 act/no-act), không phải do phương pháp [Đo, SMOL_DIAGNOSIS].
   - **Đã có bằng chứng thăm dò** (V11 deviation 1, seed 0): `tier_noact` thắng best-GPTQ ở 6/6 ô SmolLM2 (W2g64 −0,43; W3g128 −0,09). Nhưng ở Llama-3.2-3B, no-act làm hỏng tier (+1,35 đến +2,38).
   - Vì vậy act/no-act phải được **chọn theo từng mô hình** (theo C4, như baseline), không được cố định [Đo].
7. **Biên độ lợi thế tăng theo kích thước mô hình ở W3** (−0,02 ở 13B, −0,136 ở 8B, −0,146 ở 70B; không đơn điệu theo kích thước, phụ thuộc họ mô hình) [Đo].
   - Llama-3 lượng tử khó hơn Llama-2, nên còn nhiều chỗ để cải thiện hơn. Tôi không claim có quy luật theo kích thước.
8. **Không tất định của Fisher là nguồn phương sai chính của tier ở Llama** [Đo, A35]. Llama rất nhạy với việc vài hàng đổi số bit.
   - Hàm ý [Suy]: tồn tại vài hàng "then chốt". Một ràng buộc bảo vệ (tối thiểu 3 bit cho top-k hàng theo f) có thể làm phương pháp bền hơn.
9. **Calibration:** miền dữ liệu chi phối f_r và E_r nhiều hơn mọi cách chọn mẫu trong cùng miền [Đo, FORQ null + GSM8K].
10. **KV:** lỗi của K bị khuếch đại phi tuyến qua softmax. Đuôi dương của sai số score, chứ không phải phương sai, mới quyết định mức hỏng [Đo, KV_SD_MECHANISM].
    - Mọi phân tích dựa trên MSE hay phương sai đều bỏ sót chế độ hỏng này.
11. **GPTQ + rotation ở 70B kém** [Giả thuyết]: rotation ngẫu nhiên không tối ưu cho act-order + g128 ở chiều 8192/28672, hoặc tương tác với `percdamp`. Thử Hadamard có cấu trúc, hoặc tắt act-order với rotation.

## 7. Hướng phát triển

**A. Để hoàn thiện bài (rẻ, tác động cao):**
1. **H-2D-b cùng byte ở W2g64:** tier đơn ở ngân sách của SliM, hoặc tier_slim ở ngân sách của tier. Tái dùng đường cong D-R đã lưu; khoảng 6 job nhỏ.
2. **Làm rõ N15** (Fisher 70B sau AWQ): so f trên các hàng q/k/gate giữa L70-A và L70-G. Nếu do clipping thì chấp nhận; nếu là lỗi thì sửa và chạy lại L70-A.
3. **Bench tốc độ đầy đủ với kernel mới:** M ∈ {1, 8, 32}; 8B/13B/70B; tokens/s E2E. Báo cáo cả hai lần đo trước và sau khi khóa protocol.
4. **T3/T4 ngoài mẫu** trên các job V14 (`theory_v14.py`). Đã đăng ký trước.
5. **Biến thể tier chọn act/no-act theo C4** (tương tự best-of-2 của baseline).
   - Bằng chứng thăm dò đã có ở §12.1. Cần đăng ký trước rồi xác nhận với 3 seed trên SmolLM2 và Llama-3.2-3B.
5b. **`tier_group = g`** (nhóm tier bằng nhóm lượng tử) cho lợi lớn ở W2 với Llama và Qwen, nhưng làm Phi-3.5 W2 sụp (§12.2).
   - Cần tìm hiểu vì sao trước khi dùng làm mặc định.
5c. **Các control mà V10 đã đề xuất nhưng chưa từng chạy:** random-tier, shuffled-Fisher, oracle allocation.
   - Đây là bằng chứng rẻ nhất cho câu "lợi ích đến từ Fisher, không từ việc có nhiều tier". Reviewer gần như chắc chắn sẽ hỏi.

**B. Mở rộng phương pháp (trung hạn):**
6. **Fisher theo khối (per-head):** đưa tương quan giữa các hàng vào bộ phân bổ (giảm cross-row).
7. **Gán tier theo block hàng liền kề (16–32 hàng):** bỏ 16 bit/hàng của hoán vị. Lợi về byte ở W3–W4, kernel đơn giản hơn.
8. **Ràng buộc bảo vệ hàng then chốt** để giảm phương sai giữa các seed.
9. **2-D và nhiều seed cho 70B;** thêm Qwen2.5-72B hoặc một mô hình MoE (GAP-09).
10. **Tiêu chí trước khi chạy:** từ proxy rời rạc (T3) dự đoán mức lợi trên CPU, rồi quyết định có dùng tier cho một mô hình hoặc ô hay không.
11. **Kết hợp lượng tử vector hoặc codebook** (QuIP#, AQLM) ở 2 bit: phân bổ kích thước codebook theo hàng bằng cùng tiêu chí.
12. **Định dạng phần cứng (MXFP4/NVFP4, GAP-01):** tier theo hàng với các mức là định dạng FP khác nhau.

**C. Hướng nghiên cứu khác:**
13. **KV cache:** ngân sách bit cho K tăng theo độ dài ngữ cảnh, kết hợp phân bổ theo head bằng Fisher. Cùng khung với tier; ý tưởng I-2 trong `docs/07_idea_bank.md`.
14. **Phân bổ giữa các lớp có tương tác** (CNRG): mô hình cặp cho các block đầu và cuối.
15. Các ý tưởng chưa thử trong `docs/07_idea_bank.md`:
    - I-1: token là bộ lặp số.
    - V-18: cái giá của scale tĩnh.
    - IV-17: độ nhạy từ trạng thái Adam, không cần dữ liệu.
    - III-10: lỗi tương quan giới hạn test-time scaling.

## 8. Rủi ro khi viết bài (câu người review có thể hỏi)

1. **H-SPEED:** lần đo đăng ký trước trượt; phải công khai các tối ưu sau khi khóa và việc baseline cũng được tinh chỉnh lại.
2. **Calibration C4, đánh giá WikiText2:** số tuyệt đối cao hơn các bảng dùng calibration WikiText2. So sánh nội bộ vẫn công bằng; VAL đã đối chiếu.
3. **Phụ phí sổ byte:** đã tính đủ. Cần trình bày rõ, kèm bất đối xứng nhỏ của `g_idx` (V11_AUDIT).
4. **Các giả thuyết đã khóa nhưng không đạt:** V12 H8, V11 C1 (Llama-3.2-3B), V13 H-ORTH-AWQ, V13 H-SLIM. Phải báo cáo đúng như đã khóa.
5. **70B chỉ có 1 seed.**
6. **Phản ví dụ:** SmolLM2 (đã có chẩn đoán), Phi-3.5 W3 zero-shot.
7. **Pooling nhiều seed:** V11 dùng DerSimonian–Laird, giả định các seed độc lập dù dùng chung cửa sổ đánh giá. Phân tích lại có tính tương quan vẫn giữ nguyên các kết luận (V11_AUDIT). V14 dùng bootstrap chung giữa các seed.
8a. **Thiếu control:** random-tier, shuffled-Fisher, oracle (xem 5c ở §7).
8b. **Deviation đã biết của V14** (ghi trong PROTOCOL_V14; phải nêu trong bài):
   - Zero-shot 70B dùng bộ chấm per-choice của V12.
   - 70B không import Fisher từ S12: mỗi job tự tính Fisher.
   - Batch của 70B khác mô hình nhỏ, nên chỉ so sánh trong nội bộ 70B.
   - Ngân sách token zero-shot sửa từ 262 144 xuống 65 536 trước khi có kết quả (A47).
   - Để trống 50 GB GPU.
   - H-SPEED tối ưu sau khi khóa.
8. **Tính mới:** WaterSIC (entropy-coded), SliM-LLM, các phân bổ hỗn hợp độ chính xác (HAWQ…). Điểm khác cần nhấn: Fisher **đầu ra** theo **hàng** + D-R đo thật + sổ byte đủ, cùng phân bổ 2-D.

---

## 9. Cách chạy lại

- **Code:** `experiments/qlab/`.
  - `qlab.py`: lõi (GPTQ/RTN/AWQ/rotation/SliM, Fisher, D-R, bộ phân bổ, offload, eval).
  - `jobs.py`: các loại job wq, forq, kv, cnrg, speed, gate_v14, multi.
  - `tier_slim.py`, `speed.py`.
  - `build_jobs.py`: ghép một script Kaggle.
  - `orchestrate.py`: bộ điều phối V10–V13.
- **Release:** `python3 experiments/qlab/release.py [dest]`.
  - Chạy toàn bộ test: `test_qlab`, jobs smoke, `test_tier_slim`, `test_offload`, `test_gate_v14`, `test_speed`, plan gate.
  - Sau đó mới ghi `release/` (gitignored) kèm `RELEASE_OK` và sha256. **Kernel chỉ được dựng từ `release/`.**
  - Khi cây làm việc có thay đổi dở dang của người khác, chạy release trong một git worktree sạch và truyền `dest`.
- **Plan và phân tích:**
  - `make_plan_v14.py` sinh `plan_v14.json` (13 phiên). `analyze_v14.py` sinh `RESULTS_V14.md` và `results_v14.json`. Test: `test_analyze_v14.py`.
  - Có `analyze_v11/12/13.py` tương ứng.
- **Kết quả:** `results/<job>/`, gồm:
  - `results.jsonl`;
  - `nll_<tag>.pt`: NLL từng cửa sổ, dùng cho bootstrap;
  - `zs_<tag>.pt`: đúng/sai từng mẫu zero-shot;
  - `provenance.json`: sha256 của calibration và eval, thiết bị, thời gian;
  - `alloc_*.pt`, `summary*.json`.
  - File `dr_curves*.pt` bị gitignore vì lớn (66–350 MB).
- **Kaggle:**
  - Dataset công khai `acc21/qlab-assets` (**không sửa**) và `acc21/qlab-shared-v14`.
  - V17 (12/12/2026): dump lớn ngoài git ở 2 dataset public `qlab-v17-fisher-seqz` (≈ 25 GB, `fisher_seqZ__*.pt`) và `qlab-v17-curves-fisher-alt` (≈ 20 GB, `dr_curves.pt` + `fisher_alt.pt` mọi job V17). Xem `HANDOFF_V17.md` §9.
  - Trọng số Llama và Qwen chỉ nằm trong kernel **private** của từng tài khoản: `qlab-m-llama3-70b-p0..p9`, `qlab-m-llama3-8b`, `qlab-m-qwen25-3b`, `qlab-zs-data`; tạo bằng `assets_kernel.py` và `reshard_kernel.py`.
- **Bảo mật:**
  - Token Kaggle và HF nằm ngoài repo; không bao giờ commit (`grep -r KGAT` phải rỗng).
  - Repo công khai: hook pre-commit ẩn danh tên tài khoản thành accNN.

## 10. Bài học hạ tầng (tóm tắt; chi tiết ở LESSONS)

**Kaggle:**
- **GPU tầng cao:** metadata cần `machine_shape` + `competition_sources`.
  - RTX PRO 6000 dùng `generalist-gaming-agent`; L4 dùng `gemma-4-developer-agent`.
  - Tài khoản phải chấp nhận luật cuộc thi trên web.
  - Sai tên shape thì Kaggle **âm thầm cấp T4 hoặc CPU** (A14, A16–A19). Luôn kiểm tra `nvidia-smi` trong log.
- **Giới hạn số phiên:** "Maximum batch CPU/GPU session count" nghĩa là tài khoản đang bận phiên khác (có thể của project khác), không phải bị chặn.
- **Mỗi phiên tốn khoảng 15 phút quota** dù chỉ chạy 2 phút. Hãy gom việc vào một phiên.
- **Gọi `kernels status` bị giới hạn theo IP** (B10). Trạng thái "không rõ" không bao giờ được kích hoạt hành động phá hủy.
- **`/kaggle/input` là gcsfuse:** đọc ngẫu nhiên rất chậm, đọc tuần tự nhiều luồng khoảng 1,1 GB/s. Việc nạp mô hình từng chiếm 38,5% GPU-giờ V13 (A40).

**Máy RTX PRO 6000 trên Kaggle:**
- 95 GB GPU; giới hạn bộ nhớ container khoảng 188 GB; 48 CPU.
- **File ghi vào `/tmp` bị tính vào bộ nhớ container** (A46).
- **Bộ nhớ ghim (pinned) không được trả lại** cho tới khi tiến trình kết thúc (A48).
- **Phiên bị tắt vì hết RAM không để lại traceback.** Log `memory.stat` (anon/file/shmem) ở mỗi ranh giới bước.

**70B:**
- Để trống 50 GB trên GPU; `expandable_segments`.
- Snapshot bằng file nguồn, cộng phát lại AWQ (không chép 141 GB).
- Đặc trưng AWQ để ở RAM không ghim; zero-shot dùng lô 65 536 token.
- Thời gian đo được:

  | Bước | Thời gian |
  |---|---|
  | Nạp mô hình | 2 phút |
  | AWQ | khoảng 100 phút |
  | Pass 1 | khoảng 30 phút |
  | Fisher (128 mẫu) | 13 phút |
  | GPTQ | khoảng 30 phút |
  | Đánh giá | khoảng 6 phút/biến thể |
  | Zero-shot | 33 phút |

**Quy trình:**
- Chạy thử phải dùng **đúng kích thước thật** cho mọi bước: batch đầy, snapshot toàn bộ lớp, mọi phương pháp theo lớp. 4 lỗi hết bộ nhớ ở 70B đều do chạy thử quá nhỏ (A42–A47).
- Tính trước bộ nhớ đỉnh của từng bước theo công thức (token × chiều × byte, tính cả bản tạm).
- Release trước khi đẩy job (B1); không đọc thẳng code đang sửa.
- Một job chạy quá 2× ước tính thì điều tra ngay; watcher phải bắt cả tần suất bất thường (B11).
- Khóa protocol trước khi có số. Sửa đổi sau khi khóa phải ghi là deviation. Không chọn biến thể trên tập test (A23).
- Trước khi khóa một ô, kiểm tra ngân sách có khả thi cho biến thể chính không (A34).
- Hook trong PyTorch mà trả về giá trị sẽ âm thầm thay đầu ra của module (A36).

**Khoa học** (LESSONS mục C):
- Kiểm định proxy trước khi dùng nó để phân bổ.
- Hiệu chỉnh nhiễu cần co về trung vị.
- Smoke không dùng để kết luận.
- Baseline phải đáng tin trước khi so.

## 11. Chi phí và tài nguyên

- **GPU-giờ V14:**

  | Mục | GPU-giờ |
  |---|---|
  | Các job kết quả | khoảng 32 |
  | Các lần 70B bị tắt vì hết bộ nhớ | khoảng 3 |
  | Hai vòng tối ưu kernel | khoảng 4,2 |
  | Chạy bù L70-A | khoảng 2,5 |

- **Thời gian lượng tử (V12):** tier ngang GPTQ, ví dụ 195 s so với 195 s ở 8B. Không tính pass D-R và Fisher, chiếm khoảng 1–2× thời gian GPTQ. Bộ nhớ đỉnh cao hơn khoảng 15–40%.
- **Quota còn lại** (10/12, trước khi chạy bù xong):
  - Hai tài khoản đang bận project khác: khoảng 26 giờ mỗi tài khoản.
  - Tài khoản dùng chạy bù: khoảng 2,9 giờ sau khi chạy bù.
  - Hai tài khoản 70B: khoảng 3,8 giờ mỗi tài khoản.
  - Năm tài khoản 0,25–0,9 giờ; còn lại 0. Quota được làm mới hàng tuần.

## 12. Kết quả thăm dò ngoài các giả thuyết đã khóa (dễ bị bỏ sót)

Tất cả là deviation hoặc thăm dò; không dùng làm claim chính nếu chưa xác nhận lại.

### 12.1 tier với act-order tắt (V11 deviation 1, seed 0; `RESULTS_V11.md`)

| Mô hình | tier_noact − best GPTQ | tier_act − GPTQ_act | Best GPTQ |
|---|---|---|---|
| SmolLM2 W2g32 / W2g64 / W3g128 | −0,68 / −0,43 / −0,09 | −2,68 / −1,32 / −0,67 | noact |
| Llama-3.2-3B W2g64 / W3g128 / W4g128 | −0,43 / **+1,35** / **+2,38** | −1,06 / −0,48 / −0,01 | act |
| Qwen2.5-3B W2g64 / W3g128 | −0,30 / −0,06 | −0,36 / −0,08 | act (W2g32: noact) |

**Kết luận:**
- Trong cùng một chế độ act-order, tier thắng gần như mọi ô.
- Chọn sai chế độ act-order (Llama + noact) gây hỏng nặng hơn mọi lợi ích tier mang lại.

### 12.2 Nhóm tier = nhóm lượng tử (`tier_group = g`, V11, seed 0)

| Mô hình | Ô | ΔNLL (tg128 → tg = g) |
|---|---|---|
| Llama-3.2-3B | W2g64 | −1,06 → **−2,83** |
| Llama-3.2-3B | W2g32 | −0,93 → −1,18 |
| Qwen2.5-3B | W2g64 | −0,36 → **−0,93** |
| Phi-3.5 | W2g32 | −1,19 → **+1,51** (sụp) |
| Phi-3.5 | W2g64 | −1,66 → **+1,21** (sụp) |

- Ở W3 thay đổi nhỏ (±0,02 đến 0,16).
- Giả thuyết [Giả thuyết]: Phi-3.5 dùng qkv/gate_up gộp (A29). Nhóm tier nhỏ có thể cắt ngang ranh giới q/k/v. Cần kiểm tra.

### 12.3 tier đơn ở byte của SliM (V13 deviation 1): xem N9 ở §4

### 12.4 Phương án dự phòng W2g128 (V12 deviation 1)

- Tập tier {0, 2, 3, 4, 8, 16}; Llama-3-8B: −0,13, không có ý nghĩa.

### 12.5 Các số phụ đáng giữ

- **Llama-2-13B (V13):**
  - W2g64: 11,30 → 9,54 (−0,169).
  - W3g128: 5,43 → 5,32 (−0,020).
- **VAL V13, Llama-3-8B, calibration WikiText2, g128 (công bố → của mình):**
  - SliM W3: 7,70 → 7,52.
  - SliM W2: 39,7 → 29,4.
  - GPTQ W3: 8,20 → 7,88.
  - AWQ-RTN W3: 8,20 → 8,20.
- **Phụ phí tier (pass D-R + Fisher, trung vị):**
  - Llama-3.2-3B 93 s; Qwen2.5-3B 122 s; Phi-3.5 109 s; Llama-3-8B 204 s.
  - Thời gian GPTQ của tier bằng GPTQ.
  - Sai lệch bpw − ngân sách tối đa: −0,00008.

## 13. Bối cảnh dự án và các hướng chưa làm

**Lịch sử quyết định** (`state/decision_log.md`):
- D-001: chọn A, Tiered Waterfilling (chính là tier), làm hướng chính. B (Trajectory anatomy) chạy song song; C để dự phòng.
- D-002: thêm 24 ý tưởng vào `docs/07_idea_bank.md`, trong đó I-4 sigma-delta KV (đã thử ở V10, âm) và I-2 định luật precision theo độ dài.
- D-003: ghép handoff V9.0, FORQ và SEA-PTQ vào `main`.

**Chưa làm:**
- **Đề tài T2–T10** trong `docs/02_topic_selection.md`:
  - giải phẫu quỹ đạo của mô hình reasoning sau lượng tử (GAP-02/03);
  - benchmark agent nhiều lượt (GAP-04);
  - chuyển đổi định dạng checkpoint (GAP-05);
  - NPU tĩnh (GAP-06);
  - so sánh các mục tiêu xuyên lớp (GAP-07);
  - MoE 2–3 bit (GAP-09);
  - giao thức chuẩn W4A4 (GAP-10);
  - quantizer chệch/không chệch dưới softmax cho KV (T10).
- **Lý thuyết "chuyển pha ở rate thấp"** (phần lý thuyết của T1 trong `02_topic_selection.md`) chưa được kiểm tra trực tiếp. Mới chỉ có T1–T4 của V14.
- **Kế hoạch bài và repo:** `docs/05_paper_and_release.md` (khung bài, lịch viết, quy trình reviewer giả lập, rebuttal).

**Lưu ý:**
- `state/STATUS.md` và `state/budget.md` **đã cũ** (cập nhật lần cuối 05/12; ghi 0 GPU-giờ). Số liệu thật nằm trong tài liệu này và các file RESULTS.
- **Kinh nghiệm điều phối Kaggle** (từ dự án HMM): `sources/hmm_develop/hmm_ref/` là bản chỉ đọc, gồm:
  - R1–R21;
  - `gpu_dispatch.py` (RTX → L4 → T4);
  - `gpu_guard.py`;
  - ledger 156 lần chạy.
  `qlab/orchestrate.py` đã áp dụng các kinh nghiệm này (A18).
- **Script chẩn đoán SmolLM2:** `analysis/smol_diag_*.py` (kèm json kết quả). **Script lý thuyết:** `analysis/theory_v14.py` (`theory_v14_out.json`).
- **Bảng tổng hợp V10:** `experiments/results_tables.json`.

## 14. Chi tiết bổ sung theo từng nguồn (rà soát lần 3, 10/12)

Các chi tiết dưới đây chưa có ở các mục trên. Mỗi chi tiết ghi nguồn.

### 14.1 V10 (`RESULTS_V10_INTERPRETATION.md`; bằng chứng dev, chưa xác nhận)

- **Bảng tier − best-GPTQ trên WikiText2 (ΔNLL):**

  | Ô | Qwen3-1.7B | Qwen3-4B | SmolLM2 |
  |---|---|---|---|
  | W2g128 | −1,10 | ≈ 0 | cả hai sụp (PPL 1938 / 28 871) |
  | W2g64 | −0,37 | −0,23 | +0,51 |
  | W2g32 | −0,54 | −0,35 | −0,40 |
  | W3g128 | −0,081 | −0,025 | −0,040 |
  | W3g64 | −0,052 | −0,021 | +0,008 |
  | W3g32 | −0,049 | −0,024 | −0,028 |
  | W4g128 | −0,012 | ≈ 0 | ≈ 0 |

- Ở V10, best-GPTQ được chọn **trên WikiText2** trong {act on/off, fp16/fp32, damping}. Cách chọn này có lợi cho baseline. Biến thể tier được chọn trên C4.
- **Các biến thể thêm sau khi xem kết quả:** `_234`, `-gptqnoact`, các job `-rtx`.
  - `kcal` (hiệu chỉnh κ) được thêm rồi bị bỏ: không thắng ô nào trong 14 ô.
- **SmolLM2 W2g64 trên C4** không có ý nghĩa (+0,10 [−0,23; +0,37]).
- **Smoke ban đầu** (calibration 4 × 128 token): tier 163,5 so với GPTQ 54,8. Hessian bậc thấp khiến smoke không đại diện. Bài học C1/C3: không kết luận từ smoke.
- **Baseline SmolLM2 bất thường:** ở W3g128, GPTQ act-order 22,67 kém cả RTN 18,67.
  - fp32 cho 23,05; damp 0,1 cho 25,17; **tắt act-order cho 12,07**.
  - Từ đó mọi ô có thêm baseline no-act (bài học C4).
- **FORQ, độ chính xác GSM8K** (C4 / FORQ / onpolicy / random / margin / bf16):

  | Mô hình | C4 | FORQ | onpolicy | random | margin | bf16 |
  |---|---|---|---|---|---|---|
  | Qwen3-1.7B W4 | 0,769 | 0,804 | 0,820 | 0,801 | 0,806 | 0,821 |
  | Qwen3-1.7B W3 | 0,265 | 0,721 | 0,723 | 0,716 | 0,716 | 0,821 |
  | Qwen3-4B W3 | 0,792 | 0,886 | 0,899 | 0,895 | 0,897 | 0,918 |

  - McNemar cho calibration cùng miền so với C4: p < 0,001 (2/3), p = 0,003.
  - FORQ thua onpolicy ở cả 3 trường hợp.
- **KV:**
  - Sigma-delta trên V: +0,019 so với per-token +0,014 (không thắng).
  - K per-channel theo vị trí: 0,10 → 0,17 (tăng nhẹ); per-token: 0,34 → 1,22.
- **Số PPL của sigma-delta trên K** (`KV_SD_MECHANISM.md`):
  - Qwen3-1.7B: `sd` 2 bit 10 540, 4 bit 2 046; per-token 16,4 / 9,97.
  - SmolLM2: `sd` 2 bit 41 501.
  - Bản clip `sdc` vẫn nổ: 14 188 / 6 407 / 1 471.
  - Cơ chế: tỷ lệ max/median của |k| theo kênh là 26–284. Ở các lớp 0, 7, 27, `sdc` dồn 0,93–1,00 softmax mass vào các key đã lượng tử, so với 0,21–0,79 khi FP.
  - Hướng sửa đề xuất: error feedback trong metric có trọng số theo query, hoặc chặn q·e.
- **CNRG:**
  - 74–80% số tương tác cặp mang dấu dương.
  - Chuyển giao từ C4 sang WikiText2: Spearman 0,66 cho ΔL đơn, 0,52 cho tương tác cặp.
  - Block cuối: ΔL 0,19.

### 14.2 V11 (`RESULTS_V11.md`, `analysis/V11_AUDIT.md`)

- **Các ô xác nhận (pooled ΔNLL):**
  - Llama-3.2-3B: W3g64 −0,39 và W3g32 −0,13 thắng. W2g32 (−0,78) và W2g64 (−0,55) hòa vì τ² rất lớn; có seed dương: +0,51 và +0,18.
  - Qwen2.5-3B: W2g32 −0,62; W2g64 −0,42; W3 −0,05 đến −0,08.
  - Phi-3.5: W2g64 −1,66; W2g32 −1,12; W3 khoảng −0,05 đến −0,06.
  - Mọi W4: hòa.
- **Metric phụ C4** cùng dấu với WikiText2 ở mọi ô W2/W3 của V11.
- **Độ bền theo seed trên các mô hình V10** (3 seed):
  - Qwen3-1.7B / 4B: cùng dấu ở mọi ô.
  - SmolLM2 W2g64 dương ở cả 3 seed (+0,36 pooled), tức là thua thật, không phải nhiễu. W3g64 hòa.
- **Audit:**
  - Không có bug làm đổi số liệu.
  - Nếu dùng Student-t với k = 3 seed (rất bảo thủ), đa số ô mất ý nghĩa thống kê. Đây là giới hạn công suất của 3 seed; cần nói rõ trong bài.
  - Fisher ctx của Qwen3-1.7B là 512 (OOM trên T4); các mô hình khác là 2048. Giá trị này cố định trong từng mô hình.

### 14.3 V12 (`RESULTS_V12.md`)

- **Llama-3-8B, seed 0:**
  - W2g64: 123,9 → 75,2 (−0,50).
  - W3g128: 10,42 → 7,85 (**−0,283**). Gộp 3 seed ở V14 chỉ còn −0,136, nên seed 0 là seed may mắn.
  - bf16 6,138.
- **W2g128 dùng phương án dự phòng:** WikiText2 809 → 711, nhưng **C4 376 → 806 (xấu hơn)**. Đây là một ví dụ nữa về WikiText2 và C4 ngược chiều trong chế độ sụp.
- **Zero-shot theo tác vụ:**
  - Lợi lớn nhất ở LAMBADA W2: Llama-3-8B 8,1 → 20,6; Qwen 8,3 → 16,0.
  - Tiếp theo là HellaSwag.
  - ARC-c thường không cải thiện ở W2 (gần mức ngẫu nhiên).
  - Llama-3-8B W3: ARC-e và ARC-c giảm nhẹ (−0,9 / −1,3) dù trung bình tăng +1,0.

### 14.4 V13 (`RESULTS_V13.md`)

- **AWQ giúp GPTQ rất mạnh ở Llama-3-8B W2g64** (123,9 → 35,9), nhưng không giúp ở 70B W3 (5,276 → 5,296).
- **AWQ-RTN W2 sụp hoàn toàn ở Llama-3-8B** (1,4e6). tier_rtnq cứu được về 31,2 (ΔNLL −10,7).
- **H-SLIM chi tiết:**
  - Llama-3-8B W2g64: hòa (+0,01).
  - Llama-2-13B: thắng nhỏ (−0,018 / −0,014).
- **SliM so với GPTQ act-order** (mô tả, không hiệu chỉnh):
  - SliM thắng lớn ở W2: −0,81 (Qwen), −0,88 (8B), −0,36 (13B).
  - Ở W3 không đồng nhất: Qwen thua nhẹ +0,005; Llama-3-8B −0,20.
  - Lưu ý: SliM dùng nhiều byte hơn GPTQ ở W2g64 (2,32 so với 2,29).
- **Kernel V13** (8B shapes, RTX, M = 1):
  - Uniform nhanh hơn fp16 2,0–2,5×.
  - Kernel fused tier chậm hơn uniform 1,18× (W3) và 1,43× (W2).
  - Ở M = 8 kém hơn nữa: 1,30–1,75×.

### 14.5 V14 (`RESULTS_V14.md`, `PLAN_V14.md`)

- **70B, nền tốt nhất cho tier là không biến đổi** (tier 4,560).
  - tier trên rotation: 4,623. tier trên AWQ-GPTQ: 4,718. tier_rtnq trên AWQ: 4,622.
  - Ở 70B, AWQ và rotation **không cộng thêm lợi** cho tier, dù tier vẫn thắng baseline cùng nền.
  - Kết luận viết bài: "tier trực giao" nghĩa là tier thắng trên mọi nền, **không** có nghĩa là kết hợp tốt hơn tier đơn.
- **H-2D-b ở W3g128:** tier_slim dùng **ít byte hơn** tier (3,148 so với 3,158 / 3,154) mà vẫn thắng (−0,011 / −0,014). Vậy ở W3, phần thắng không do byte.
- **H-2D:** ở W3g128, tg64 và tg128 gần như bằng nhau (Qwen −0,092 / −0,086; 8B −0,113 / −0,115).
- **Đo đạc Phase 0** trên máy RTX:
  - bf16 GEMM 410 TFLOP/s; H2D pinned 53 GB/s; `/dev/shm` 87 GB; đĩa local 2,5 TB; `/kaggle/working` 20 GB.
  - Chạy đồng thời 2 job 3B/8B trong một phiên tốn 1,15× thời gian một job (−42% GPU-giờ); 3 job tốn 1,61× (−46%). Kết quả trùng từng bit.
  - Đọc từ gcsfuse trên máy CPU: 0,15 GB/s với 1 luồng, 0,31 GB/s với 8 luồng.
- **Các việc PLAN_V14 cố ý không làm** (chỗ trống cho bài sau):
  - 70B ở W2/W4, nhiều seed, SliM.
  - Zero-shot cho AWQ và rotation ở 70B.
  - Zero-shot mới cho 3B/8B.
- **Phương án dự phòng đã lập sẵn trong PLAN_V14:**
  - Nếu T1/T3 trượt: trình bày mục tiêu như một heuristic, giữ T2.
  - Nếu tier_slim thua SliM ở W2: định vị bài là "trực giao, bổ sung ở W3".
  - Mục 70B không vừa RAM không xảy ra, nhưng phương án dự phòng là Qwen2.5-32B.

### 14.6 Chẩn đoán SmolLM2: các chi tiết chưa nêu (`analysis/SMOL_DIAGNOSIS.md`)

- **Phạt end-to-end của act-order trên SmolLM2:** W3 +0,54 đến +0,64; W2g64 +1,83; W2g32 +2,28. Trên Qwen3 phạt ≤ 0.
- **Vì sao chỉ thua ở g64:** bước 128 → 64 là bước tăng độ mịn nhóm hiệu quả nhất trên mỗi byte (0,77 nats/bpw cho GPTQ, so với 0,72 cho tier). Ở bước 64 → 32 độ mịn bão hòa, nên tier lại thắng.
- **Proxy theo lớp đoán sai dấu tác động của act-order** trên cả SmolLM2 và Qwen3-1.7B. Muốn chọn act/no-act phải dùng tiêu chí end-to-end, ví dụ ΔNLL trên 8 mẫu calibration.
- **Khuyến nghị chưa làm:**
  - PGRE đầy đủ: bộ phân bổ chọn cặp (b, g) ∈ {2, 3, 4} × {128, 64, 32}, pass 1 tốn khoảng 3×.
  - Phạt hoặc bỏ tier 0 bit (κ_full ≈ 1,4–2,2 × κ_234).
  - Tách các ô có PPL GPTQ > 100 thành "chế độ sụp" khi báo cáo.
  - Điều tra các kênh massive-activation (`1.down_proj`, `v_proj` ở các lớp 2–9) và `static_groups=True`.

### 14.7 Mô thức xuyên suốt: WikiText2 và C4 ngược chiều

Ba trường hợp đã thấy:
- SmolLM2 W2g64 (V10);
- Llama-3-8B W2g128 dùng phương án dự phòng (V12);
- 70B tier_rtnq trên nền AWQ (V14).

Cả ba đều ở chế độ sụp hoặc trên nền AWQ. Mọi claim chính nên kèm C4. [Giả thuyết] Calibration bằng C4 làm Fisher thiên về miền C4 thì đúng ra phải có lợi cho C4; việc C4 lại xấu hơn gợi ý quá khớp vào một số hàng then chốt. Cần kiểm tra.

### 14.8 Ngân hàng ý tưởng: trạng thái từng mục (`docs/07_idea_bank.md`)

- **Đã thử:**
  - I-4 sigma-delta KV: âm (§4 N13).
  - IV-14 waterfilling bộ nhớ: phần trọng số chính là tier.
  - I-2 luật theo độ dài: mới có số đo thô V10 (sai số K tăng theo vị trí), chưa có lý thuyết hay phân bổ.
- **Chưa thử, xếp theo điểm:**
  - I-1 token là bộ lặp số (4,03).
  - V-18 cái giá của scale tĩnh (4,00).
  - IV-17 độ nhạy từ trạng thái Adam (3,90).
  - II-6 lượng tử hóa xóa post-training (3,78).
  - I-3 bias–variance của KV dưới softmax (3,78). Liên quan trực tiếp tới phát hiện đuôi score ở N13.
  - V-19 retrofit attention dễ lượng tử.
  - III-10 lỗi tương quan giới hạn test-time scaling.
  - IV-16 chỉ số khả lượng tử trên 50+ mô hình. Có thể dùng proxy rời rạc T3 làm chỉ số.
  - V-21 transform coding nhân quả cho KV.
  - VI-23 lượng tử hóa công bằng cho tiếng Việt.
- **Đã bị công bố trước, tránh:** III-11, III-13, IV-15, VI-24.

## 15. Rà soát lần 4: tốc độ E2E, trạng thái code, job phụ

### 15.1 Tốc độ đầu-cuối đã đo (trước khi khóa, Llama-3-8B, tokens/s; `v14-gate-dry70b`, `v14-bench-l4`)

Tài liệu trước ghi "E2E chưa đo". Thực ra **đã có số đo trước khi khóa**, với kernel trước lohi/layer-tune:

| GPU | M | fp16 | W3 uniform | W3 tier | tier/uni | W2 uniform | W2 tier | tier/uni |
|---|---|---|---|---|---|---|---|---|
| RTX | 1 | 77 | 126 | 126 | 1,00 | 149 | 131 | 0,88 |
| RTX | 8 | 568 | 945 | 829 | 0,88 | 1048 | 857 | 0,82 |
| RTX | 32 | 1824 | 2534 | 2244 | 0,89 | 2819 | 2299 | 0,82 |
| L4 | 1 | 16 | 38 | 41 | 1,08 | 57 | 46 | 0,81 |
| L4 | 8 | 118 | 252 | 234 | 0,93 | 306 | 257 | 0,84 |
| L4 | 32 | 359 | 588 | 551 | 0,94 | 652 | 565 | 0,87 |

- tier nhanh hơn fp16 1,6–2,5 lần ở mọi M.
- Ở M ≥ 8, tier chậm hơn uniform 6–18%.
- **Tỷ lệ thời gian lớp tier / best-uniform** (trước khi khóa):
  - RTX: M8 1,14 / 1,24; M32 1,41 / 1,54.
  - L4: M8 1,05 / 1,20; M32 1,08 / 1,21.
- Kernel tier chỉ ngang uniform ở M = 1. Batch lớn hơn cần một kernel GEMM (tensor core) riêng: **hướng phát triển chưa làm**.
- Các lần đo sau khi khóa (`v14-postlock-speed-*`) **chỉ có M = 1, không có E2E**.
- Băng thông đạt được ở M = 1 sau tối ưu: RTX chỉ 32–35% đỉnh lý thuyết, L4 54–57%. Còn nhiều chỗ để tối ưu kernel trên RTX, cho cả uniform lẫn tier.

### 15.2 Trạng thái code khi bàn giao

- `speed.py` chứa hai commit WIP của phiên tối ưu kernel (4bfcbec, 239752f, nhãn "release-gated"). Đây là đúng code đã chạy `v14-postlock-speed-rtx/l4`: `_v14_layer_tune`, `SP_V14_LAYER_TOPK = 5`, `SP_V14_UNPACKS = [2, 22, 4, 14, 24]`.
- **Chưa có commit "hoàn tất" cho kernel.** Trước khi dùng tiếp, chạy `python3 experiments/qlab/release.py` để xác nhận mọi test qua (xem 15.5).
- **Chi tiết kỹ thuật kernel** (LESSONS A44):
  - `qgemm_tier_lohi` dùng w − z = (a − z_lo) + 4 (p − z_hi): mặt phẳng 2 bit của mọi hàng được lưu theo thứ tự gốc, xử lý như uniform.
  - Mặt phẳng cao chỉ cho các hàng 3/4 bit, cộng dồn bằng atomic.
  - K-chunk cân bằng (+10 × level), item nặng chạy trước.
  - Đã loại trừ: độ trễ đọc bảng block, vector hóa, gộp hai mặt phẳng trong cùng vòng lặp (`unpack=3`, tốn thanh ghi).
  - Đếm thanh ghi không cần GPU: `triton.compile(ASTSource, GPUTarget("cuda", 89, 32))` rồi `ptxas -v`.
  - Bài học: tinh chỉnh từng linear riêng (L2 nguội) không cho tối ưu của cả lớp. Lớp dạng graph chỉ còn 0,83–0,93 tổng thời gian các linear.

### 15.3 Job phụ và thất bại có lưu dữ liệu

- `results/diag-gptq-smol17-w3g128-{fp32,damp10,noact}`: chẩn đoán baseline SmolLM2 (14.1).
- `results/v13d1-*`: tier ở đúng byte của SliM (V13 deviation 1; §4 N9).
- `results/_failed_attempts/`:
  - OOM trên T4 của Qwen3-1.7B/4B (trước khi giảm Fisher ctx xuống 512);
  - lỗi `cfg` bool khi tắt act-order trong diag-gptq.
  Giữ lại để truy vết; không dùng trong phân tích.
- `qlab/probes/sd_probe.py`, `sd_mech.py`, `sd_mech2.py`: các probe cơ chế sigma-delta KV.
- `kappa.pt` (V10): lưu `dl_pred` (ΔL đo / dự đoán) cho mọi ma trận. Đây là dữ liệu sẵn có để kiểm định proxy theo ma trận mà không cần GPU.
- `qlab/plan.json` + `make_plan.py`: kế hoạch V10–V13 cho `orchestrate.py`. `plan_v14.json` + `make_plan_v14.py`: V14.

### 15.4 Hạ tầng tài khoản (ẩn danh; quy tắc chung)

- Muốn dùng L4, tài khoản phải **chấp nhận luật cuộc thi `gemma-4-developer-agent` trên web**. Thiếu bước này thì push L4 lỗi, dù quota còn.
- "Maximum batch CPU session count of 5 reached" nghĩa là tài khoản đang chạy kernel của **project khác**. Không xóa các kernel đó.
- `work/account_rules.json` (scratch, ngoài repo) ghi từng tài khoản thuộc loại `t4_only` / `no_l4`.
  - Các ghi chú này từng **sai**; luôn thử lại bằng probe GPU trước khi tin.
  - Đọc quota (`whoami`) sau mỗi 2–3 lần push.
- Hết quota trước khi kết thúc V14. Quota làm mới hàng tuần (12/12).

### 15.5a PPL không phản ánh độ chính xác lập luận (V10 FORQ/SEA-lite/X-B, `RESULTS_V10.md` §B)

- Qwen3-1.7B W3g128 trên GSM8K: calibration C4 cho **PPL WikiText2 tốt nhất** (20,9) nhưng **accuracy tệ nhất** (0,265; 54% câu trả lời bị cắt cụt, trung bình 709 token so với 301 ở bf16).
- Các calibration cùng miền có PPL tệ hơn (24,6–27,1) nhưng accuracy khoảng 0,72.
- **Lật đáp án so với bf16:** C4 có 746 lần lật hại và 13 lần lật lợi; cùng miền khoảng 190–200 hại và 53–70 lợi.
- **73–94% điểm rẽ nhánh đầu tiên** rơi vào 20% token có entropy cao nhất.
  - Bằng chứng ban đầu cho hướng B (giải phẫu quỹ đạo, `docs/03_deep_dives/B_trajectory_anatomy.md`): lỗi lượng tử gây hại ở các điểm "phân vân" của mô hình.
  - Hàm ý [Giả thuyết]: phân bổ bit, hoặc giữ chính xác cao, theo entropy của token khi sinh (ý tưởng III-12 "nghĩ thấp, trả lời cao").
- **Hệ quả cho bài tier:** claim chính dựa trên PPL và zero-shot log-likelihood. Chưa có đánh giá sinh dài (GSM8K, code) cho tier. Reviewer có thể hỏi; đây là việc nên thêm.

### 15.6 Vị trí trong khung 12 bước (`integration/INTEGRATED_MASTER_PLAN.md`)

- Lúc hợp nhất (07/12): bước 1–4 CONDITIONAL, bước 5 BLOCKED, 0 GPU-giờ.
- **Thực tế đến 10/12:**
  - Bước 5 (pilot V10) đã xong.
  - Hướng A (tier, tức SA-01 / PGRE) đã đi hết bước 6–10 qua V11–V14 với protocol khóa.
  - Bước 11 (review nội bộ, `docs/05_paper_and_release.md` §3) và bước 12 (bài, repo) **chưa bắt đầu**.
- **Các mục chưa làm:**
  - SA-03 Causal STaMP KV chưa từng chạy.
  - SEA-PTQ chỉ có bản "lite" trong FORQ V10.
  - M04-01 CNRG mới chạy trên Qwen3-0.6B với RTN.
- Nhật ký quyết định D-001..D-003 vẫn ghi "Chờ người dùng". Trên thực tế, người dùng đã chấp thuận hướng tier qua từng vòng V10–V14 (ghi lại để cập nhật `state/`).

### 15.5 Kiểm tra release lúc bàn giao

Ngày 10/12, `TRITON_INTERPRET=1 python3 experiments/qlab/test_speed.py` (CPU, triton 3.9.0) cho kết quả **SPEED TESTS OK** (11 nhóm kiểm tra):
- kernel Triton so với tham chiếu fp32: 176 trường hợp (uniform 2/3/4 bit, tier × 4 biến thể, M = 1/3, split-K, unpack 0/1);
- `job_speed` ở cả backend triton và torch: sai số tương đối tối đa 3,9e-4;
- block table, đếm byte bằng nhau, `tile_align`.

Vậy code kernel WIP ở HEAD đúng về số học. Các test khác của `release.py` (offload, tier_slim, gate, analyze) đã qua ở lần release gần nhất. Chạy lại `release.py` trước khi dựng kernel mới.

## 16. Rà soát lần 5: giả thuyết gốc của hướng A, mẫu phân bổ, dữ liệu dry-run 70B

### 16.1 Các giả thuyết gốc H-A1..H-A8 (`docs/03_deep_dives/A_tiered_waterfilling.md`): trạng thái

Đây là các giả thuyết ban đầu, có trước V10. Phần lớn **chưa từng được kiểm tra trực tiếp**; V10–V14 đi theo hướng phân bổ theo hàng bằng Fisher.

| ID | Nội dung | Trạng thái và bằng chứng gián tiếp |
|---|---|---|
| H-A1 | R_crit tính từ phổ dự đoán vị trí "vách" 2–3 bit | **Chưa kiểm tra** (chưa đo phổ s_k hay R_crit) |
| H-A2 | D_unif/D_wf dự đoán sai số từng lớp (ρ ≥ 0,7) | Gián tiếp: T1 ρ = 0,90 theo ma trận; T3 proxy rời rạc ρ = 0,60 theo job |
| H-A3 | Phân bổ theo tier thu hẹp ≥ 30% khoảng cách tới FP16 so với GPTQ, ở 2–2,5 bit | Một phần. Đo trên ln PPL: 8B W2g64 27% (tier), **65% (tier_slim)**; 70B W3 24% (trên PPL thường: 30%) |
| H-A4 | Tier 0 bit đóng góp phần lớn lợi ích ở rate thấp | **Ngược lại**: `_234` (không có tier 0) gần như luôn được chọn và tốt hơn (V10; SMOL_DIAGNOSIS khuyên phạt tier 0) |
| H-A5 | Dưới R_crit, bỏ rotation + tier thắng rotation + đều, và thắng rotation + tier | **Lẫn lộn.** 70B W3: tier không rotation (4,56) thắng rotation + tier (4,62) và rotation + GPTQ (7,25), khớp H-A5. 8B W2g64 seed 0: rotation + tier (39,9) thắng tier (75,2), ngược H-A5. Chưa có KLT |
| H-A6 | Mực nước toàn cục (giữa các lớp) thắng mực nước theo lớp | Code **đã dùng mực nước toàn cục** (một Lagrangian trên mọi hàng của mô hình, `jobs.py: alloc_rows`). **Chưa từng so** với ngân sách theo lớp. `tier_layer_fisher` là phân bổ theo ma trận, khác H-A6 |
| H-A7 | R_crit và AM/GM giải thích "low-bit favors undertrained" (OLMo2/Pythia) | Chưa làm |
| H-A8 | Lợi ích phần cứng: ≥ 1,2× W4A16 Marlin ở batch 1; Hexagon ≥ 1,3× token/J | Chưa so với Marlin hay Hexagon. Chỉ so với uniform cùng bit (§15.1) |

Các failure case mà deep-dive A dặn phải chủ động tìm đều **chưa thử**: mô hình đã rotation sẵn hoặc đã QAT, MoE, INT2 với scale nhóm lớn.

### 16.2 Mẫu phân bổ bit ở 70B (W3g128, số bit trung bình theo module)

| Nền | q | k | v | o | gate | up | down | Tỷ lệ trọng số 2 / 3 / 4 bit |
|---|---|---|---|---|---|---|---|---|
| none | 2,23 | 3,10 | **3,99** | 3,10 | 2,93 | 2,98 | 3,23 | 12 / 76 / 12% |
| rot | 2,21 | 2,98 | 4,00 | 3,03 | 2,97 | 3,02 | 3,18 | 12 / 77 / 11% |
| awq | 2,25 | 3,15 | 3,98 | 3,10 | 2,92 | 2,97 | 3,25 | 12 / 75 / 12% |
| awq-rtn | 2,31 | 3,27 | 3,99 | 3,42 | 2,91 | 2,96 | 3,15 | 12 / 76 / 12% |

- Mẫu rất ổn định giữa các nền: **v_proj gần như toàn 4 bit, q_proj khoảng 2,2 bit**; down hơi trên 3.
- **Rủi ro với reviewer [Suy]:** có thể hỏi "một heuristic theo module (v 4 bit, q 2 bit, còn lại 3 bit) có đạt cùng mức lợi không?". Cần thêm control **phân bổ theo module ở đúng số bit trung bình trên**.
  - Nếu tier vẫn thắng, phần lợi đến từ việc chọn hàng trong module.
  - Nếu không, claim phải đổi.
  - Control này rẻ (không cần D-R mới) và nên làm **trước khi viết bài**.

### 16.3 Số đo dry-run 70B (`v14-gate-dry70b/gate_summary_v3.json`, RTX)

**Nạp và bộ nhớ:**
- 141,1 GB đọc trong 124,5 s (1,13 GB/s, 16 luồng).
- 29/80 lớp thường trú trên GPU, phần còn lại 87 GB ở host.
- Sau khi nạp: GPU 53,8 GB, RSS 102 GB.

**Thời gian mỗi đơn vị:**

| Bước | Thời gian |
|---|---|
| Eval | 1,33 s/cửa sổ |
| Fisher | 6,0 s/mẫu (đỉnh 63 GB) |
| Pass 1 D-R | 36 s/lớp |
| GPTQ | 22,8 s/lớp (trên nền rotation: 25,5) |
| AWQ | 77 s/lớp |
| HellaSwag | 0,16 s/doc |

**Đỉnh:**
- GPU đỉnh trong các bước theo lớp: 95,7 GB, lý do để trống 50 GB.
- RSS đỉnh: 138 GB.
- Offload: 357 lần nạp lớp, 347 lần trúng prefetch (97%), tổng 611 GB H2D.

Từ các số này có thể ước tính thời gian cho mô hình hoặc cấu hình 70B mới.
