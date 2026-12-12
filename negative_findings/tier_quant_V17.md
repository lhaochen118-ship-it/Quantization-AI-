# Kết quả âm / null — V17

### V17-N1 — Lỗi của seqnorm trên Llama-3-8B W2 KHÔNG nhìn thấy được trong proxy pooled: không phải lỗi bộ ước lượng (CPU, thăm dò)
- **Bằng chứng** (`v16w4-conf-l8-w2g64-s0`, `results.jsonl`):
  - Δ_dec = J_f0(a_seqnorm) / J_f0(a_tier) = 1,03; MoM 1,02.
  - Tức là theo chính proxy pooled, ba phương án gần như ngang nhau.
  - Nhưng NLL C4 thật: tier 3,836; MoM 3,892; seqnorm 4,029 nats (+0,19). PPL WikiText: 51,9 / – / 74,3.
- Qwen2.5-3B W2 cũng vậy, mức nhỏ hơn: Δ_dec 1,00, seqnorm +0,03–0,05 nats.
- **Hàm ý:**
  - Giải thích "seqnorm bỏ mất tín hiệu hiếm có thật" **không** được hỗ trợ: nếu đúng, Δ_dec phải lớn.
  - Lỗi nằm ở độ trung thực của proxy cộng tính ở W2 (finite-bit, tương tác), tức chế độ η của PDF §04.
  - Mọi quy tắc reweight chỉ dựa vào proxy (β, CIR thuần proxy) đều không phân biệt được các phương án ở đây. Cần đo NLL thật (M3 FAR / E11).
- **Đã đăng ký thành dự đoán P1–P3** trong `PROTOCOL_V17_W1.md` §5. Sẽ xác nhận hoặc bác bỏ bằng E03 (3 seed).
- Mới có 1 seed.

### V17-N2 — E10: cắt năng lượng / estimator bền **không** đạt gate keep ở L8 W2 s0; ở L8 W2 cả can thiệp ngẫu nhiên cũng đổi NLL ~0,07 nats
- **Nguồn:** `experiments/qlab_docs/RESULTS_V17_W2.md`, `results_v17_w2.json` (11/12/2026 13:20 UTC), job `v17-c-l8-w2g64-s{0,1}`; tier trong job trùng bit-exact với W1.
- **Số liệu (B − tier, nats, * = tốt hơn Holm < 0,05, ! = tệ hơn):** L8 W2 s0: clipT4med +0,249!, drop1 +0,232!, trimT90 +0,187!, drop4 +0,176!, trimmean10 +0,126!, dirmed +0,122!, droprand4 +0,022, **dup1 −0,068*** (seqnorm W1: +0,192). L8 W2 s1: droprand4 **−0,075*** (đối chứng ngẫu nhiên mà có ý nghĩa), drop4 −0,170*, trimmean10 −0,214*.
- **Đọc:** ở L8 W2, mọi dịch chuyển khỏi tier về phía "bớt chuỗi năng lượng lớn" đều tệ hơn, còn nhân đôi chuỗi lớn lại tốt hơn — ngược hẳn Q4B (V17-A3). Đối chứng bỏ 4 chuỗi ngẫu nhiên đổi NLL tới 0,075 nats, nên ở chế độ này độ nhạy của NLL thật theo phương án vượt xa tín hiệu proxy: phù hợp giải thích finite-bit (V17-N1, P1–P3), không phải lỗi estimator. **Không estimator cố định nào (kể cả trimT90/clipT4med) đạt cả hai gate** — khớp dự đoán P2; E11 (đang chạy) sẽ kiểm tra trực tiếp phần finite-bit.
- **Hệ quả cho W3:** không đề xuất một estimator cố định thay tier; hướng khả thi là bộ chọn trên A (V17-A2) hoặc DARQ có guard finite-bit.

### V17-N3 — E06: lợi thế của estimator có số hạng chéo theo chuỗi (V17-A1) không tổng quát; 2/3 model ngược dấu
- **Nguồn:** `experiments/results/v17-e06-{q06b-s0..2,l1b-s0,q17b-s0}/estsem.json` (11/12/2026 13:56 UTC). RTN 3 bit trung bình, ctx 128, fit 64 / eval 64 chuỗi C4.
- **Số liệu (NLL eval):** Qwen3-0.6B: seqcoh < tokdiag < proxy (≈ −0,10 nats, 3 seed). Llama-3.2-1B s0: tokdiag 3,769 < proxy 3,799 < seqcoh_true 3,801 < seqcoh 3,837. Qwen3-1.7B s0: **proxy 3,756** < tokdiag 3,772 < seqcoh 3,778 < seqcoh_true 3,785.
- **Đọc:** thứ tự các estimator đổi theo model; không có estimator ngữ nghĩa nào luôn tốt hơn proxy f·E. V17-A1 chỉ đúng cho Qwen3-0.6B. Khớp V17-N2/V17-A4: ở bit thấp, sai khác giữa các estimator nhỏ hơn sai số finite-bit của chính phương án.
- **Đang chờ:** seed 1–2 của Llama-1B/Qwen3-1.7B và 3 họ thêm (Qwen2.5-0.5B/1.5B, SmolLM2-360M) trên CPU Kaggle để xác nhận.
- **Cập nhật 12/12/2026 (E06 đủ 19 job, 6 model):** NLL ứng viên − proxy, trung bình seed:
  - Qwen3-0.6B (5 seed): seqcoh −0,115, thắng 5/5.
  - Llama-3.2-1B: tokdiag −0,003, seqcoh +0,035.
  - Qwen2.5-0.5B: +0,004 / +0,014.
  - Qwen2.5-1.5B: +0,012 / +0,040.
  - Qwen3-1.7B: +0,012 / +0,020.
  - SmolLM2-360M: +0,016 / +0,021.
  - Ở 5/6 model, proxy f·E tốt nhất hoặc ngang. **Kết luận: bác bỏ tổng quát, đóng hướng E06.** Bảng đầy đủ ở `experiments/qlab_docs/HANDOFF_V17.md` §4.

### V17-N4 — E10 hoàn tất (18 ô, 3 họ, W2/W3): không estimator bền cố định nào thắng bộ chọn β trên A → dừng hướng "estimator cố định" (kill theo gate PDF)
- **Nguồn:** `experiments/qlab_docs/RESULTS_V17_W2.md`, `results_v17_w2.json` (11/12/2026 15:00 UTC); tier trong job trùng bit-exact W1 ở 18/18 ô. Holm trong từng job.
- **Số liệu (số ô tốt hơn / tệ hơn có ý nghĩa; tệ nhất):** clipT4med 5/1 (+0,249 L8 W2 s0); trimT90 3/2 (+0,187); drop4 5/2 (+0,176); drop1 6/3 (+0,232); dirmed 3/6 (+0,122); coordmed 5/9; trimmean10 5/7; dup1 3/5; droprand4 3/1 (+0,022). So với bộ chọn β trên A (V17-A2): không ô nào thua tier quá +0,0006.
- **Đọc:** mọi estimator cố định đều có ít nhất một ô thua tier có ý nghĩa, tệ nhất 0,12–0,25 nats, luôn ở L8 W2 s0 (ô finite-bit, V17-A4). Gate E10 của PDF ("phải thắng β đơn giản/bộ chọn với cùng chi phí") **không đạt** → không đưa estimator cố định (CIR/directional median/clipping) vào W3. Giữ lại: cơ chế E04 (V17-A3) như giải thích, và các estimator này như ứng viên trong pool của bộ chọn/DARQ.

### V17-N5 — E12 FAR (đo thật, khối hàng ±1 bit) **không** đạt gate ở W2g64 (L8, Q4B × 3 seed) → kill FAR
- **Nguồn:** `experiments/results/v17-far-*`, `results_v17_e12.json`, script `qlab/analyze_v17_e12.py`, gate đóng băng trong `PROTOCOL_V17_W3.md`.
- **Kết quả:** lợi trung bình trên B so với a0 = tier (dương = tốt):
  - far −0,0041; dswap_prox −0,0225; dswap_rand −0,0407 nats;
  - FAR tốt hơn a0 có ý nghĩa chỉ 1/6 ô (q4b s2, +0,028, p_Holm = 0,001). Gate cần ≥ 3/6 ô và trung bình ≥ 1,15 × max(dswap) với lợi dương → **FAIL**.
- **Đối chứng trong job:** bộ chọn trên A (min A-NLL trong tier, b25…b100, mom8) đạt +0,112 nats trung bình trên B (L8 s1 +0,26, Q4B s0 +0,36). Nó vượt xa cả ba thủ tục tìm kiếm cục bộ.
- **Cơ chế quan sát được:**
  - Trên 32 window fit, cả ba thủ tục đều giảm NLL thật: far −0,005…−0,036, dswap −0,012…−0,089 nats.
  - Sau khi GPTQ lại toàn bộ plan, lợi đó biến mất hoặc đảo dấu trên B. Nguyên nhân có thể là swap hàng tại chỗ với H của lượt neo không tính đến việc bù lỗi lan sang các lớp sau, cộng với overfit vào 32 window.
- **Quy tắc rút ra:**
  - Tìm kiếm cục bộ bằng NLL đo thật ở mức khối hàng, với ~64 query, không cạnh tranh được với việc chọn β trên A.
  - Không dùng cải thiện trên tập fit của các swap tại chỗ làm bằng chứng. Phải đánh giá sau khi GPTQ lại toàn bộ trên split held-out.

### V17-N6 — E18 Gate C (bộ chọn β trên A đóng băng, họ mới) **không đạt**; DARQ-K2 không đạt ngưỡng giữ lợi ích
- **Nguồn:** `experiments/results_v17_e18.json`, `qlab/analyze_v17_e18.py`, gate trong `PROTOCOL_V17_W3.md`. Có 18 ô, cùng bộ ứng viên với V17-A2 (tier, b25…b100, mom8).
- **Kết quả:**
  - Trung bình bộ chọn − tier trên B ≤ 0 ở cả hai độ rộng (**đạt**):
    - W3: −0,0015 nats, chọn tier 1/9 ô.
    - W2: −0,022 nats, chọn tier 4/9 ô.
  - Lợi W2 gần như chỉ đến từ 1 ô: L3.1 s1, mom8 −0,185. Bỏ ô đó ra, trung bình W2 còn ≈ −0,0014.
  - Ngưỡng ≤ +0,002 ở mọi ô **trượt**:
    - Mistral W3 s0: b25 +0,0024, tệ hơn tier **có ý nghĩa sau Holm** (p = 0,005). Đây là phản ví dụ ghi theo protocol.
    - Mistral W2 s2: +0,00202, sát ngưỡng.
  - Oracle trên B (thông tin): −0,0023 ở W3 và −0,025 ở W2. Trần lợi ích của họ β ở W3 rất nhỏ.
  - DARQ-K2 (W3) giữ 68% lợi ích của bộ chọn, tốn 33% số eval. Cần ≥ 80% nên **trượt**. DARQ-K2 còn chọn b25 ở L3.1 s0 (+0,0037 so với tier).
- **Quy tắc rút ra:**
  - Bộ chọn A-NLL không được bảo đảm "không tệ hơn tier" ở W3 trên họ mới. Rủi ro +0,002…+0,004 nats/ô là thật, trong khi lợi trung bình W3 chỉ ~0,001–0,002.
  - Nếu dùng bộ chọn, phải giữ tier làm mặc định và chỉ đổi khi chênh trên A vượt một biên đóng băng trước. Biên này cần một gate mới, chưa kiểm.
  - DARQ-K2 không đủ để thay bộ chọn đầy đủ.

### V17-N7 — H-E02b (Prop. 1) "đạt" theo chữ nhưng là phép thử suy biến; chỉ phần độ lớn mang thông tin, và yếu
- **Nguồn:** `experiments/analysis/v17/e02b_cpu.py` → `e02b_cpu.json` (12/12/2026, CPU, đọc dump bằng `ptload.py`, không cần torch). 24 ô W3 có dump u_s: `v17-t-*` (L8, L32, Q17B, Q25, Q4B) và `v17-h-*-w3g128-*` (M7, Q7, L31), mỗi ô 3 seed. Chênh NLL trên A khớp đúng `results_v17.json` (kiểm chéo 6/6 ô). Dump đầu vào không nằm trong git: tải từ Kaggle dataset public `qlab-v17-fisher-seqz` + `qlab-v17-curves-fisher-alt` (`experiments/ops_v17/fetch_v17_dumps.sh`).
- **Phép thử đăng ký** (PROTOCOL_V17_W1 §4): dấu của proj = Σ_r c_r·(D_r(a_seqnorm) − D_r(a_tier)), với c_r = Cov_s(T_s, u_{s,r})/E[T], dự báo dấu của NLL_A(tier) − NLL_A(seqnorm) ở ≥ 80% ô có |chênh| > 0,005.
- **Kết quả:**
  - 6/6 ô lớn đúng dấu → **gate đạt theo chữ**. Dump fit và dump held-out `_s1000+seed` cho cùng kết quả.
  - **Nhưng proj > 0 ở 24/24 ô.** Điều này là tất yếu: objective pooled = E[T]·(E[u] + c)·D. Nếu cả hai plan tối ưu cho objective của mình ở cùng byte, thì c·(D(a_seqnorm) − D(a_tier)) ≥ 0. Phép thử dấu vì vậy rút về "tier thua seqnorm trên A", và 6/6 ô lớn tình cờ đều như vậy. Nó **không kiểm được Prop. 1**.
- **Phần có thông tin (không đăng ký trước):**
  - Độ lớn proj/J(tier) tương quan với chênh NLL: Spearman 0,50 trên 24 ô (held-out 0,51).
  - Bỏ Q4B: chỉ còn 0,36 trên 21 ô. Q4B s0 (proj 0,47, chênh +0,109) kéo phần lớn tương quan.
- **Quy tắc rút ra:**
  - Phép thử dấu dựa trên chính objective đã tối ưu là suy biến. Lần sau đăng ký phép thử độ lớn (rank) **trước**, và kiểm trên ô mới (DIRECTIONS_V17 §3 C1).
  - Prop. 1 hiện chỉ là mô tả cơ chế cho Q4B, không phải luật dự báo.
