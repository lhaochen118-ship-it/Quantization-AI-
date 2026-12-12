# Kết quả dương — V17 ("Beyond Robust Fisher", decision-aware allocation)

Kế hoạch: `handoff/V17/`. Protocol: `experiments/qlab_docs/PROTOCOL_V17_W1.md`. Phân tích CPU: `experiments/analysis/v17/`.

### V17-A0 — Proxy pooled xếp hạng phương án NGƯỢC với NLL thật đúng ở các ô tier thất bại (CPU, 0 GPU-h, thăm dò)
- **Nguồn:** `experiments/analysis/v17/a0_proxy_vs_actual.py` → `a0_proxy_vs_actual.json`.
  - Dữ liệu: `pred_fisher_E` (= J_f0(a), proxy Fisher pooled của chính lần chạy) và PPL thật của 17–25 phương án mỗi ô, chỉ lấy các lần chạy V16 base GPTQ + calib C4.
- **Bằng chứng:**
  - Spearman(J_f0, NLL C4) giữa các phương án trong một ô:
    - Qwen3-4B W3 s0: −0,74; W2 s0: −0,40; W3 s1: −0,09.
    - Các ô còn lại (Q17, Q25, L8, Q4B s2): +0,55 đến +0,90.
  - Phương án argmin J_f0 (tức chính tier) có regret C4 so với phương án tốt nhất trong ô:
    - Qwen3-4B W3 s0: 0,30 nats; W2 s0: 0,40 nats.
    - Các ô khác: ≤ 0,007 nats.
- **Thống kê Δ_dec = J_f0(a_seqnorm) / J_f0(a_tier)** (chỉ dùng dữ liệu calibration):
  - Qwen3-4B s0: 2,85 (W3), 2,91 (W2). Qwen3-4B s1: 1,34 / 1,33. Qwen3-4B s2: 1,01 / 1,00.
  - Mọi ô khác: 1,00–1,04.
  - Δ_dec lớn ⇔ seqnorm cứu được tier. Quy luật lặp lại giữa W2 và W3 vì cùng tập chuỗi calib của seed.
- **Ý nghĩa:**
  - Δ_dec là phép chiếu của Cov(T,u) (Prop. 1) lên contrast của quyết định (Prop. 2).
  - Đây là ứng viên cho "decision law" của Claim 1. Đã đăng ký làm H-E02.
  - Mới có 14 ô, phần lớn là Qwen3-4B, nên chưa phải bằng chứng xác nhận.
- **Giới hạn:** J_f0 dùng chính Fisher pooled của tập fit, nên chỉ là chẩn đoán. Phải kiểm định ngoài mẫu (E02, các ô V17 mới).

### V17-A0b — Các lần chạy lại V16 cùng cấu hình khớp bit-exact (tiền đề của E01)
- **Bằng chứng:** `gptq` và `tier_row_fisher_234` cho PPL giống hệt nhau giữa các job fe / agg / bs / zs / slim / conf cùng (model, cell, seed). J_f0 cũng giống hệt.
- Khác biệt chỉ xuất hiện khi đổi cấu hình (base AWQ/rot, calib WikiText). Đó là khác biệt đúng, không phải nhiễu.
- **Quy tắc:** khi gộp kết quả giữa các job, chỉ gộp các job cùng cấu hình base và calib (`a0_proxy_vs_actual.py` có bộ lọc). Đã từng gộp nhầm trong phân tích đầu tiên.

### V17-A1 — E06 (CPU, Qwen3-0.6B-Base, RTN 3 bit trung bình, g128): proxy f·E thua các cách tính có số hạng chéo
- **Nguồn:** `experiments/results/v17-e06-q06b-s{0,1,2}/estsem.json` (11/12/2026). Fit 64 chuỗi C4 × 128 token, eval 64 window C4.
- **Số liệu (NLL eval, nats):** proxy 4,272 / 4,263 / 4,282; tokdiag 4,197 / 4,184 / 4,203; seqcoh 4,174 / 4,166 / 4,164; seqcoh_true 4,187 / 4,163 / 4,168; uniform3 4,857 (s0/s1/s2).
- **Đọc:** cả 3 seed: seqcoh ≤ tokdiag < proxy, khoảng cách proxy − seqcoh ≈ 0,10 nats; nhãn thật hay nhãn lấy mẫu từ model cho cùng kết quả (Spearman lợi ích 2→3 giữa seqcoh và seqcoh_true 0,88). Spearman proxy với các cách tính khác chỉ 0,69–0,73.
- **Giới hạn:** model nhỏ, RTN (không phải GPTQ), eval 64 window không có CI, cùng một tập eval cho 3 seed. Chưa phải bằng chứng xác nhận; cần Qwen3-1.7B / Llama-1B (đang chạy) và kiểm định theo cụm trước khi đưa vào W2.

### V17-A2 — E03 (W1, 19 ô): bộ chọn β trên A không bao giờ thua tier trên B quá +0,001 nats; seqnorm cố định thua tới +0,19
- **Nguồn:** `experiments/qlab_docs/RESULTS_V17.md` (E03), `results_v17.json`, 11/12/2026 10:45 UTC. Ô: Q4B W3/W2, Q17B W3, Q25 W3 s0 / W2, L8 W3/W2; Llama B = [128, 252) (QL-A66).
- **Số liệu:** chọn − tier trên B lớn nhất +0,0006 (q25-w3 s0); nhỏ nhất −0,359 (q4b-w2 s0). Seqnorm − tier: L8 W2 s0 +0,192 [CI +0,150; +0,234] (tái lập V17-N1/V16), q25 W2 s0 +0,043, s1 +0,035, q4b W2 s2 +0,025; bộ chọn ở các ô đó lấy tier hoặc b25 và lấy lại hết.
- **Đọc:** khớp dự đoán P1–P2 đã đăng ký (`PROTOCOL_V17_W1.md`): không β cố định nào đạt cả hai gate; chọn trên dữ liệu calibration tách riêng thì đạt. Ở W2 lỗi theo β không đơn điệu (L8 W2 s0: b25 +0,07, b50 +0,21, b75 +0,04, b100 +0,19) — đúng kiểu proxy finite-bit không trung thực, không phải hiệu ứng mượt của β.
- **Giới hạn:** W1 chưa xong (q25 W3 s1/s2, L32 đang chạy); một tập B C4 duy nhất; chưa Holm toàn bộ; tập final (doc ≥ 2000) chưa chạm.

### V17-A3 — E04 can thiệp xác nhận cơ chế "một vài chuỗi năng lượng lớn" (sơ bộ, 6/18 job c)
- **Nguồn:** `experiments/qlab_docs/RESULTS_V17_W2.md`, `results_v17_w2.json` (11/12/2026 13:00 UTC). Mọi so sánh với tier của cùng job (tier trùng bit-exact với tier W1), B = C4-val [128,256), Holm trong job.
- **Số liệu (B − tier, nats):** Q4B W3 s0 (Δ_dec 2,85): drop1 −0,083, drop4 −0,102 [−0,115; −0,093], droprand4 −0,0003 [−0,003; +0,002], dup1 +0,018 [+0,016; +0,020] (seqnorm W1: −0,104). Q4B W3 s1: drop1 −0,018, drop4 −0,015, droprand4 +0,002, dup1 +0,010. Q4B W2 s0: drop4 −0,321, droprand4 −0,009 (ns), dup1 +0,041.
- **Đọc:** bỏ 1–4 chuỗi T lớn nhất lấy lại gần hết lợi ích của seqnorm; bỏ 4 chuỗi ngẫu nhiên không làm gì; nhân đôi chuỗi lớn nhất làm tệ đi. Đúng dấu dự báo của H-E04 (Prop 1). Cơ chế: lỗi pooled ở các ô này do vài chuỗi năng lượng lớn kéo hướng Fisher, không phải nhiễu đều.
- **Ứng viên E10 sơ bộ:** cắt năng lượng (trimT90, clipT4med) đạt keep ở Q25 W3 s0 (+0,0014 / 0,0000, ns) và regain ở Q4B W3 s0/s1, W2 s0; Q4B W2 s2 hơi tệ (+0,010 / +0,012, ns). coordmed và trimmean10 thua rõ ở Q25 (+0,023 / +0,010). dirmed thua ở Q4B W2 s1/s2.
- **Giới hạn:** mới 6 job (Q4B ×5, Q25 ×1); chưa có L8 và Q25 W2; chưa so với bộ chọn β trên A cùng ô. Kết luận E10 chờ đủ 18 job.

### V17-A4 — E11: toàn bộ thất bại của seqnorm ở L8 W2 s0 (V17-N1) là phần finite-bit, không phải lỗi estimator
- **Nguồn:** `experiments/qlab_docs/RESULTS_V17_W2.md` (E11), job `v17-e11-l8-w2g64-s0`, `v17-e11-l8-w3g128-s0` (11/12/2026 13:55 UTC). W(α) = W_fp + α(W_q − W_fp), cùng phương án và E; d(α) = NLL_seqnorm − NLL_tier trên B (252 window).
- **Số liệu L8 W2 s0:** d(0,125) −0,0003; d(0,25) −0,0018; d(0,5) −0,0026; d(0,75) +0,0175; d(1) **+0,1923** (= V17-N1, tái lập bit-exact). Fit c1·α + c2·α² trên α ≤ 0,5 dự báo d(1) = −0,0045; **phần dư +0,197 [CI95 +0,151; +0,242]**. L8 W3 s0: phần dư −0,0058 [−0,0117; −0,0006].
- **Đọc:** trong vùng nhiễu nhỏ (α ≤ 0,5) seqnorm đúng là tốt hơn tier như proxy bậc hai dự báo; chênh lệch +0,19 nats chỉ xuất hiện khi α → 1, tức do tương tác bậc cao giữa các hàng lượng tử 2 bit. Ở W3 phần dư nhỏ hơn ~34 lần. Khớp H-E11 (đăng ký trước): W2 vi phạm proxy mạnh hơn W3 và phần dư giải thích V17-N1.
- **Hệ quả:** gate cho W3 cần một guard finite-bit (đo trực tiếp NLL ở α = 1 trên A, như bộ chọn V17-A2) thay vì cải tiến estimator; M3 / FAR (đo finite difference thật) được ưu tiên ở W2-bit. Chờ E11 Q4B (s0/s1, W2/W3) để kiểm tra trên họ thứ hai.
- **Cập nhật V17-A4 (14:52 UTC, đủ 6 job E11, 2 họ):** |phần dư finite-bit| ở W2: L8 s0 **0,197**, Q4B s0 0,120, Q4B s1 **0,053**; ở W3: L8 s0 0,006, Q4B s0 0,025, Q4B s1 0,0006 (CI chứa 0). Đảo dấu kết luận (proxy bậc hai nói seqnorm tốt hơn, thật thì tệ hơn) xảy ra ở 2/3 ô W2 (L8 s0: dự báo −0,005 → thật +0,192; Q4B s1: dự báo −0,046 → thật +0,007) và 0/3 ô W3. **H-E11 xác nhận trên 2 họ:** W2 vi phạm proxy mạnh hơn W3 (trung vị |phần dư| 0,120 vs 0,006, ~20×), và phần dư giải thích các ô seqnorm thua. Ở W3 proxy bậc hai đủ dùng; ở W2 cần guard đo NLL thật (bộ chọn trên A / FAR).

### V17-A5 — DARQ trên CPU (15 ô W3, 5 họ): xếp hạng ứng viên bằng UCB proxy trên tập fit độc lập giảm chi phí eval mà giữ phần lớn lợi ích; không thắng bộ chọn trên A
- **Nguồn:** `experiments/analysis/v17/darq_cpu.py`, `darq_cpu.json` (11/12/2026 15:40 UTC). Ứng viên = β {.25,.5,.75,1} + MoM8, cùng E; điểm = max_β q95 bootstrap theo chuỗi của ΔJ_β(a)/J_β(tier) trên dump C4 độc lập (`c4_multi_s{1000+seed}`), không dùng NLL; tier luôn giữ làm phương án dự phòng.
- **Số liệu (B − tier, trung bình 15 ô; tệ nhất; số lần eval mỗi ô; % lợi ích của oracle trên B):** DARQ-K1 −0,0080; +0,0040; 0; 66%. DARQ-K2 −0,0101; +0,0003; 2,3; 84%. DARQ-K3 −0,0111; +0,0003; 3,2; 92%. Bộ chọn trên A (V17-A2) −0,0117; +0,0006; 6; 97%. Oracle −0,0121.
- **Đọc:** proxy UCB đủ tốt để lọc ứng viên ở W3 (K2: 84% lợi ích với ~40% số lần eval, không ô nào thua quá +0,0003). Gate PDF M1 ("phải thắng bộ chọn đơn giản") **không đạt**: bộ chọn trên A tốt hơn, chỉ đắt hơn ~2,6 lần eval. Chưa kiểm tra được ở W2 (W2-job không có dump) — đúng chỗ V17-A4 cho thấy proxy sai chiều, nên DARQ-K1 không được dùng ở W2.
- **Hệ quả W3:** phương pháp đề xuất = bộ chọn trên A (eval NLL thật), có thể dùng DARQ-K2/K3 làm bộ lọc rẻ khi số ứng viên lớn (FAR, nhiều ngân sách).

### V17-A6 — E05: lợi ích seqnorm (β = 1) không mất đi khi tăng số chuỗi calibration 32 → 2048; pooled (β = 0) cỡ nhỏ mới là thứ hại
- **Nguồn:** `RESULTS_V17_W2.md` (E05), `results_v17_w2.json`, 10 job `v17-e05-{q4b,l8}-s0..4` (11/12/2026 16:00 UTC). Mỗi seed dùng dump C4 độc lập `c4_multi_n{32,128,512,2048}_s{1000+s}`; so với tier của cùng job trên B.
- **Số liệu (B − tier, trung bình 5 seed; số seed tốt hơn / tệ hơn có ý nghĩa sau Holm):** L8 W3: b100 n32 −0,0034 (2/0), n128 −0,0053 (2/0), n512 −0,0090 (5/0), n2048 −0,0081 (3/0, max −0,0005); b0 n32 **+0,0080 (0/3)**, n128 +0,0006 (2/1), n2048 −0,0012 (1/0). Q4B W3: b100 −0,037 → −0,040 ở mọi n (3–4 seed tốt hơn, 0 tệ hơn); b0 −0,031 → −0,036 (1 seed tệ hơn ở mỗi n).
- **Đọc:** b100 không bao giờ tệ hơn có ý nghĩa ở 40 ô (n × seed × họ); ở L8 lợi ích tăng theo n rồi bão hoà (~−0,009 từ n = 512). Lợi ích của seqnorm vì vậy không phải hiện tượng mẫu nhỏ; ngược lại pooled ở n = 32 tệ hơn tier ở 3/5 seed L8 — chuẩn hoá theo chuỗi giảm phương sai đúng như Prop 1 dự báo.
- **Giới hạn:** chỉ W3; 2 họ; với W2 xem V17-A4 (finite-bit lấn át).

### V17-A7 — E08 (giai thừa calib × eval): khớp miền calibration quan trọng hơn β; trong cùng miền, β = 1 thường không thua
- **Nguồn:** `RESULTS_V17_W2.md` (E08), 18/18 job `v17-e08-{q4b,l8,q25}-{hc4,hwt}-s*`. hc4: tier calib C4, ứng viên calib WikiText-2; hwt: tier calib WikiText-2, ứng viên calib C4 và WikiText-2 β = 1. Eval luôn trên C4 B.
- **Số liệu (B − tier, trung bình seed):** hc4 → WikiText: L8 b0 +0,011 / b100 +0,004, Q25 +0,008 / +0,007 (3/3 seed tệ hơn có ý nghĩa), Q4B −0,021 / −0,033 (ngoại lệ). hwt → C4: L8 b0 −0,012 / b100 −0,017, Q25 −0,010 / −0,011, Q4B b0 +0,026 (một seed +0,109) / b100 **−0,022 (3/3 tốt hơn)**. Cùng miền WikiText, b100 − tier: L8 −0,011, Q4B −0,011, Q25 −0,001 (ns).
- **Đọc:** đổi miền calibration về đúng miền eval lấy được 0,01–0,02 nats, cỡ bằng hoặc lớn hơn lợi ích của β. β = 1 không tệ hơn tier trong cùng miền ở cả 3 họ và sửa được ô pooled hỏng của Q4B (+0,109 → −0,013). Q4B tốt lên cả khi calib WikiText: lỗi của tier C4 trên Q4B là lỗi estimator (V17-A3), không phải lỗi miền.

### V17-A8 — E09 (ngân sách bit ±): lợi ích/thiệt hại của β lớn nhất ở ngân sách chật và co về 0 khi ngân sách rộng
- **Nguồn:** `RESULTS_V17_W2.md` (E09), 12 job `v17-e09-{q4b,l8}-*` (s0). Ngân sách W3 −0,35 / +0,25 / +0,5 / +1,0 bit, W2 +0,15 / +0,4.
- **Số liệu (B − tier, b100 / mom8):** Q4B W3: −0,35 bit −0,333 / −0,322; +0,25 −0,036 / −0,033; +0,5 −0,013 / −0,011; +1,0 +0,001 / +0,0003. Q4B W2 +0,15 −0,358 / −0,374, +0,4 −0,361 / −0,355. L8 W3: mọi ngân sách |d| ≤ 0,012. **L8 W2 +0,15: b100 +0,112, b25 +0,075 (tệ hơn có ý nghĩa), mom8 −0,0007**; +0,4: mọi ứng viên ≤ +0,010 (ns).
- **Đọc:** biên quyết định co lại khi ngân sách tăng (ít hàng phải xuống 2 bit) nên mọi estimator hội tụ về cùng phương án. Ở ngân sách chật, chiều ảnh hưởng theo họ: Q4B lợi lớn, L8 W2 hại lớn (đúng vùng finite-bit của V17-A4). MoM8 là ứng viên duy nhất không thua có ý nghĩa ở cả 12 ô → nên có trong tập ứng viên của bộ chọn trên A. Gate "dự báo regret vs Spearman ≥ 15%" chưa tính (cần phân tích decision-margin riêng).

### V17-A9 — E18: phân bổ tier (row Fisher × E GPTQ, knapsack {2,3,4}) tổng quát sang 3 họ mới, không chỉnh gì
- **Nguồn:** `experiments/results/v17-h-*` (18 ô: Mistral-7B-v0.3, Qwen2.5-7B, Llama-3.1-8B × W3g128/W2g64 × seed 0–2). Kiểm bằng paired cluster bootstrap trên B, Holm trên 18 ô.
- **Kết quả:** tier tốt hơn GPTQ đồng đều có ý nghĩa ở **18/18 ô** (p_Holm = 0,002 ở mọi ô). GPTQ − tier trên B trung bình:
  - W3: +0,033 nats (từng ô +0,020 … +0,054)
  - W2: +0,315 nats (+0,145 … +0,72)
- **Quy tắc:** tier là anchor an toàn trên họ mới. Bộ chọn β chỉ là lớp tinh chỉnh nhỏ bên trên (xem V17-N6).

### V17-A10 — H-E02: Δ_dec dự báo "seqnorm thắng tier trên A" tốt hơn ESS và top-1 mass; đạt gate đã đăng ký nhưng **không tổng quát sang họ mới**
- **Nguồn:** `experiments/qlab/analyze_v17_e02.py` → `experiments/results_v17_e02.json` (tính 12/12/2026 trên 75 ô E03 trong `results_v17.json`, gồm cả ô E18). Mục tiêu g = NLL_A(tier) − NLL_A(seqnorm); dự báo chỉ dùng dữ liệu fit.
- **Số liệu (Spearman với g; AUC cho g > 0):**
  - Gộp 75 ô: Δ_dec 0,58 / 0,71; 1/ESS 0,37 / 0,60; top-1 mass 0,35 / 0,60.
  - Theo họ: Q4B 0,95 (đối chứng 0,68); Q25 0,93 (0,26); L8 −0,29 (−0,24).
  - Họ mới E18: M7 **−0,54** (đối chứng +0,24); L31 0,03; Q7 0,03.
- **Gate H-E02** (Δ_dec thắng cả hai đối chứng ở ≥ 2 họ): **đạt theo chữ** (Q4B, Q25; L31/Q7 chỉ hơn sát 0).
- **Đọc:** Δ_dec là chỉ báo tốt ở họ Qwen có chuỗi năng lượng lớn (đúng cơ chế V17-A3). Ở Llama và họ mới thì không mang thông tin, thậm chí ngược dấu ở Mistral. Không dùng được làm "decision law" tổng quát. Khớp V17-N6: chọn trên A bằng NLL thật vẫn cần thiết.
- **Giới hạn:** tính hồi cứu sau khi đã thấy dữ liệu (protocol đăng ký trước nhưng phân tích chạy muộn). Ô cùng họ không độc lập (cùng chuỗi calib theo seed). H-E02b (phép chiếu Cov(T,u) lên contrast) vẫn chưa tính.

