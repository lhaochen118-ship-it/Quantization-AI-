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
