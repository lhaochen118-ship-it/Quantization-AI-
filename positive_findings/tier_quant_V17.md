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
