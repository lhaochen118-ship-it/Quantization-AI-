# PROTOCOL V17 — Wave 2 (đăng ký trước khi có kết quả W2)

_Lập 11/12/2026 ~12:00 UTC, trước khi đẩy job W2. Kế thừa toàn bộ quy ước của `PROTOCOL_V17_W1.md`:
A = C4-val windows [0,128), B = [128, n) (Llama: n = 252, QL-A66), bootstrap theo cụm 8 window, p có hiệu chỉnh +1,
tập final (C4-val doc ≥ 2000) không chạm tới E23. Plan: `experiments/qlab/plan_v17.json` (id `v17-c-*`, `v17-e05-*`,
`v17-e08-*`, `v17-e09-*`, `v17-e11-*`), sinh bởi `make_plan_v17.py`._

## Cách làm chung
Mọi estimator mới được tính **trong cùng job** từ Fisher theo từng chuỗi của cùng một lần backward
(`fisher_extra`, `qlab.fisher_extra_estimators`), cùng E, cùng bộ giải Lagrange, cùng ngân sách byte. Không cần
upload file plan. Định nghĩa (u_s = z_s / T_s):

| tên | định nghĩa | ý tưởng |
|---|---|---|
| trimT90 | Σ u_s · min(T_s, q90(T)) | I07 cắt năng lượng thô |
| clipT4med | Σ u_s · min(T_s, 4·median T) | I07 |
| coordmed | median theo toạ độ của u_s | I08 đối chứng |
| trimmean10 | trung bình cắt 10% theo toạ độ của u_s | I08/MoM đối chứng |
| dirmed | trung vị hình học (Weiszfeld) của u_s | I08 / E10 |
| drop1, drop4 | Σ z_s bỏ 1 / 4 chuỗi T lớn nhất | E04 can thiệp |
| dup1 | Σ z_s + z của chuỗi T lớn nhất | E04 can thiệp |
| droprand4 | Σ z_s bỏ 4 chuỗi ngẫu nhiên (seed 17) | E04 đối chứng khớp |

## Thí nghiệm và giả thuyết
- **E04 (Q4B/L8/Q25, W2/W3, s0–2; job `v17-c-*`).** H-E04: ở ô có Δ_dec > 1,2 (Q4B s0/s1), drop1/drop4 dịch phương án
  về phía seqnorm (NLL B gần seqnorm hơn tier), droprand4 thì không. Dấu của hiệu ứng phải trùng dấu dự báo
  Cov(T,u) (Prop 1). Không trùng → cơ chế "một chuỗi năng lượng lớn" yếu.
- **E10 / DARQ pool.** H-E10: một estimator bền (dirmed, trimT90, clipT4med, trimmean10) đạt cả hai gate
  (keep ở ô tier thắng, regain ở ô seqnorm thắng) trên ≥ 2 họ model mà không cần chọn trên A. Kill: không estimator cố
  định nào đạt hơn bộ chọn β trên A của W1 (V17-A2).
  DARQ (M1) được tính trên CPU sau đó: ứng viên = {β family, MoM8, các estimator trên}; xếp hạng bằng UCB regret proxy
  từ bootstrap theo document của u_s (dump W1) **không dùng NLL**; so với bộ chọn trên A. Kill theo PDF: không giảm
  regret proxy ≥ 15% trên 2 họ hoặc không thắng bộ chọn trên A.
- **E11 (Q4B s0/s1, L8 s0; W3 và W2; `v17-e11-*`).** W(α) = W_fp + α(W_q − W_fp), α ∈ {0,125; 0,25; 0,5; 0,75; 1},
  cho phương án tier và seqnorm. Phân rã d(α) = NLL_seq(α) − NLL_tier(α) thành c1·α + c2·α² + phần dư.
  H-E11: phần dư tại α = 1 (so với ngoại suy bậc hai từ α ≤ 0,5) lớn ở W2 hơn W3 và giải thích được ô V17-N1
  (L8 W2: seqnorm thua tier dù Δ_dec ≈ 1).
- **E09 (Q4B/L8 s0; W3 + {−0,35; +0,25; +0,5; +1,0} bpw, W2 + {+0,15; +0,4}).** Theo dõi phương án theo ngân sách:
  số hàng đổi tier, đảo chiều, regret thật vs Spearman toàn cục vs biên Lagrange. Gate PDF: cải thiện dự báo regret
  ≥ 15% trên 2 họ.
- **E08 (Q4B/L8/Q25 W3 s0–2).** Giai thừa Hessian {C4, WikiText-2 train} × Fisher {C4, WikiText-2} × {pooled,
  seqnorm}. Báo cáo tương tác và hiệu ứng OOD; không dùng Fisher trên dữ liệu eval.
- **E05 (Q4B/L8 W3, 5 seed).** n = 32/128/512/2048 lồng nhau (cùng seed thì các mẫu đầu trùng nhau). Đo phương sai
  giữa seed và độ dịch theo n cho pooled và seqnorm. Gate: nếu tăng n giải quyết được lỗi ở cùng chi phí thì dừng
  hướng estimator.

## Thống kê
Mọi so sánh là cặp trên B so với tier của cùng job; Holm trong từng thí nghiệm. Kết quả âm được ghi vào
`negative_findings/tier_quant_V17.md`. Ngân sách W2: ~130 GPU-h (64 job), chạy trước 00:00 UTC 12/12.
