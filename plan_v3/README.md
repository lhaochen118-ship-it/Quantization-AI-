# Plan V3 — dither KV trên mô hình lai

| File | Nội dung |
|---|---|
| [`PLAN_V3.md`](PLAN_V3.md) | Kế hoạch: giả thuyết H1–H8, gate G0–G4, sóng W0–W5, ngân sách 30 GPU-h, tài khoản |
| [`KNOWLEDGE_BASE.md`](KNOWLEDGE_BASE.md) | Toàn bộ kết quả, quy ước, kinh nghiệm vận hành, lỗi và hướng đi của phiên V1→V2 |
| [`DECISION_LOG_V3.md`](DECISION_LOG_V3.md) | Nhật ký quyết định V3 |
| [`candidate_models.json`](candidate_models.json) | Mô hình ứng viên đã xác minh trên HF + hình học attention (head_dim, KV heads, tỉ lệ lớp attn) |

Trạng thái: **chưa chạy**. Bước tiếp theo: W0 (CPU) — đọc toàn văn prior-art (G0), bảng hỗ trợ transformers/wheel, sửa autoround-2b.
