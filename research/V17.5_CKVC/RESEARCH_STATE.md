# V17.5 CKVC — RESEARCH_STATE (cập nhật 2026-12-11 09:30 UTC)

**Câu hỏi trung tâm:** sai số Key đã lượng tử hoá có thể được bù bằng chọn mã Value hợp lệ (cùng lưới, cùng bytes) đến mức nào,
có chuyển giao tới query tương lai không, và khi nào phải từ chối bù?

| Gate | Trạng thái | Bằng chứng |
|---|---|---|
| G0 admission | ĐANG CHẠY (E00 ×3 model trên CPU Kaggle) | unit test 6/6 xanh cục bộ (identity chính xác, CD đơn điệu + hợp lệ, suffix invariance, pack roundtrip); tiny-model smoke parity 1.9e-7 |
| G1 cơ chế | CHƯA | chờ E01–E03 (job `v175-w1-*`, phụ thuộc E00) |
| G2 guard | CHƯA | |
| G3 end-to-end | CHƯA (E04/E05 chưa viết, chỉ mở khi E02 có tín hiệu) | |
| G4 novelty & systems | ĐANG audit full-text prior art | `LITERATURE_REVIEW.md`, `NOVELTY_ANALYSIS.md` |

**Đã có:** synthetic diagnostic của handoff tái lập (2400 dòng, sai khác tối đa 1.1e-16 do BLAS). Phát hiện toán học MI-175-1 (R chỉ phụ thuộc V_T căn giữa theo trung bình ngữ cảnh còn lại phụ thuộc query) — xem `MATHEMATICAL_INSIGHTS.md`.
**Job:** xem `EXPERIMENT_REGISTRY.csv` và `../ops/state_anon.json`. Model wave 1: Qwen3-1.7B-Base, Qwen3-4B, Llama-3.2-3B-Instruct (unsloth mirror). Llama-3.1-8B-Instruct dời sang GPU (chưa stage).
