# V17.6 CellGuard — RESEARCH_STATE (cập nhật 2026-12-11 09:30 UTC)

**Câu hỏi trung tâm:** tối ưu chính xác objective calibration trên gauge rời rạc (fold d vào up/down) có tổng quát hoá không; nếu không,
objective population-aware / robust có sửa được khoảng cách calibration mà không cần mixed precision?

| Gate | Trạng thái | Bằng chứng |
|---|---|---|
| G0 FP parity + split hash | ĐANG CHẠY (E00 ×4 model trên CPU Kaggle) | unit test 4/4 xanh; tiny Qwen3 fold rel-L2 1e-7 (FP32), bf16 MLP 4.5e-3 |
| G1 prior-art audit | ĐANG (full-text PiSO / rank-one / LET …) | `LITERATURE_REVIEW.md` |
| G2 gap tái lập ≥2 families | CHƯA (E01 `v176-w1-*`) | |
| G3–G6 | CHƯA | |

**Đã có:** synthetic diagnostic tái lập bit-exact (960 dòng). Thuật toán quét tọa độ nhanh: d giống hệt bản tham chiếu handoff
(sai khác 0), nhanh ~11× nhờ GEMM + cập nhật residual hạ hạng trì hoãn theo khối (MI-176-1).
**Model wave 1:** Qwen3-1.7B-Base, Qwen3-4B-Base, Qwen2.5-3B, Llama-3.2-3B (unsloth mirror).
