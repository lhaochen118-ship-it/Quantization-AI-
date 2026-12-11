# V17.6 — RESEARCH_FINDINGS (append-only)

## §0 Kế thừa (synthetic, handoff; tái lập bit-exact 11/12)
- W4A4 event: fit −51.3%, IID −27.0%, shift +16.4%, tail +5.8% so identity; grid257 ≈ event. ⇒ khoảng cách calibration và hại khi dịch phân phối (chỉ synthetic).

## §1 Toán học / thuật toán
- MI-176-1: quét tọa độ chính xác bằng GEMM + hạ hạng theo khối (×11, bit-exact).

## §2 Prior art (G1, xem NOVELTY_ANALYSIS)
- CellSweep ≈ PiSO áp cho hệ số smoothing ⇒ không claim thuật toán. PopCell: chưa thấy ai xử lý generalization gap của gauge search bằng objective population; láng giềng DRQ/CoreQ cho biến khác.

## §3 LLM (chờ E00/E01)

## §4 Toy PopCell (11/12, CPU Claude, `code/toy/popcell_toy.py`, 24 seed, W4, k=12, n_fit=48)
Tỉ lệ loss so với identity (trung bình 24 seed):

| ước lượng | fit | iid | shift | tail |
|---|---|---|---|---|
| emp (grid257) | 0.491 | 0.728 | 1.126 | 1.056 |
| LCB κ=1 / κ=2 | 0.552 / 0.699 | 0.758 / 0.836 | 1.114 / 1.120 | 1.057 / 1.053 |
| smooth σ=0.05 / 0.10 / 0.20 | 0.508 / 0.524 / 0.544 | 0.722 / 0.712 / 0.739 | 1.099 / 1.162 / 1.278 | 1.060 / 1.064 / 1.096 |
| cross-fit 2 nửa | 0.629 | 0.814 | 1.259 | 1.082 |

- Gap fit→iid lớn (0.49→0.73) nhưng **không ước lượng population đơn giản nào thắng rõ emp**; smooth10 nhỉnh iid (−0.016, chưa có CI) nhưng tệ hơn khi shift.
- Shift/tail > 1 với mọi phương pháp: gauge tối ưu trên fit **làm hại** dưới dịch phân phối → đây mới là hiện tượng đáng giá (ScenarioCell/guard), không phải variance.
- Kết luận tạm: PopCell (dạng regularize variance) = **HOLD**; chỉ mở E03 nếu E01 LLM cho thấy optimism iid lớn và có ý nghĩa. Ưu tiên đo hại-dưới-shift (math/code) trong E01.
