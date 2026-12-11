# V17.6 — RESEARCH_FINDINGS (append-only)

## §0 Kế thừa (synthetic, handoff; tái lập bit-exact 11/12)
- W4A4 event: fit −51.3%, IID −27.0%, shift +16.4%, tail +5.8% so identity; grid257 ≈ event. ⇒ khoảng cách calibration và hại khi dịch phân phối (chỉ synthetic).

## §1 Toán học / thuật toán
- MI-176-1: quét tọa độ chính xác bằng GEMM + hạ hạng theo khối (×11, bit-exact).

## §2 Prior art (G1, xem NOVELTY_ANALYSIS)
- CellSweep ≈ PiSO áp cho hệ số smoothing ⇒ không claim thuật toán. PopCell: chưa thấy ai xử lý generalization gap của gauge search bằng objective population; láng giềng DRQ/CoreQ cho biến khác.

## §3 LLM (chờ E00/E01)
