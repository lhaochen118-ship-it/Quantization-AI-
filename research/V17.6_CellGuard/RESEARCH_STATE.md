# V17.6 CellGuard — RESEARCH_STATE (cập nhật 2026-12-13 02:30 UTC, trạng thái cuối của khung chat 11–13/12)

**Claim hiện tại (đã thu hẹp, đã kiểm định tiền đăng ký):** một gauge đường chéo theo kênh, tối ưu đúng hàm mục tiêu lượng tử (coord_scan), áp **sau** rotation (rot_cg), giảm mạnh lỗi còn lại của rotation và của các transform học được trong lượng tử W/A tĩnh per-tensor. Kèm luật giữ FP k = 1 cho một down_proj outlier. Chi phí triển khai ≈ 0 vì gộp được vào trọng số.

| Gate | Trạng thái | Bằng chứng |
|---|---|---|
| G0 FP parity | PASS 4/4 (Qwen3-4B dùng ngưỡng 5e-5, deviation D-176-11) | E00 |
| G1 prior-art | XONG: CellSweep ≈ PiSO, không claim thuật toán | D-176-07 |
| G2 gap tái lập | PASS (≥ 2 họ) | D-176-13 |
| G3 guard theo miền | HOLD (2/4 model); không theo đuổi | D-176-16 |
| G4 NLL toàn model | PASS 4/4 với protocol absmax + k = 1 | D-176-22/23 |
| E06 baseline mạnh | claim độc lập FAIL → claim "bổ sung rotation" PASS 8/8; thắng baseline học được (lite) 8/8 | D-176-25/26/31 |
| E07 toàn bộ linear | W6/W4 16/16, W8 3/4 | D-176-32 |
| E10 downstream | PASS (zero-shot + GSM8K) | D-176-34 |
| E11 độ trễ | gauge gộp được; không claim tăng tốc | — |
| **E12 tiền đăng ký, model mới** | **ĐẠT 2/2** (Mistral −92%, OLMo −26%); W4 phụ TRƯỢT | D-176-36 |

**Job:** không còn job nào chạy hoặc chờ (lần cuối 20:41 UTC 12/12). Tổng ≈ 150 GPU-h (`GPU_RESOURCE_LEDGER.csv`).
**Tổng kết + hướng tiếp:** `../FINAL_REPORT_V17.5_V17.6.md` §2. Việc tiếp: `NEXT_ACTIONS.md`.
