# V17.5 CKVC — RESEARCH_STATE (cập nhật 2026-12-13 02:30 UTC, trạng thái cuối của khung chat 11–13/12)

**Kết luận:** CKVC (bù mã Value hợp lệ, cùng số byte, theo proxy nhân quả) giảm lỗi attention output, và cơ chế chuyển giao đã được hiểu rõ (MI-175-1, MI-175-4). Nhưng ở K2V2 **không có lợi ích downstream bền vững**:
- NIAH −6.5 pp;
- lợi NLL wiki đảo dấu trên seed mới;
- guard truy xuất không đạt.

Claim thu hẹp. **Đề nghị dừng chi GPU** (D-175-20).

| Gate | Trạng thái | Bằng chứng |
|---|---|---|
| G0 admission | PASS 3/3 | E00 |
| G1 cơ chế | PASS họ Qwen; Llama chỉ ở K2V3; E07 KILL | D-175-11 |
| G2 guard nhân quả | KILL | D-175-08 |
| G3 end-to-end | NLL: Qwen PASS, Llama sửa được bằng ckvc_mix; task: K2V2 DEFER (NIAH giảm), K2V3 HOLD | D-175-16/18 |
| G3b guard truy xuất (E05g) | KHÔNG τ nào đạt trên dev; không chạy test | D-175-20 |
| G4 novelty | objective trùng Attention Matching §3.2; đóng góp = rời rạc zero-rate + chuyển giao + bản đồ thất bại | NOVELTY_ANALYSIS |

**Job:** không còn job nào. Tổng ≈ 102 GPU-h (`GPU_RESOURCE_LEDGER.csv`).
**Tổng kết + hướng tiếp:** `../FINAL_REPORT_V17.5_V17.6.md` §1.
