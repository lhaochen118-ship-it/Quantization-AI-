# V17.5 — REVIEWER_CRITIQUE (tự phản biện, cập nhật liên tục)

| # | Reviewer | Phản biện | Mức | Bằng chứng hiện có | Cách giải quyết / thực nghiệm |
|---|---|---|---|---|---|
| R1 | Novelty | "Objective chính là Attention Matching §3.2" | Cao | Audit G1: đúng về objective | Nói rõ ngay từ đầu; đóng góp = rời rạc zero-rate + causal + guard + trần/chuyển giao + bản đồ thất bại; so `am_mix` (AM exact-grid) cùng proxy |
| R2 | Quantization | "Sửa phía Key (SQuat-like) cùng bytes rẻ hơn và tốt hơn" (O2) | Cao | chưa | `kq_mix`, `kq_ck_mix` trong E02 (D-175-06); nếu kq ≥ ck thì pivot sang phân tích joint |
| R3 | Methodology | "Dùng query tương lai để fit" | Cao | unit test suffix invariance; oracle tách nhãn DIAGNOSTIC | Giữ; thêm test trên model thật (E04) |
| R4 | Theory | "ρ=1 do full row rank là tầm thường" | TB | ρ_fit được ghi kèm transfer liên tục S_cont | Báo rank/m, held-out transfer; MI-175-1 cho cơ chế thất bại cụ thể |
| R5 | Transformer | "Local MSE không quan trọng; cần NLL/task" | Cao | chưa | E04 streaming NLL (đang viết), E05 RULER/NIAH |
| R6 | Systems | "Encoder overhead / bytes" | TB | byte ledger tile | Đo thời gian encoder/tile; packed kernel E11 |
| R7 | Generalization | "2–3 model nhỏ" | TB | | E07 held-out families sau G2 |

## Cập nhật 13/12
| # | Trạng thái | Bằng chứng mới |
|---|---|---|
| R1 | Chấp nhận | objective = AM §3.2; đóng góp chỉ còn phân tích chuyển giao + bản đồ thất bại |
| R2 | Mở | kq_mix có trong E02 nhưng chưa so trên task E05 |
| R3 | Đã xử lý | suffix invariance test, streaming thật ở E04 |
| R5 | **Phản biện đúng** | NLL / task không bền vững: NIAH giảm, NLL đảo dấu trên seed mới (NF-175-1) |
| R7 | Đã kiểm | E07 KILL; chỉ Qwen đạt G1 |
