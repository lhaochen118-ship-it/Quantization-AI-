# V17.5 — MATHEMATICAL_INSIGHTS (append-only)

## MI-175-0 (kế thừa handoff) Phân rã chính xác
Với tile T có Key lượng tử K̂_T, mọi hàng query: `ŷ − y = B_T ΔV − R`, `R = (A − B)V`. Không Taylor. ||e||² = ||B_TΔV||² + ||R||² − 2⟨B_TΔV, R⟩. Mệnh đề 1 (trần chiếu ρ), 2 (phản ví dụ tanh: không V cố định nào bù mọi query khi k'≠k), 3 (bound tam giác) — xem `../../handoff/V17.5_V17.6_combined/V17.5/plan_text_extract.txt` §03.

## MI-175-1 (mới, 11/12, đã kiểm số học `test_centered_rest_identity`) — R chỉ "thấy" V_T căn giữa theo trung bình ngữ cảnh còn lại
Đặt m_A = A_T·1 (khối lượng attention của tile), ȳ(q) = A_~T V_~T / (1 − m_A) (trung bình value của phần còn lại, phụ thuộc query).
Vì B_~T = A_~T · (1 − m_B)/(1 − m_A):
  `R(q) = (A_T(q) − B_T(q)) · (V_T − 1 ȳ(q)ᵀ)`.
Hệ quả:
1. Key error chỉ gây sai số qua V_T **trừ đi ȳ(q)**; nếu V_T ≈ ȳ(q) (tile "giống" ngữ cảnh) thì R ≈ 0 bất kể Key sai bao nhiêu.
2. Bù bằng ΔV cố định cần `B_TΔV ≈ (A_T − B_T)V_T − (m_A − m_B) ȳ(q)`. Số hạng thứ hai phụ thuộc query qua ȳ(q) (trung bình của token **khác** tile) — không mã Value nào của tile mã hoá được ȳ(q) cho mọi q. Đây là một **vật cản chuyển giao** cụ thể, mạnh hơn phản ví dụ tanh: ngay cả khi phân phối attention trong tile chuyển giao hoàn hảo, độ phân tán của ȳ(q) theo query giới hạn phần bù.
3. Dự đoán kiểm được (H175-5): tỷ lệ bù liên tục chuyển giao (S_cont/SK trên future) tăng theo ||Cov_q ȳ(q)|| / ||Var V_T|| và theo |m_A − m_B|. Query tương lai xa (ngữ cảnh khác) ⇒ ȳ dịch ⇒ chuyển giao kém hơn near.
4. Gợi ý phương pháp (ý tưởng I31, chưa kiểm novelty): phần (m_A − m_B)ȳ(q) là lỗi "khối lượng" — một hiệu chỉnh logit vô hướng per-tile (bias log-mass) có thể triệt tiêu m_A − m_B trung bình; chồng lấn với score-space correction của HeadQ → phải audit trước.

## MI-175-2 (mới) Tách biến theo kênh value
`||B_TΔV − R||²_F = Σ_j ||B_T ΔV[:,j] − R[:,j]||²`: bài toán mã V tách rời theo kênh value (mỗi cột là một bài toán box-integer least squares n=B biến, ma trận B_T). Coordinate descent theo token cập nhật đồng thời mọi kênh mà vẫn chính xác (không xấp xỉ Jacobi). Đã dùng trong `solve.cd_search` (batched theo (KV head × tile)).
Hệ quả cho lattice gap (I03): exact search chỉ cần trên từng cột độc lập (B biến, 3 mức) → kiểm oracle bằng sphere decoding ở B nhỏ là khả thi.

## MI-175-3 (thực nghiệm, 11/12): điều kiện lợi end-to-end
- Phần bù khả dụng xấp xỉ min(‖R‖, khả năng biểu diễn của lưới V). Lấy err = B_T ΔV − R: có lợi khi ‖R‖ lớn (key thô) và ΔV có đủ hướng hợp lệ để chiếu R lên (step_V nhỏ).
- **Dự đoán kiểm được:**
  - Lợi ích ΔNLL tăng khi R lớn so với step_V.
  - Ở K2V3 có lợi; ở K3V3 và K2V2 không có lợi (đã quan sát trên Qwen3-1.7B).
  - K2V4 sẽ có lợi lớn hơn K2V3.

## MI-175-4 (thực nghiệm, 11/12): NLL end-to-end bị chi phối bởi lỗi đọc của query xa
- Trọng số của một tile trong NLL tỉ lệ với số query đọc nó, xấp xỉ T − e, và đa số là query xa.
- Proxy prefix (64 query của chính tile) overfit vào query gần.
- Dự đoán: sign(ΔNLL) ≈ sign(ratio_far − 1). Khớp 9/9 ô (3 model × 3 bit-pair) đã có.

## MI-175-5 (thực nghiệm + giả thuyết, 12/12): bù theo proxy trung bình đổi readout nhọn lấy readout khuếch tán
- **Quan sát (E05):**
  - NIAH K2V2: các ca bất đồng là 4–0 bất lợi cho ckvc_mix (3 ở depth 0.9, 1 ở 0.1). Output là câu diễn đạt lại trơn tru thay vì đúng chuỗi số.
  - GSM8K K2V2 +6.3 pp; NLL wiki ở seed 0/1 −0.009 (nhưng đảo dấu ở seed 100).
- **Giả thuyết:** objective ||B ΔV − R||² có trọng số theo phân bố proxy (prefix + dictionary + key-probe). Nó tối ưu sai số trung bình của các readout khuếch tán. Với một query truy xuất, attention dồn vào 1 token, nên readout = V của token đó. Mọi thay đổi mã V của token này để bù cho query khác sẽ trực tiếp làm hỏng readout nhọn.
- **Hệ quả:**
  - Muốn không hại truy xuất thì phải đóng băng các token có attention đỉnh cao.
  - Nhưng E05g-dev cho thấy làm vậy đóng băng 43–99.6% token, tức gần như mất toàn bộ phần bù.
  - Vậy đánh đổi này là **nội tại**, không sửa được bằng ngưỡng.
- **Kiểm được:** chỉ bù trên head có entropy attention cao (NEXT_ACTIONS 3).
