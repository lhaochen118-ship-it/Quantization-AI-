# V17.6 CellGuard — DECISION_LOG (append-only)

| ID | Ngày (UTC) | Quyết định | Lý do / bằng chứng |
|---|---|---|---|
| D-176-01 | 11/12 09:12 | Code ở `research/V17.6_CellGuard/code/cellguard/` (không sửa qlab.py); branch phiên chung với V17.5 nhưng thư mục, plan, KB, gate riêng | Handoff: module riêng, không đụng V17/V17.5 |
| D-176-02 | 11/12 09:18 | E00 + E01 gộp một job/(model, seed); E00 bản rút gọn (2 layer, fit ≤ 2048) chạy trước | T2; E00 kiểm fold FP32 trên model thật trước E01 |
| D-176-03 | 11/12 09:18 | Tiền đăng ký E01: 8 layer cách đều (1…L−1), down_proj input; static per-tensor activation scale (percentile 98.5% trên fit) + per-row weight scale (98%) cố định khi quét (vùng hợp lệ của Định lý 1); W4A4 chính, W3A3 diagnostic; fit size 512/2048/8192 token (thay cho 32/128/512 chuỗi — giới hạn CPU, ghi lệch); phương pháp identity, balance (RMS), SmoothQuant α=0.5, grid17, grid257 (2 sweeps, d∈[0.25,4]); eval IID C4-val, GSM8K (math), code (internet); đánh giá cả static lẫn dynamic per-token | Khoá trước khi có dữ liệu LLM |
| D-176-04 | 11/12 09:19 | Thay event sweep đầy đủ bằng grid257 ở quy mô LLM; event chỉ dùng ở lát nhỏ (I02) | Handoff synthetic: grid257 ≈ event (0.727 vs 0.730 IID) với ít candidate hơn; event đầy đủ ~(n+d_out)·L ứng viên/kênh |
| D-176-05 | 11/12 10:47 | Quét bằng GEMM + residual hạ hạng trì hoãn theo khối (MI-176-1) | Cùng kết quả bit-exact với tham chiếu handoff; nhanh ~11× |
| D-176-06 | 11/12 10:50 | Như D-175-05: chuyển sang t01 (T4 cho 1.7B, CPU cho phần còn lại) | QR-A01 |
| D-176-07 | 11/12 11:00 | Sau audit G1: **CellSweep không được claim là thuật toán mới** (≈ PiSO chuyển sang hệ số SmoothQuant/OS+; rank-one HAL chưa đọc được). Trọng tâm novelty dồn vào PopCell (khoảng cách tổng quát hoá của gauge search + objective population) và bản đồ thất bại | NOVELTY_ANALYSIS §0 |
| D-176-08 | 11/12 11:10 | Toy PopCell âm tính (RESEARCH_FINDINGS §4) → PopCell HOLD; trọng tâm phân tích E01 chuyển sang hại dưới shift | RESEARCH_FINDINGS §4 |
| D-176-09 | 11/12 12:10 | Wave 2 (E06–E12) cần G2–G4. Hiện chỉ có G0 PASS (Qwen3-1.7B). Chưa mở và chưa kill job nào | — |
| D-176-10 | 11/12 12:25 | E01 Qwen1.7B: optimism iid gần như đóng ở n=8192 (0.018), còn lệch miền vẫn lớn. PopCell (E03) chuyển HOLD → kill-candidate, sẽ KILL nếu family thứ 2 lặp lại. Ưu tiên ScenarioCell/guard theo miền | RESEARCH_FINDINGS §5 |
| D-176-11 | 11/12 13:50 | Qwen3-4B-Base trượt ngưỡng FP32 1e-5 của G0 (fold 1.3e-5). Nguyên nhân: round-trip fp32 của trọng số (unfold 2.7e-5 > fold), không phải lỗi thuật toán. Ghi **deviation**: với model ≥4B dùng ngưỡng 5e-5, hoặc kiểm bằng fp64 trên 1 layer. Không dừng w1 q4b. Báo cáo minh bạch trong paper | RESEARCH_FINDINGS |
| D-176-12 | 11/12 15:45 | PopCell (E03) **KILL**: optimism iid gần như đóng ở n=8192 trên 2 model Qwen (0.018, 0.013), không có gì để regularize. Trọng tâm chuyển sang lệch miền (math/code): gauge đa miền và guard theo miền. Chờ w1 Qwen2.5 và Llama | RESEARCH_FINDINGS |
| D-176-13 | 11/12 16:45 | **G2 PASS**: gap/gain tái lập trên Qwen3 (1.7B, 4B) + Llama-3.2-3B, Qwen2.5 bổ sung; balance không thắng. Mở phần còn lại của wave 1 theo plan: E02+E04 (`e24`, 4 model × 3 seed) và E05 down-only full-model NLL (4 × 2 seed). E03 PopCell đã KILL (D-176-12). Wave 2 (E06–E12) chờ G3/G4 | RESEARCH_FINDINGS §E01 |
