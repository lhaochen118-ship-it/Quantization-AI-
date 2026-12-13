# V17.6 — REVIEWER_CRITIQUE

| # | Reviewer | Phản biện | Mức | Bằng chứng | Hướng xử lý |
|---|---|---|---|---|---|
| R1 | Novelty | "CellSweep là PiSO/OS+/rank-one" | Cao | Audit G1 xác nhận gần như đúng | Không claim thuật toán; dùng làm công cụ đo |
| R2 | Quantization | "Static per-tensor W4A4 là chế độ yếu; ai dùng thật?" | Cao | E01 đo cả dynamic per-token | Báo cả hai strata; E07 thêm per-group/NVFP4 |
| R3 | Methodology | "Overfitting calibration là đã biết (AWQ, OS+)" | TB | AWQ §5.3 có shift test nhưng không đo gap của search | Định lượng gap theo resolution & n, objective population có kiểm chứng |
| R4 | Baselines | "Phải so OmniQuant/FlatQuant/SpinQuant chính thức" | Cao | chưa | E06 sau G3 |
| R5 | Downstream | "MSE layer không → NLL" | Cao | chưa | E05 full-model NLL |

## Cập nhật 13/12
| # | Trạng thái | Bằng chứng mới | Việc còn lại |
|---|---|---|---|
| R1 | Đã xử lý | Claim chuyển sang "objective-driven gauge bổ sung rotation" | — |
| R2 | Một phần | E07 all-linear; W4A4 tĩnh sập ở mọi phương pháp (NF-176-4) | per-group / NVFP4 / per-token (NEXT_ACTIONS 2) |
| R3 | Đã xử lý | Optimism iid đóng ở n = 8192; PopCell KILL | — |
| R4 | Một phần | lrot / flat / omni **lite** (E06c, E07b, E12) | Bản chính thức SpinQuant / FlatQuant / QuaRot / OmniQuant |
| R5 | Đã xử lý | E05d / E06 / E07 / E12 NLL toàn model; E10 downstream | — |
| R6 (mới) | Mở | "Held-out chỉ 2 model 7B" | Thêm model 8–70B |
| R7 (mới) | Mở | "Không có tăng tốc" | Kernel thật (NEXT_ACTIONS 3) |
| R8 (mới) | Mở | "Giữ FP 1 lớp là gian lận bit" | Báo chi phí bộ nhớ (1 down_proj / L lớp); ablation k = 0 / 1 / 2 đã có |
