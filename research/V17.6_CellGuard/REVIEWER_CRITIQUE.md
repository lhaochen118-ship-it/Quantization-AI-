# V17.6 — REVIEWER_CRITIQUE

| # | Reviewer | Phản biện | Mức | Bằng chứng | Hướng xử lý |
|---|---|---|---|---|---|
| R1 | Novelty | "CellSweep là PiSO/OS+/rank-one" | Cao | Audit G1 xác nhận gần như đúng | Không claim thuật toán; dùng làm công cụ đo |
| R2 | Quantization | "Static per-tensor W4A4 là chế độ yếu; ai dùng thật?" | Cao | E01 đo cả dynamic per-token | Báo cả hai strata; E07 thêm per-group/NVFP4 |
| R3 | Methodology | "Overfitting calibration là đã biết (AWQ, OS+)" | TB | AWQ §5.3 có shift test nhưng không đo gap của search | Định lượng gap theo resolution & n, objective population có kiểm chứng |
| R4 | Baselines | "Phải so OmniQuant/FlatQuant/SpinQuant chính thức" | Cao | chưa | E06 sau G3 |
| R5 | Downstream | "MSE layer không → NLL" | Cao | chưa | E05 full-model NLL |
