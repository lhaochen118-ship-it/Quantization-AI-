# V17.6 — NEXT_ACTIONS (13/12; chờ chủ dự án duyệt trước khi chi GPU)
1. **Baseline chính thức** (bắt buộc cho NeurIPS): SpinQuant (R1/R2 học đầy đủ), FlatQuant, QuaRot (Hadamard), OmniQuant. Mỗi baseline thêm "+cg". ≥ 2 model (Qwen3-4B, Llama-3.2-3B) + Mistral-7B, 2 seed. Ước tính ~32 job RTX × ~8 h.
2. **W4:** per-group activation scale (g = 128), W4A8, W4A4 per-token, rot_cg + GPTQ, MXFP4/NVFP4. Câu hỏi: gauge còn lợi khi scale không còn per-tensor? (NF-176-5 gợi ý là giảm.)
3. **Hệ thống:** gộp gauge offline, đo trên kernel INT8/INT4 thật (CUTLASS/Marlin); báo thời gian calib của coord_scan.
4. **Quy mô:** Llama-3.1-8B, Qwen3-14B, một model ~30–70B; thêm seed cho Llama (phương sai lớn).
5. **OLMo:** kiểm k = 2 và FP ref fp32 trên 1 lớp, để hiểu khoảng cách FP còn lại (−7 pp zero-shot, −21 pp GSM8K).
6. **Downstream E12:** thêm seed 101/102, so cả flat_cg, thêm MMLU.
7. **Lý thuyết:** vì sao gauge đường chéo còn lợi sau phép quay trực giao; định lượng cấu trúc outlier theo kênh mà rotation để lại.
8. **Viết paper:** bảng chính = E12 + E10; ablation = E05d (k), E06 (transform), E07 (phạm vi); giới hạn = NF-176-4…8.
