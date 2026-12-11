# V17.6 — NEXT_ACTIONS
1. Khi E00 xong: G0 (fold rel-L2 FP32, BF16) → w1 tự đẩy. 
2. `analyze_v176.py`: optimism theo (method, n_fit, bits, layer, model), shift ratios, static vs dyn, CI theo layer/seed.
3. Thiết kế E03 PopCell: objective population cho gauge (cross-fit conditional moments) — chỉ khi E01 tái lập gap trên ≥2 families (G2).
4. Đọc được HAL rank-one (đã mở hal.science) → cập nhật NOVELTY_ANALYSIS.
