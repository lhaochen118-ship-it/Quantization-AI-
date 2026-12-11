# V17.6 — NEXT_ACTIONS
1. Khi E00 xong: G0 (fold rel-L2 FP32, BF16) → w1 tự đẩy. 
2. `analyze_v176.py`: optimism theo (method, n_fit, bits, layer, model), shift ratios, static vs dyn, CI theo layer/seed.
3. E03 PopCell: HOLD (toy §4: LCB/smooth/cross-fit không thắng emp). Chỉ mở nếu E01 LLM có optimism iid có ý nghĩa trên ≥2 families; ưu tiên phân tích hại dưới shift (math/code).
4. Đọc được HAL rank-one (đã mở hal.science) → cập nhật NOVELTY_ANALYSIS.
