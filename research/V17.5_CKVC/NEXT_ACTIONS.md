# V17.5 — NEXT_ACTIONS (13/12): không chi GPU nếu chủ dự án chưa chọn hướng mới
1. (Rẻ, không GPU) Viết negative / mechanism note: MI-175-1 (R chỉ phụ thuộc V_T đã căn giữa), MI-175-4 (query xa quyết định NLL), MI-175-5 (đánh đổi khuếch tán / nhọn: NIAH giảm, GSM8K tăng), NF-175-1.
2. Nếu mở lại: bootstrap phân cấp seed × cửa sổ, ≥ 5 seed, kiểm trên seed mới trước khi claim NLL (QR-R02).
3. Ý tưởng chưa thử: chỉ bù trên head có entropy attention cao (khuếch tán), để nguyên head truy xuất. Luật chọn head tiền đăng ký trên dev.
4. So kq_mix (sửa phía Key kiểu SQuat) trên cùng bộ task E05 trước khi khẳng định ưu thế của bù phía Value.
5. Còn treo từ trước: onepass_vs_chunked fp64 trên GPU (1 doc, Qwen3-4B), để tách nhiễu kernel khỏi lỗi code.
