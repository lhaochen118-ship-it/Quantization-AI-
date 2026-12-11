# V17.6 — MATHEMATICAL_INSIGHTS (append-only)

## MI-176-0 (kế thừa handoff) Gauge & cell
SwiGLU: U' = SU, D' = DS⁻¹ (gate giữ nguyên) ⇒ hàm FP bất biến. Với scale lượng tử cố định, loss theo một tọa độ d_j là hằng số từng khúc giữa các breakpoint `d = (k+½)s_a/|X_ij|` hoặc `|W_oj|/((k+½)s_w,o)` (Định lý 1 có điều kiện). Loss = ||R_j||² − 2u(d)ᵀR_j v(d) + ||u||²||v||².

## MI-176-1 (mới, 11/12) Đánh giá mọi ứng viên bằng một GEMM + hiệu chỉnh hạ hạng theo khối
Trong một khối b kênh, residual hiện tại R = R_bs + U_p V_pᵀ (U_p, V_p gồm các cột cũ/mới của kênh đã đổi trong khối, hạng ≤ 2b).
u(z)ᵀR = u(z)ᵀR_bs + (u(z)ᵀU_p)V_pᵀ; thêm lại phần của chính kênh j (R_j = R + u_jv_jᵀ). Cuối khối áp dụng một GEMM n×2b×d_out.
Chi phí mỗi kênh O(K·n·d_out) dạng GEMM thay vì O(n·d_out) cập nhật bộ nhớ rank-1 tuần tự; nhanh ~11× trên CPU (n=8192, d_out=2048), kết quả d **giống hệt** quét tham chiếu (kiểm trên seed handoff). Không đổi toán học, chỉ đổi thứ tự cộng.

## MI-176-2 (mới) Nhóm mã liền kề theo x đã sắp
Với z>0, code(x_ij z / s_a) đơn điệu theo x_ij ⇒ với mọi z, token sắp theo x_j chia thành ≤ 2L+1 đoạn liền kề cùng mã. u(z)ᵀR = s_a Σ_c c·(tổng hàng R trong đoạn c) tính bằng prefix-sum: O((2L+1)·d_out) mỗi ứng viên sau O(n·d_out) tiền xử lý. Hữu ích khi K rất lớn (event sweep đầy đủ: K ~ (n+d_out)·L). Đã viết và kiểm ở phiên bản đầu, rồi thay bằng MI-176-1 (nhanh hơn với K ≤ 257); không còn trong code — viết lại khi cần exact event search (I02/I07).
