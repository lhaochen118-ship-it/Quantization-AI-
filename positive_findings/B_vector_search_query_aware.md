# Kết quả dương — Hướng B: vector search query-aware

> Định dạng: [`README.md`](README.md). Tổng: 6 mục.

> Hướng B (biến đổi + cấp phát bit query-aware cho vector quantizer dựa trên phép xoay) qua cổng E1 trên Yandex Text-to-Image 1M (query lệch phân phối): joint_qaware +5 đến +9 điểm recall@10 so với xoay ngẫu nhiên ở 2–4 bit, iso_geomean thắng ở 1 bit, công thức sai số khớp 0.97–1.10.
> Mới có 1 dataset, 2–3 seed, SAQ là bản tự cài; H3 (cùng phân phối), H4 (cận), H5 (số query mẫu) chưa có số tại 10/12/2026.

### H1 — Công thức sai số c·Σ a_i s_i 2^(−2b_i) dự đoán đúng MSE tích vô hướng đo được
- **Bằng chứng:** T2I 1M (200 chiều), 10K query test, Σ_q từ 100K learn query; tỉ số MSE đo/dự đoán 0.97–1.10 cho mọi phương pháp (rand 1.00–1.07, pca_recon 1.01–1.11, joint_qaware 1.02–1.09, iso_whiten 1.01–1.03) ở 1–4 bit; ngoại lệ iso_geomean 1 bit = 1.28. Kiểm số lý thuyết preconditioner ở d=32 (xem B-3). 2–3 seed.
- **Độ tin cậy:** trung bình (khớp tốt nhưng mới 1 dataset; preregister đòi R² ≥ 0.9 qua mọi dataset).
- **Hàm ý:** dùng công thức làm nền cho định lý/cấp phát bit; kiểm lại trên DBpedia và MSMARCO (E2).
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.3, §2.5; `experiments/vector_search/results/E1_ket_qua_T2I.md`; `e1_t2i.json`, `e1b_t2i.json` (trường `ratio`)

### H2 — Khi query lệch phân phối, joint_qaware (cơ sở chung + waterfilling trên μ_i + xoay ngẫu nhiên trong khối) thắng RaBitQ-like và SAQ-like ở 2–4 bit
- **Bằng chứng:** T2I 1M, recall@10 quét phẳng: joint_qaware 0.503/0.698/0.821 ở 2/3/4 bit vs rand (≈RaBitQ/TurboQuant) 0.410/0.615/0.767 và pca_recon (≈SAQ, tự cài) 0.427/0.623/0.762 → +7.6/+7.5/+5.9 điểm so với SAQ-like, +5 đến +9 điểm so với rand; vượt ngưỡng preregister (≥ +3 điểm ở 1–2 bit, ≥ +1 điểm ở 3–4 bit). Trung bình 2–3 seed, chênh giữa seed ≤ 0.006.
- **Độ tin cậy:** trung bình (hiệu ứng lớn so với nhiễu seed, nhưng 1 dataset, baseline SAQ tự cài, chưa đo QPS).
- **Hàm ý:** giữ joint_qaware làm đề xuất chính cho ≥ 2 bit; xác nhận trên MSMARCO (dataset lệch thứ hai) và so với code SAQ gốc.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.3, §2.5; `experiments/vector_search/results/E1_ket_qua_T2I.md`

### B-1 — Preconditioner trung bình hình học iso_geomean (G = Σ_x⁻¹ # Σ_q) là tốt nhất ở 1 bit/chiều
- **Bằng chứng:** T2I 1M, recall@10 ở 1 bit: iso_geomean 0.257 vs rand 0.175, pca_recon 0.171, iso_identity 0.190, joint_qaware 0.202 (+8.2 điểm so với rand); sau rerank top-100: 0.690 vs rand 0.520, joint_qaware 0.601. iso_geomean cũng hơn rand ở 2–4 bit (0.488/0.673/0.800) nhưng thua joint_qaware. 2 seed (E1b).
- **Độ tin cậy:** trung bình (1 dataset, 2 seed; iso_* lưu thêm 1 float32/vector nên so bit-budget chưa hoàn toàn công bằng).
- **Hàm ý:** gộp iso_geomean (1 bit) và joint_qaware (≥ 2 bit) thành một họ phương pháp; luôn ghi phụ phí 1 float32/vector.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.5, §6 (B.6); `experiments/vector_search/results/e1b_t2i.json`

### B-2 — Lợi thế query-aware vẫn còn sau rerank top-100 (E1b)
- **Bằng chứng:** T2I 1M, recall@10 sau rerank top-100: joint_qaware 0.949/0.997 ở 2/3 bit vs rand 0.869/0.980, pca_recon 0.884/0.977, iso_whiten 0.860/0.982; ở 4 bit mọi phương pháp ≈ 0.996–1.000. 2 seed.
- **Độ tin cậy:** trung bình (1 dataset; ở 4 bit bão hoà nên không phân biệt được).
- **Hàm ý:** báo cả recall có/không rerank; lợi ích thực tế tập trung ở 1–3 bit.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.5 (bảng E1b); `experiments/vector_search/results/e1b_t2i.json`

### B-3 — Nghiệm min tr(GΣ_x)·tr(G⁻¹Σ_q) = (Σ√μ_i)² đạt tại trung bình hình học, thấp hơn whitening và identity
- **Bằng chứng:** kiểm số ở d=32: geometric 6071, whitening (VQ-bench) 15916, identity 17539; nhiễu quanh nghiệm không cho giá trị thấp hơn. Theo Cauchy–Schwarz cả whitening (d·Σμ_i) và identity (trΣ_x·trΣ_q) ≥ (Σ√μ_i)².
- **Độ tin cậy:** trung bình (kiểm bằng số, chưa chứng minh chặt trong bài).
- **Hàm ý:** viết thành định lý thống nhất RaBitQ / SAQ / VQ-bench whitening / LeanVec-Sphering.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.2 mục 4, §2.7

### B-4 — Khoảng trống query OOD so với SAQ là thật (novelty còn)
- **Bằng chứng:** đọc full text SAQ 2509.12086: giả định query ~ data (chú thích 3); LeanVec-OOD/LeanVec-Sphering không có cấp phát bit tối ưu và cận cho estimator dựa trên xoay; VQ-bench không chứng minh tối ưu, không cấp phát bit. Long chấp nhận góc query-aware (10/12).
- **Độ tin cậy:** trung bình (tốc độ scoop cuối 2026 cao; cần đọc thêm 2610.24890).
- **Hàm ý:** định vị đóng góp = định lý thống nhất + cấp phát bit có cận khi query OOD + thực nghiệm OOD/ID.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.7
