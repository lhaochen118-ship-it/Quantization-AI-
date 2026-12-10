# Kết quả âm / null — Hướng B: vector search query-aware

> Định dạng: [`README.md`](README.md). Tổng: 7 mục.

> Các kết quả âm của hướng B trên E1/E1b (T2I 1M): whitening đầy đủ của VQ-bench kém cả không biến đổi, chỉ đổi cấp phát bit mà giữ PCA dữ liệu là không đủ, các bản tự cài LeanVec-OOD và pca_sym yếu, sai số trên top-10 lớn hơn trung bình nhiều lần.
> Phần novelty "thay xoay ngẫu nhiên bằng xoay học" đã bị ASH chiếm.

### B-5 — Whitening đầy đủ theo E[qqᵀ] (VQ-bench, iso_whiten) kém hơn cả không biến đổi (iso_identity) ở mọi mức bit
- **Bằng chứng:** T2I 1M, recall@10 iso_whiten 0.143/0.385/0.598/0.756 vs iso_identity 0.190/0.418/0.618/0.768 ở 1/2/3/4 bit; cũng thua rand. Handoff ghi là "đúng như lý thuyết dự đoán" (lưu ý: ví dụ số d=32 ở B-3 lại cho whitening 15916 < identity 17539, nên thứ tự whitening/identity phụ thuộc dữ liệu). 2 seed.
- **Độ tin cậy:** trung bình (nhất quán mọi bit, 1 dataset).
- **Hàm ý:** dùng làm luận điểm khác biệt mạnh so với VQ-bench 2608.11240 App. A.3.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.5; `experiments/vector_search/results/e1b_t2i.json`

### B-6 — Chỉ đổi cấp phát bit theo a_i·s_i mà giữ cơ sở PCA dữ liệu (pca_qaware) là không đủ; ở 1 bit còn tệ hơn rand
- **Bằng chứng:** recall@10 pca_qaware 0.130/0.409/0.633/0.779 vs rand 0.175/0.410/0.615/0.767 ở 1/2/3/4 bit; rerank top-100 ở 1 bit 0.434 vs 0.520. 2–3 seed.
- **Độ tin cậy:** trung bình.
- **Hàm ý:** phải đổi cả cơ sở (cơ sở chung Σ_q/Σ_x), không chỉ đổi bit.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.5; `experiments/vector_search/results/e1_t2i.json`

### B-7 — Bản LeanVec-OOD tự cài (Frank-Wolfe trên Fantope, giảm chiều không rerank) quá yếu, recall bão hoà
- **Bằng chứng:** recall@10 0.139/0.257/0.280/0.283 ở 1/2/3/4 bit (rerank top-100 0.459/0.680/0.712/0.715), kém xa rand ở ≥ 2 bit. 3 seed.
- **Độ tin cậy:** thấp (là lỗi/giới hạn của bản tự cài, chưa dùng để kết luận về LeanVec-OOD).
- **Hàm ý:** phải so với LeanVec-OOD chặt (code gốc hoặc cài lại có rerank) trước khi viết bài.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.4, §6 (B.3); `experiments/vector_search/results/e1_t2i.json` (method `leanvec_ood`)

### B-8 — Biến thể pca_sym kém rand ở mọi mức bit
- **Bằng chứng:** recall@10 pca_sym 0.147/0.399/0.586/0.713 vs rand 0.174/0.409/0.615/0.767 (3 seed). Biến thể này chỉ có trong JSON, không được mô tả trong handoff.
- **Độ tin cậy:** thấp (không rõ định nghĩa biến thể).
- **Hàm ý:** không dùng pca_sym; nếu báo cáo cần làm rõ định nghĩa từ code `qvs/`.
- **Nguồn:** `experiments/vector_search/results/e1_t2i.json` (method `pca_sym`)

### B-9 — Sai số trên đúng top-10 láng giềng lớn hơn sai số trung bình nhiều lần, và lớn nhất ở joint_qaware
- **Bằng chứng:** mse_top/mse ~10–17× ở 1 bit, ~1.7–2.9× ở 4 bit (do clip); joint_qaware 16.9/7.2/3.9/2.6× ở 1/2/3/4 bit, cao nhất trong các phương pháp (rand 12.7/5.3/2.7/1.8×). 2 seed.
- **Độ tin cậy:** trung bình (quan sát mở, 1 dataset).
- **Hàm ý:** cải tiến tiếp: tối ưu sai số vùng đuôi (tích vô hướng lớn, top-k) thay vì trung bình.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.5; `experiments/vector_search/results/E1_ket_qua_T2I.md`; `e1b_t2i.json` (trường `mse_top`)

### B-10 — Công thức sai số H1 lệch ở iso_geomean 1 bit
- **Bằng chứng:** tỉ số MSE đo/dự đoán = 1.28 cho iso_geomean ở 1 bit (các trường hợp khác 0.97–1.10).
- **Độ tin cậy:** trung bình.
- **Hàm ý:** ghi rõ giới hạn mô hình sai số ở 1 bit khi viết định lý.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.3, §2.5

### B-11 — Ý "thay xoay ngẫu nhiên bằng xoay/phép chiếu học từ dữ liệu" đã bị chiếm; dùng Σ_q cho query OOD đã có ở LeanVec-OOD
- **Bằng chứng:** ASH 2606.07870 (CIKM 2026): phép chiếu trực chuẩn học + lượng tử vô hướng; LeanVec-OOD 2312.16335 (ICLR 2025) dùng cả Σ_q và Σ_x; VQ-bench 2608.11240 đã nêu whitening theo E[qqᵀ]; EZPQ 2611.31579: SVD + waterfilling (in-distribution). Đọc full text.
- **Độ tin cậy:** cao (đọc full text).
- **Hàm ý:** đóng góp phải dựa vào định lý + cấp phát bit có cận khi query OOD, không phải "xoay học".
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §2.7
