# Kết quả dương — tier quant V16 (wave 2, DIRECTIONS_V16.md)

Số liệu đầy đủ: `experiments/qlab_docs/RESULTS_V16.md`, `experiments/results_v16.json`, `experiments/results/v16-*`.

### V16-P1 — Lỗi của tier trên Qwen3 là do LỆCH MIỀN của Fisher, không do phương sai; Fisher từ WikiText-2 train sửa được
- **Bằng chứng (D1/D7, 3 seed):** E và Hessian giữ nguyên (C4), chỉ đổi Fisher.
  - Qwen3-4B-Base W3g128: tier +0,020 so với GPTQ; `tierF__wikitext2` −0,038 [−0,041, −0,036]; oracle −0,037. Lấp được 1,02 khoảng tier→oracle.
  - Qwen3-4B-Base W2g64: lấp 0,94. Qwen3-1.7B-Base: lấp 0,80.
  - Tăng mẫu C4 từ 128 lên 512 chuỗi không giúp (lấp 0,02–0,28), nên nguyên nhân là lệch chứ không phải phương sai.
  - Spearman theo hàng với Fisher oracle: WikiText 0,98–0,99, C4 0,92–0,96.
- **Không chỉ là overfit miền:** trên Qwen3-4B, Fisher WikiText còn cải thiện **PPL C4** (W3: 15,39 → 15,04; W2: 40,9 → 34,3).
- **Trên Qwen2.5-3B:** giữ được ≥ 100% lợi của tier.
- `tierF__wikitext2` là biến thể duy nhất đạt cả 3 tiêu chí headline của DIRECTIONS_V16 §6.
- **Cảnh báo công bằng:** đang chạy D24 (GPTQ cũng calib WikiText-2) và D25 (zero-shot) trước khi claim.

### V16-P2 — AWQ làm base cứu tier trên Qwen3-4B-Base W3 (seed 0, là seed xấu)
- AWQ base: GPTQ 9,685, tier 9,418. Trên base thường cùng seed: tier 11,13, GPTQ khoảng 9,7. Mới có một seed.
