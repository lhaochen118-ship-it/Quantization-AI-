# RESULTS V16 — wave 2 (DIRECTIONS_V16.md)

_Sinh bởi `qlab/analyze_v16.py`. ΔNLL = alt − ref trên cửa sổ WikiText-2, âm = alt tốt hơn; seed gộp theo cửa sổ (A33). 'khoảng đã lấp' = ΔNLL(variant − tier) / ΔNLL(oracle − tier)._

## D1–D9 — ước lượng Fisher (cùng E/Hessian C4; chỉ đổi Fisher)

### Tiêu chí headline (không thua GPTQ ở ô nào · giữ ≥ 90% lợi tier trên Llama/Qwen2.5 · lấp ≥ 50% khoảng tier→oracle trên Qwen3)

| variant | không thua | min giữ lợi | TB lấp khoảng Qwen3 |  |
|---|---|---|---|---|

## D10 — độ trôi Fisher: Spearman (hàng) của từng ước lượng với Fisher oracle

pending

## D11 — Qwen3-4B instruct GSM8K: Hessian C4, Fisher theo nguồn (gptq/tier từ V15 rs-c4 cùng seed)

| seed | tag | GSM8K % | PPL wt2 | PPL c4 |
|---|---|---|---|---|
| 0 | bf16 | 92.57 | 13.663 | 19.858 |
| 0 | gptq_w3g128 | 81.27 | 15.832 | 22.141 |
| 0 | tier_row_fisher_234_at_w3g128 | 61.71 | 16.819 | 22.735 |
| 1 | gptq_w3g128 | 79.30 | 15.588 | 22.248 |
| 1 | tier_row_fisher_234_at_w3g128 | 66.34 | 16.420 | 22.591 |
| 2 | gptq_w3g128 | 77.41 | 15.600 | 22.218 |
| 2 | tier_row_fisher_234_at_w3g128 | 68.31 | 16.105 | 22.119 |

## D12 — zero-shot Qwen3-4B-Base W3g128

pending

## D13 — tập bit ở W3

| job | tag | bpw | PPL wt2 | PPL c4 | zero-shot TB % |
|---|---|---|---|---|---|
| v16-bs-l8-w3g128-s0 | tier_row_fisher_234_at_w3g128 | 3.1541 | 7.801 | 12.164 |  |
| v16-bs-l8-w3g128-s0 | tier_row_fisher_2345_at_w3g128 | 3.1541 | 7.775 | 12.110 |  |
| v16-bs-l8-w3g128-s0 | tier_row_fisher_0234_at_w3g128 | 3.1541 | 9.004 | 12.265 |  |
| v16-bs-l8-w3g128-s0 | tier_row_fisher_23456_at_w3g128 | 3.1541 | 7.853 | 12.151 |  |
| v16-bs-l8-w3g128-s0 | tier_row_fisher_2348_at_w3g128 | 3.1541 | 7.933 | 12.250 |  |
| v16-bs-q4b-w3g128-s0 | tier_row_fisher_234_at_w3g128 | 3.1565 | 11.133 | 16.389 |  |
| v16-bs-q4b-w3g128-s0 | tier_row_fisher_2345_at_w3g128 | 3.1568 | 14.119 | 18.676 |  |
| v16-bs-q4b-w3g128-s0 | tier_row_fisher_0234_at_w3g128 | 3.1564 | 11.102 | 16.392 |  |
| v16-bs-q4b-w3g128-s0 | tier_row_fisher_23456_at_w3g128 | 3.1569 | 15.354 | 19.893 |  |
| v16-bs-q4b-w3g128-s0 | tier_row_fisher_2348_at_w3g128 | 3.1569 | 16.933 | 21.246 |  |
| v16-bs-q4b-w3g128-s1 | tier_row_fisher_234_at_w3g128 | 3.1567 | 9.515 | 14.999 |  |
| v16-bs-q4b-w3g128-s1 | tier_row_fisher_2345_at_w3g128 | 3.1569 | 9.536 | 15.042 |  |
| v16-bs-q4b-w3g128-s1 | tier_row_fisher_0234_at_w3g128 | 3.1567 | 9.607 | 15.043 |  |
| v16-bs-q4b-w3g128-s1 | tier_row_fisher_23456_at_w3g128 | 3.1569 | 9.604 | 15.072 |  |
| v16-bs-q4b-w3g128-s1 | tier_row_fisher_2348_at_w3g128 | 3.1569 | 9.648 | 15.053 |  |

## D14 — quét tốc độ W2g64 + Δbpw

pending

## D16/D17 — rotation / AWQ base trên Qwen3

pending

## D18 — SliM-LLM trên Qwen3

pending

## D15 — tính cộng tính: Spearman(dự đoán Fisher×E, log PPL đo) giữa các phân bổ của cùng job

| job | n phân bổ | ρ |
|---|---|---|
| v15-wq-l8-w2g64-s0 | 10 | 0.90 |
| v15-wq-l8-w2g64-s1 | 10 | 0.85 |
| v15-wq-l8-w2g64-s2 | 10 | 0.81 |
| v15-wq-l8-w3g128-s0 | 10 | 0.88 |
| v15-wq-l8-w3g128-s1 | 10 | 0.85 |
| v15-wq-l8-w3g128-s2 | 10 | 0.88 |
| v15-wq-q25-w2g64/s0 | 10 | 0.90 |
| v15-wq-q25-w2g64/s1 | 10 | 0.93 |
| v15-wq-q25-w2g64/s2 | 10 | 0.92 |
| v15-wq-q25-w3g128/s0 | 10 | 0.95 |
| v15-wq-q25-w3g128/s1 | 10 | 0.95 |
| v15-wq-q25-w3g128/s2 | 10 | 0.95 |
| v15-wq-q4b-w2g64/s0 | 10 | 0.55 |
| v15-wq-q4b-w2g64/s1 | 10 | 0.93 |
| v15-wq-q4b-w2g64/s2 | 10 | 0.95 |
| v15-wq-q4b-w3g128/s0 | 10 | 0.01 |
| v15-wq-q4b-w3g128/s1 | 10 | 0.84 |
| v15-wq-q4b-w3g128/s2 | 10 | 0.88 |
| v16-bs-l8-w3g128-s0 | 5 | -0.10 |
| v16-bs-q4b-w3g128-s0 | 5 | -0.80 |
| v16-bs-q4b-w3g128-s1 | 5 | -0.20 |
