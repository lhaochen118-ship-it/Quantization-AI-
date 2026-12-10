# RESULTS V16 — wave 2 (DIRECTIONS_V16.md)

_Sinh bởi `qlab/analyze_v16.py`. ΔNLL = alt − ref trên cửa sổ WikiText-2, âm = alt tốt hơn; seed gộp theo cửa sổ (A33). 'khoảng đã lấp' = ΔNLL(variant − tier) / ΔNLL(oracle − tier)._

## D1–D9 — ước lượng Fisher (cùng E/Hessian C4; chỉ đổi Fisher)

### Qwen3-1.7B-Base w3g128

| variant | PPL GPTQ → variant | ΔNLL vs GPTQ [95% CI] | ΔNLL vs tier [95% CI] | khoảng tier→oracle đã lấp | seeds |
|---|---|---|---|---|---|
| tier_row_fisher_234 | 12.749 → 11.809 | -0.0765 [-0.0796,-0.0734] | - | - | 3 |
| tierF__c4_true | 12.749 → 11.755 | -0.0811 [-0.0842,-0.0780] | -0.0046 [-0.0064,-0.0027] | 0.23 | 3 |
| tierF__c4_skip1 | 12.749 → 12.319 | -0.0343 [-0.0370,-0.0315] | +0.0422 [+0.0400,+0.0446] | -2.14 | 3 |
| tierF__c4_skip4 | 12.749 → 12.421 | -0.0260 [-0.0290,-0.0230] | +0.0505 [+0.0481,+0.0530] | -2.56 | 3 |
| tierF__wikitext2 | 12.749 → 11.625 | -0.0923 [-0.0954,-0.0892] | -0.0158 [-0.0177,-0.0138] | 0.80 | 3 |
| tierF__mixwt | 12.749 → 11.660 | -0.0893 [-0.0923,-0.0862] | -0.0128 [-0.0145,-0.0111] | 0.65 | 3 |
| tierF__c4_n512 | 12.749 → 11.743 | -0.0821 [-0.0851,-0.0791] | -0.0056 [-0.0075,-0.0038] | 0.28 | 3 |
| tierF__oracle | 12.749 → 11.578 | -0.0963 [-0.0993,-0.0933] | -0.0198 [-0.0219,-0.0177] | 1.00 | 3 |
| tierP__25 | 12.749 → 22.159 | +0.5520 [+0.5360,+0.5687] | +0.6286 [+0.6115,+0.6462] | -31.80 | 3 |
| tierP__50 | 12.749 → 15.357 | +0.1843 [+0.1768,+0.1924] | +0.2608 [+0.2532,+0.2691] | -13.19 | 3 |
| tierP__75 | 12.749 → 12.004 | -0.0604 [-0.0641,-0.0566] | +0.0162 [+0.0132,+0.0192] | -0.82 | 3 |
| tierS__50 | 12.749 → 11.795 | -0.0777 [-0.0806,-0.0748] | -0.0012 [-0.0035,+0.0010] | 0.06 | 3 |
| tierC__99 | 12.749 → 11.773 | -0.0796 [-0.0827,-0.0766] | -0.0031 [-0.0048,-0.0015] | 0.16 | 3 |
| tierM | 12.749 → 12.333 | -0.0331 [-0.0360,-0.0303] | +0.0434 [+0.0407,+0.0461] | -2.19 | 3 |
| tier_row_kcal_234 | 12.749 → 12.359 | -0.0311 [-0.0341,-0.0281] | +0.0454 [+0.0430,+0.0477] | -2.30 | 3 |
| tier_refish_234 | 12.749 → 11.784 | -0.0787 [-0.0817,-0.0757] | -0.0022 [-0.0041,-0.0003] | 0.11 | 3 |
| tier_refishgm_234 | 12.749 → 11.727 | -0.0835 [-0.0864,-0.0805] | -0.0070 [-0.0087,-0.0053] | 0.35 | 3 |

### Tiêu chí headline (không thua GPTQ ở ô nào · giữ ≥ 90% lợi tier trên Llama/Qwen2.5 · lấp ≥ 50% khoảng tier→oracle trên Qwen3)

| variant | không thua | min giữ lợi | TB lấp khoảng Qwen3 |  |
|---|---|---|---|---|
| tierF__c4_true | ✓ | - | 0.23 |  |
| tierF__c4_skip1 | ✓ | - | -2.14 |  |
| tierF__c4_skip4 | ✓ | - | -2.56 |  |
| tierF__wikitext2 | ✓ | - | 0.80 |  |
| tierF__mixwt | ✓ | - | 0.65 |  |
| tierF__c4_n512 | ✓ | - | 0.28 |  |
| tierP__25 | ✗ | - | -31.80 |  |
| tierP__50 | ✗ | - | -13.19 |  |
| tierP__75 | ✓ | - | -0.82 |  |
| tierS__50 | ✓ | - | 0.06 |  |
| tierC__99 | ✓ | - | 0.16 |  |
| tierM | ✓ | - | -2.19 |  |
| tier_row_kcal_234 | ✓ | - | -2.30 |  |
| tier_refish_234 | ✓ | - | 0.11 |  |
| tier_refishgm_234 | ✓ | - | 0.35 |  |

## D10 — độ trôi Fisher: Spearman (hàng) của từng ước lượng với Fisher oracle

| job | top-1% khối lượng (C4) | c4_true | c4_skip1 | c4_skip4 | wikitext2 | mixwt | c4_n512 |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Base w3g128 s0 | 0.462 | 0.968 | 0.946 | 0.946 | 0.994 | 0.988 | 0.973 |
| Qwen3-1.7B-Base w3g128 s1 | 0.403 | 0.958 | 0.939 | 0.938 | 0.996 | 0.990 | 0.971 |
| Qwen3-1.7B-Base w3g128 s2 | 0.414 | 0.966 | 0.946 | 0.945 | 0.995 | 0.990 | 0.973 |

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

| job | tag | bpw | PPL wt2 | PPL c4 | zero-shot TB % |
|---|---|---|---|---|---|
| v16-rate-q4b/a25 | tier_row_fisher_234_at_w2g64 | 2.5396 | 16.356 | 21.217 |  |
| v16-rate-q4b/a25 | tierF__c4_skip1_at_w2g64 | 2.5390 | 32.241 | 34.569 |  |
| v16-rate-q4b/a50 | tier_row_fisher_234_at_w2g64 | 2.7896 | 11.745 | 16.938 |  |
| v16-rate-q4b/a50 | tierF__c4_skip1_at_w2g64 | 2.7897 | 11.676 | 17.275 |  |
| v16-rate-q4b/a75 | tier_row_fisher_234_at_w2g64 | 3.0394 | 12.669 | 17.754 |  |
| v16-rate-q4b/a75 | tierF__c4_skip1_at_w2g64 | 3.0395 | 12.906 | 17.927 |  |

## D16/D17 — rotation / AWQ base trên Qwen3

| job | tag | bpw | PPL wt2 | PPL c4 | zero-shot TB % |
|---|---|---|---|---|---|
| v16-awq-q4b-w3g128-s0 | awq_rtn_w3g128 | 3.1484 | 10.028 | 16.188 |  |
| v16-awq-q4b-w3g128-s0 | gptq_w3g128 | 3.1569 | 9.685 | 15.378 |  |
| v16-awq-q4b-w3g128-s0 | tier_row_fisher_234_at_w3g128 | 3.1567 | 9.418 | 15.118 |  |
| v16-awq-q4b-w3g128-s0 | tier_row_fisher_234_rtnq_at_w3g128 | 3.1483 | 9.767 | 15.748 |  |
| v16-rot-q4b-w2g64-s0 | gptq_w2g64 | 2.2897 | 28.083 | 35.067 |  |
| v16-rot-q4b-w2g64-s0 | tier_row_fisher_234_at_w2g64 | 2.2869 | 36.925 | 38.867 |  |
| v16-rot-q4b-w2g64-s0 | tierF__c4_skip1_at_w2g64 | 2.2867 | 43.118 | 40.625 |  |
| v16-rot-q4b-w2g64-s0 | tierP__50_at_w2g64 | 2.2888 | 27.336 | 31.575 |  |
| v16-rot-q4b-w3g128-s0 | gptq_w3g128 | 3.1569 | 9.226 | 14.830 |  |
| v16-rot-q4b-w3g128-s0 | tier_row_fisher_234_at_w3g128 | 3.1566 | 10.600 | 15.885 |  |
| v16-rot-q4b-w3g128-s0 | tierF__c4_skip1_at_w3g128 | 3.1567 | 10.653 | 16.042 |  |
| v16-rot-q4b-w3g128-s0 | tierP__50_at_w3g128 | 3.1568 | 9.590 | 15.068 |  |
| v16-rot-q4b-w3g128-s1 | gptq_w3g128 | 3.1569 | 9.291 | 14.815 |  |
| v16-rot-q4b-w3g128-s1 | tier_row_fisher_234_at_w3g128 | 3.1567 | 9.173 | 14.591 |  |
| v16-rot-q4b-w3g128-s1 | tierF__c4_skip1_at_w3g128 | 3.1569 | 9.284 | 14.718 |  |
| v16-rot-q4b-w3g128-s1 | tierP__50_at_w3g128 | 3.1568 | 9.084 | 14.717 |  |

## D18 — SliM-LLM trên Qwen3

| job | tag | bpw | PPL wt2 | PPL c4 | zero-shot TB % |
|---|---|---|---|---|---|
| v16-slim-q4b-w3g128-s0 | slim_w3g128 | 3.1484 | 9.237 | 14.879 |  |
| v16-slim-q4b-w3g128-s0 | tier_row_fisher_234_at_w3g128 | 3.1565 | 11.133 | 16.389 |  |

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
| v16-fe-q17b-w3g128-s0 | 17 | 0.71 |
| v16-fe-q17b-w3g128-s1 | 17 | 0.62 |
| v16-fe-q17b-w3g128-s2 | 17 | 0.71 |
