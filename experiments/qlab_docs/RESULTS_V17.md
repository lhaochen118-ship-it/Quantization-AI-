# RESULTS V17 — wave 1 (tự sinh bởi `analyze_v17.py`; không sửa tay)

Job có kết quả: 8. Protocol: `PROTOCOL_V17_W1.md`. A = C4-val windows [0,128), B = [128,256); bootstrap cụm 8 window, B=10000, p một phía có +1.

## E01 — parity với V16

| ô | tag | metric | V17 | V16 | lệch | đạt |
|---|---|---|---|---|---|---|
| q17b-w3g128-s0 | gptq | ppl_wikitext2 | 12.7764 | 12.7764 | +0.00e+00 | ✓ |
| q17b-w3g128-s0 | gptq | ppl_c4 | 19.4794 | 19.4794 | +0.00e+00 | ✓ |
| q17b-w3g128-s0 | tier_row_fisher_234 | ppl_wikitext2 | 11.7963 | 11.7963 | +0.00e+00 | ✓ |
| q17b-w3g128-s0 | tier_row_fisher_234 | ppl_c4 | 18.2473 | 18.2473 | +0.00e+00 | ✓ |
| q17b-w3g128-s0 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 573440.0000 | +0.00e+00 | ✓ |
| q17b-w3g128-s0 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 573440.0000 | +0.00e+00 | ✓ |
| q17b-w3g128-s1 | gptq | ppl_wikitext2 | 12.7967 | 12.7967 | +0.00e+00 | ✓ |
| q17b-w3g128-s1 | gptq | ppl_c4 | 19.5080 | 19.5080 | +0.00e+00 | ✓ |
| q17b-w3g128-s1 | tier_row_fisher_234 | ppl_wikitext2 | 11.7659 | 11.7659 | +0.00e+00 | ✓ |
| q17b-w3g128-s1 | tier_row_fisher_234 | ppl_c4 | 18.2179 | 18.2179 | +0.00e+00 | ✓ |
| q17b-w3g128-s1 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 573440.0000 | +0.00e+00 | ✓ |
| q17b-w3g128-s1 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 573440.0000 | +0.00e+00 | ✓ |

**Gate E01: ĐẠT.** Kết quả E02/E03 bên dưới chỉ hợp lệ khi gate đạt.

## E03 — họ β, chọn trên A, báo trên B

| ô | chọn trên A | Δ_dec | seqnorm−tier (B) | chọn−tier (B) | gate | ESS | top1 T |
|---|---|---|---|---|---|---|---|
| q17b-w3g128-s0 | b100(seqnorm) | 1.02 | -0.0027 | -0.0027 | keep 1.00 | 14.3 | 0.251 |
| q17b-w3g128-s1 | b25 | 1.02 | +0.0052 | -0.0001 | regain 1.01 | 52.8 | 0.098 |

### Chi tiết B so với tier (mean nats, CI95, p[mean ≤ 0])

- **q17b-w3g128-s0:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0006 [-0.0029,+0.0014] p=0.7092; b50 -0.0028 [-0.0053,-0.0006] p=0.9931; b75 -0.0029 [-0.0052,-0.0007] p=0.9936; b100(seqnorm) -0.0027 [-0.0049,-0.0003] p=0.9855; mom8 +0.0015 [-0.0010,+0.0041] p=0.1227; gptq +0.0660 [+0.0604,+0.0708] p=0.0001
- **q17b-w3g128-s1:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0001 [-0.0021,+0.0021] p=0.5331; b50 +0.0040 [+0.0017,+0.0060] p=0.0005; b75 -0.0005 [-0.0024,+0.0015] p=0.6931; b100(seqnorm) +0.0052 [+0.0025,+0.0080] p=0.0001; mom8 +0.0027 [+0.0008,+0.0047] p=0.0012; gptq +0.0678 [+0.0598,+0.0738] p=0.0001
