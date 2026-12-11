# RESULTS V17 — wave 1 (tự sinh bởi `analyze_v17.py`; không sửa tay)

Job có kết quả: 22. Protocol: `PROTOCOL_V17_W1.md`. A = C4-val windows [0,128), B = [128,256); bootstrap cụm 8 window, B=10000, p một phía có +1.

## E01 — parity với V16

| ô | tag | metric | V17 | V16 | lệch | đạt |
|---|---|---|---|---|---|---|
| l8-w3g128-s0 | gptq | ppl_wikitext2 | 10.4147 | 10.4147 | +0.00e+00 | ✓ |
| l8-w3g128-s0 | gptq | ppl_c4 | 13.6434 | 13.6434 | +0.00e+00 | ✓ |
| l8-w3g128-s0 | tier_row_fisher_234 | ppl_wikitext2 | 7.8008 | 7.8008 | +0.00e+00 | ✓ |
| l8-w3g128-s0 | tier_row_fisher_234 | ppl_c4 | 12.1643 | 12.1643 | +0.00e+00 | ✓ |
| l8-w3g128-s0 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1376256.0000 | +0.00e+00 | ✓ |
| l8-w3g128-s0 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1376256.0000 | +0.00e+00 | ✓ |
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
| q4b-w3g128-s0 | gptq | ppl_wikitext2 | 9.6669 | 9.6669 | +0.00e+00 | ✓ |
| q4b-w3g128-s0 | gptq | ppl_c4 | 15.3690 | 15.3690 | +0.00e+00 | ✓ |
| q4b-w3g128-s0 | tier_row_fisher_234 | ppl_wikitext2 | 11.1327 | 11.1327 | +0.00e+00 | ✓ |
| q4b-w3g128-s0 | tier_row_fisher_234 | ppl_c4 | 16.3887 | 16.3887 | +0.00e+00 | ✓ |
| q4b-w3g128-s0 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w3g128-s0 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w3g128-s1 | gptq | ppl_wikitext2 | 9.5512 | 9.5512 | +0.00e+00 | ✓ |
| q4b-w3g128-s1 | gptq | ppl_c4 | 15.3326 | 15.3326 | +0.00e+00 | ✓ |
| q4b-w3g128-s1 | tier_row_fisher_234 | ppl_wikitext2 | 9.5149 | 9.5149 | +0.00e+00 | ✓ |
| q4b-w3g128-s1 | tier_row_fisher_234 | ppl_c4 | 14.9988 | 14.9988 | +0.00e+00 | ✓ |
| q4b-w3g128-s1 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w3g128-s1 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w3g128-s2 | gptq | ppl_wikitext2 | 9.9143 | 9.9143 | +0.00e+00 | ✓ |
| q4b-w3g128-s2 | gptq | ppl_c4 | 15.3753 | 15.3753 | +0.00e+00 | ✓ |
| q4b-w3g128-s2 | tier_row_fisher_234 | ppl_wikitext2 | 9.1875 | 9.1875 | +0.00e+00 | ✓ |
| q4b-w3g128-s2 | tier_row_fisher_234 | ppl_c4 | 14.7808 | 14.7808 | +0.00e+00 | ✓ |
| q4b-w3g128-s2 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w3g128-s2 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| l8-w2g64-s0 | gptq | ppl_wikitext2 | 123.8541 | 123.8541 | +0.00e+00 | ✓ |
| l8-w2g64-s0 | gptq | ppl_c4 | 79.7205 | 79.7205 | +0.00e+00 | ✓ |
| l8-w2g64-s0 | tier_row_fisher_234 | ppl_wikitext2 | 51.9455 | 51.9455 | +0.00e+00 | ✓ |
| l8-w2g64-s0 | tier_row_fisher_234 | ppl_c4 | 46.3387 | 46.3387 | +0.00e+00 | ✓ |
| l8-w2g64-s0 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1376256.0000 | +0.00e+00 | ✓ |
| l8-w2g64-s0 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1376256.0000 | +0.00e+00 | ✓ |
| q25-w2g64-s0 | gptq | ppl_wikitext2 | 59.5038 | 59.5038 | +0.00e+00 | ✓ |
| q25-w2g64-s0 | gptq | ppl_c4 | 61.3773 | 61.3773 | +0.00e+00 | ✓ |
| q25-w2g64-s0 | tier_row_fisher_234 | ppl_wikitext2 | 38.7479 | 38.7479 | +0.00e+00 | ✓ |
| q25-w2g64-s0 | tier_row_fisher_234 | ppl_c4 | 44.2857 | 44.2857 | +0.00e+00 | ✓ |
| q25-w2g64-s0 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1032192.0000 | +0.00e+00 | ✓ |
| q25-w2g64-s0 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1032192.0000 | +0.00e+00 | ✓ |
| q25-w2g64-s1 | gptq | ppl_wikitext2 | 57.0635 | 57.0635 | +0.00e+00 | ✓ |
| q25-w2g64-s1 | gptq | ppl_c4 | 59.0424 | 59.0424 | +0.00e+00 | ✓ |
| q25-w2g64-s1 | tier_row_fisher_234 | ppl_wikitext2 | 37.5914 | 37.5914 | +0.00e+00 | ✓ |
| q25-w2g64-s1 | tier_row_fisher_234 | ppl_c4 | 43.8949 | 43.8949 | +0.00e+00 | ✓ |
| q25-w2g64-s1 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1032192.0000 | +0.00e+00 | ✓ |
| q25-w2g64-s1 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1032192.0000 | +0.00e+00 | ✓ |
| q25-w2g64-s2 | gptq | ppl_wikitext2 | 67.9636 | 67.9636 | +0.00e+00 | ✓ |
| q25-w2g64-s2 | gptq | ppl_c4 | 61.5980 | 61.5980 | +0.00e+00 | ✓ |
| q25-w2g64-s2 | tier_row_fisher_234 | ppl_wikitext2 | 36.7387 | 36.7387 | +0.00e+00 | ✓ |
| q25-w2g64-s2 | tier_row_fisher_234 | ppl_c4 | 46.2283 | 46.2283 | +0.00e+00 | ✓ |
| q25-w2g64-s2 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1032192.0000 | +0.00e+00 | ✓ |
| q25-w2g64-s2 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1032192.0000 | +0.00e+00 | ✓ |
| q4b-w2g64-s0 | gptq | ppl_wikitext2 | 47.6400 | 47.6400 | +0.00e+00 | ✓ |
| q4b-w2g64-s0 | gptq | ppl_c4 | 52.0329 | 52.0329 | +0.00e+00 | ✓ |
| q4b-w2g64-s0 | tier_row_fisher_234 | ppl_wikitext2 | 50.0897 | 50.0897 | +0.00e+00 | ✓ |
| q4b-w2g64-s0 | tier_row_fisher_234 | ppl_c4 | 49.1472 | 49.1472 | +0.00e+00 | ✓ |
| q4b-w2g64-s0 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w2g64-s0 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w2g64-s1 | gptq | ppl_wikitext2 | 46.3812 | 46.3812 | +0.00e+00 | ✓ |
| q4b-w2g64-s1 | gptq | ppl_c4 | 51.0238 | 51.0238 | +0.00e+00 | ✓ |
| q4b-w2g64-s1 | tier_row_fisher_234 | ppl_wikitext2 | 31.7472 | 31.7472 | +0.00e+00 | ✓ |
| q4b-w2g64-s1 | tier_row_fisher_234 | ppl_c4 | 37.1291 | 37.1291 | +0.00e+00 | ✓ |
| q4b-w2g64-s1 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w2g64-s1 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w2g64-s2 | gptq | ppl_wikitext2 | 45.3360 | 45.3360 | +0.00e+00 | ✓ |
| q4b-w2g64-s2 | gptq | ppl_c4 | 49.6369 | 49.6369 | +0.00e+00 | ✓ |
| q4b-w2g64-s2 | tier_row_fisher_234 | ppl_wikitext2 | 30.4045 | 30.4045 | +0.00e+00 | ✓ |
| q4b-w2g64-s2 | tier_row_fisher_234 | ppl_c4 | 36.5117 | 36.5117 | +0.00e+00 | ✓ |
| q4b-w2g64-s2 | plan tier_row_fisher_234 vs V16 tier_row_fisher_234 | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |
| q4b-w2g64-s2 | plan tierF__c4_multi__b100 vs V16 tierF__c4_seqnorm | rows_differ | 0.0000 | 1105920.0000 | +0.00e+00 | ✓ |

**Gate E01: ĐẠT.** Kết quả E02/E03 bên dưới chỉ hợp lệ khi gate đạt.

## E03 — họ β, chọn trên A, báo trên B

| ô | chọn trên A | Δ_dec | seqnorm−tier (B) | chọn−tier (B) | gate | ESS | top1 T |
|---|---|---|---|---|---|---|---|
| q17b-w3g128-s0 | b100(seqnorm) | 1.02 | -0.0027 | -0.0027 | keep 1.00 | 14.3 | 0.251 |
| q17b-w3g128-s1 | b25 | 1.02 | +0.0052 | -0.0001 | regain 1.01 | 52.8 | 0.098 |
| q25-w2g64-s0 | b25 | 1.00 | +0.0425 | -0.0101 | regain 1.24 | 100.9 | 0.024 |
| q25-w2g64-s1 | b0(tier) | 1.00 | +0.0354 | +0.0000 | regain 1.00 | 97.6 | 0.029 |
| q25-w2g64-s2 | b25 | 1.00 | -0.0027 | -0.0356 | keep 12.97 | 92.9 | 0.038 |
| q4b-w2g64-s0 | mom8 | 2.91 | -0.3109 | -0.3588 | keep 1.15 | 1.1 | 0.958 |
| q4b-w2g64-s1 | b50 | 1.33 | +0.0067 | -0.0324 | regain 5.80 | 1.7 | 0.774 |
| q4b-w2g64-s2 | b25 | 1.00 | +0.0249 | -0.0209 | regain 1.84 | 69.7 | 0.054 |
| q4b-w3g128-s0 | b100(seqnorm) | 2.85 | -0.1039 | -0.1039 | keep 1.00 | 1.1 | 0.958 |
| q4b-w3g128-s1 | b100(seqnorm) | 1.34 | -0.0160 | -0.0160 | keep 1.00 | 1.7 | 0.774 |
| q4b-w3g128-s2 | b100(seqnorm) | 1.01 | -0.0007 | -0.0007 | keep 1.00 | 69.7 | 0.054 |

### Chi tiết B so với tier (mean nats, CI95, p[mean ≤ 0])

- **q17b-w3g128-s0:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0006 [-0.0029,+0.0014] p=0.7092; b50 -0.0028 [-0.0053,-0.0006] p=0.9931; b75 -0.0029 [-0.0052,-0.0007] p=0.9936; b100(seqnorm) -0.0027 [-0.0049,-0.0003] p=0.9855; mom8 +0.0015 [-0.0010,+0.0041] p=0.1227; gptq +0.0660 [+0.0604,+0.0708] p=0.0001
- **q17b-w3g128-s1:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0001 [-0.0021,+0.0021] p=0.5331; b50 +0.0040 [+0.0017,+0.0060] p=0.0005; b75 -0.0005 [-0.0024,+0.0015] p=0.6931; b100(seqnorm) +0.0052 [+0.0025,+0.0080] p=0.0001; mom8 +0.0027 [+0.0008,+0.0047] p=0.0012; gptq +0.0678 [+0.0598,+0.0738] p=0.0001
- **q25-w2g64-s0:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0101 [-0.0299,+0.0103] p=0.8365; b50 -0.0007 [-0.0188,+0.0184] p=0.5395; b75 -0.0132 [-0.0303,+0.0041] p=0.9268; b100(seqnorm) +0.0425 [+0.0188,+0.0673] p=0.0002; mom8 +0.0242 [-0.0014,+0.0480] p=0.0318; gptq +0.3227 [+0.2947,+0.3504] p=0.0001
- **q25-w2g64-s1:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 +0.0188 [-0.0023,+0.0377] p=0.0386; b50 +0.0288 [+0.0075,+0.0527] p=0.0031; b75 +0.0284 [+0.0124,+0.0447] p=0.0001; b100(seqnorm) +0.0354 [+0.0075,+0.0644] p=0.0061; mom8 +0.0377 [+0.0182,+0.0563] p=0.0003; gptq +0.3022 [+0.2740,+0.3338] p=0.0001
- **q25-w2g64-s2:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0356 [-0.0618,-0.0101] p=0.9980; b50 +0.0468 [+0.0125,+0.0822] p=0.0021; b75 -0.0091 [-0.0304,+0.0122] p=0.7912; b100(seqnorm) -0.0027 [-0.0353,+0.0270] p=0.5520; mom8 -0.0026 [-0.0210,+0.0150] p=0.5935; gptq +0.2887 [+0.2500,+0.3227] p=0.0001
- **q4b-w2g64-s0:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.2522 [-0.2836,-0.2276] p=1.0000; b50 -0.3403 [-0.3675,-0.3200] p=1.0000; b75 -0.3378 [-0.3647,-0.3160] p=1.0000; b100(seqnorm) -0.3109 [-0.3364,-0.2893] p=1.0000; mom8 -0.3588 [-0.3910,-0.3323] p=1.0000; gptq +0.0573 [+0.0274,+0.0849] p=0.0003
- **q4b-w2g64-s1:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0109 [-0.0181,-0.0032] p=0.9977; b50 -0.0324 [-0.0436,-0.0177] p=1.0000; b75 -0.0001 [-0.0101,+0.0131] p=0.5377; b100(seqnorm) +0.0067 [-0.0064,+0.0247] p=0.2066; mom8 +0.0121 [+0.0002,+0.0253] p=0.0230; gptq +0.3285 [+0.3051,+0.3614] p=0.0001
- **q4b-w2g64-s2:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0209 [-0.0353,-0.0075] p=0.9985; b50 -0.0078 [-0.0219,+0.0063] p=0.8543; b75 +0.0243 [+0.0100,+0.0382] p=0.0001; b100(seqnorm) +0.0249 [+0.0087,+0.0423] p=0.0010; mom8 -0.0266 [-0.0417,-0.0119] p=1.0000; gptq +0.3234 [+0.3025,+0.3507] p=0.0001
- **q4b-w3g128-s0:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0621 [-0.0667,-0.0577] p=1.0000; b50 -0.0926 [-0.1024,-0.0852] p=1.0000; b75 -0.1024 [-0.1150,-0.0937] p=1.0000; b100(seqnorm) -0.1039 [-0.1177,-0.0941] p=1.0000; mom8 -0.0984 [-0.1097,-0.0895] p=1.0000; gptq -0.0610 [-0.0755,-0.0509] p=1.0000
- **q4b-w3g128-s1:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 -0.0107 [-0.0130,-0.0085] p=1.0000; b50 -0.0152 [-0.0177,-0.0131] p=1.0000; b75 -0.0142 [-0.0190,-0.0110] p=1.0000; b100(seqnorm) -0.0160 [-0.0196,-0.0133] p=1.0000; mom8 -0.0138 [-0.0175,-0.0111] p=1.0000; gptq +0.0207 [+0.0135,+0.0255] p=0.0001
- **q4b-w3g128-s2:** b0(tier) +0.0000 [+0.0000,+0.0000] p=1.0000; b25 +0.0003 [-0.0018,+0.0026] p=0.3863; b50 -0.0008 [-0.0034,+0.0019] p=0.7311; b75 -0.0006 [-0.0024,+0.0012] p=0.7376; b100(seqnorm) -0.0007 [-0.0033,+0.0020] p=0.6974; mom8 +0.0035 [+0.0010,+0.0064] p=0.0023; gptq +0.0397 [+0.0360,+0.0436] p=0.0001
