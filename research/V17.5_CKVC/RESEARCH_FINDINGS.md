# V17.5 — RESEARCH_FINDINGS (append-only)

## §0 Kế thừa (synthetic, handoff; tái lập 11/12, sai khác ≤ 1.1e-16)
- K2V2 same-distribution: CKVC 0.592× RTN, V-only 0.816×, shuffled 0.861×; shift 1.274×, sharp 2.888× ⇒ cơ chế tồn tại nhưng không chuyển giao khi query dịch/sắc. Chỉ synthetic.

## §1 Toán học mới
- MI-175-1: R = (A_T − B_T)(V_T − 1ȳ_rest(q)) ⇒ vật cản chuyển giao do ȳ_rest phụ thuộc query (H175-5).
- MI-175-2: bài toán mã V tách theo kênh value.

## §2 Prior art (G1/G4, xem NOVELTY_ANALYSIS)
- Lõi CKVC (mã V hợp lệ, cùng bytes, proxy causal) chưa thấy công bố; **objective trùng Attention Matching §3.2** (LS value refit). SQuat là gần nhất về "legal-grid + causal-proxy" nhưng phía Key. ⇒ Claim phải là: hiện thực rời rạc zero-rate + đo trần/chuyển giao + guard + bản đồ thất bại.

## §3 LLM (chờ E00/E01–E03)

## §E00 sơ bộ (11/12, 2 docs/model, K2V2; tỉ lệ SSE so với RTN, CI bootstrap theo doc)
- **Llama-3.2-3B-I:**
  - near: ck_prefix 0.88, ck_mix 0.91, shuf 0.96, wsign 1.11, oracle 0.69.
  - far: ck_mix 0.986, gần như không cải thiện.
- **Qwen3-1.7B-Base:**
  - near: ck_prefix **0.67**, ck_mix 0.71, key-side kq_mix 0.74, kq+ck 0.71, shuf 0.95, wsign 1.41, oracle 0.50.
  - far: ck_mix **0.87**, shuf 1.05, wsign 1.19, oracle 0.81.
- **Đối chứng:** ck_mix tách khỏi shuf/wsign/vonly (CI không chồng) ở cả near và far trên Qwen, nên tín hiệu là nhân quả thật.
- **Rủi ro O2:** baseline key-side (không tốn byte) đạt 0.74 ở near, sát CKVC. Ghép kq+ck không thêm lợi, nên bài phải so trực diện với key-side.
- Gate G1 sơ bộ: PASS trên 2/2 model, nên đã đẩy sớm E04 (NLL end-to-end, 3 seed × 3 model).
- **Qwen3-4B (E00, 2 docs, K2V2):**
  - near: ck_prefix **0.71**, ck_mix 0.84, shuf 0.99, wsign 1.18, oracle 0.57.
  - far: ck_mix 0.97, shuf 1.10.
  - Đối chứng tách ở cả near và far. G1 sơ bộ PASS 3/3 model.

## §W1 Qwen3-4B seed 1 (12 docs, RTX): bằng chứng đầy đủ đầu tiên
- **K2V2 near:**
  - ck_prefix **0.731** [0.710, 0.758] (tức −27% so với RTN).
  - vonly 0.968: ck_prefix tốt hơn V-only 24%.
  - Key-side kq_mix 0.802 [0.781, 0.830]: **ck_prefix thắng key-side, CI không chồng**. Kết hợp kq+ck_mix 0.773.
  - shuf 0.979, wsign 1.188, oracle 0.579.
  - oev giống near; sharp 0.825.
- **K2V2 far:** ck_dict 0.933, ck_mix 0.949, shuf 1.06, kq 1.04. Key-side **làm hại** ở far.
- **K3V3:** near ck_prefix 0.831, kq 0.910; far ≈ 1 (ck_mix 0.987). Key-side làm hại ở far (1.14).
- **G1 (Qwen family):** −27% so với RTN (≥15%), −24% so với V-only (≥5%), tách khỏi shuffled/wrong-sign → PASS. Còn chờ Llama (family 2) để chốt G1.
- **Thời gian:** load model từ dataset mất 1362 s trên tổng 2560 s. Bước load chiếm hơn 50% thời gian job, là chỗ cần tối ưu.
- **Qwen3-4B, gộp 3 seed (36 docs), K2V2:**
  - near: ck_prefix **0.734** [0.715, 0.755]; key-side kq 0.799 [0.776, 0.824]; vonly 0.968; shuf 0.982.
  - far: ck_prefix 0.947 [0.925, 0.969]; kq 1.033 (làm hại).
  - Kết quả ổn định qua các seed.

## §G2 Guard (causal: chấp nhận ck_gfit nếu SSE trên phần proxy held-out < RTN)
- **Qwen3-4B** (3 seed, 36 docs), K2V2:
  - Tỉ lệ chấp nhận 69%.
  - guarded near 0.888 / far 0.961. Random gate cùng coverage: 0.888 / 0.965. Không guard: **0.836 / 0.945**.
- **Llama s0**, K2V2: chấp nhận 30%; guarded 0.970, random 0.979, không guard **0.921**.
- **Kết luận:**
  1. Guard **không hơn gate ngẫu nhiên** và **kém hơn không guard**.
  2. ck_gfit không guard **không bao giờ làm hại**: worst group (far) ≤ 1.0 ở mọi bit-pair và model, nên đã đạt noninferiority mà không cần guard.
  3. Vì vậy guard bị KILL như một thành phần của phương pháp. G2 (noninferior + ≥10% in-domain): Qwen PASS (−16% near), Llama K2V2 FAIL (−8%).
- **Llama s0 (12 docs):**
  - K2V2 near: ck_prefix 0.913 (−8.7%) so với V-only 0.966, tức −5.5%.
  - K2V3 near: ck_prefix **0.851** (−15%, so với V-only −14%).
  - Key-side kq ≥ 0.97, thậm chí > 1 ở far.
  - Kết luận: G1 Llama sát ngưỡng (đạt ở K2V3, trượt ở K2V2). Chờ s1/s2 (replication đã đăng ký).
- **H175-5:** spearman(ybar_disp, rho_fit) = −0.048 (n = 311k). Tương quan có nhưng rất yếu.

## §E04 end-to-end NLL — Qwen3-1.7B s0 (24 docs, streaming thật, RTX)
ΔNLL trên các vị trí có tile đóng, so với FP, theo nats/token:

| | RTN | CKVC (ck_prefix) | V-only |
|---|---|---|---|
| K2V2 | +0.0998 | +0.0986 | +0.1051 |
| K3V3 | +0.0135 | +0.0126 | +0.0147 |

- **CKVC so với RTN (paired):**
  - K2V2: −0.0012 [−0.0078, +0.0056], tức chỉ giảm 1.2% khoảng cách tới FP.
  - K3V3: −0.0008 [−0.0029, +0.0019], tức giảm 6.2%.
- **G3** (ΔNLL ≤ −0.01 hoặc giảm ≥ 20% khoảng cách) **KHÔNG đạt** trên model này. V-only còn tệ hơn RTN.
- **Diễn giải:** giảm 27–33% MSE attention-output cho từng tile **không chuyển thành NLL**. Giả thuyết: lỗi K (thay đổi trọng số attention A−B) chiếm ưu thế, cộng thêm tích luỹ qua các layer.
- **Bất thường:** check `onepass_vs_chunked` trên GPU cho max |ΔNLL| = 0.47 ở 1 token. Trên CPU fp64 kết quả bằng nhau. Đây là non-determinism fp32/CUDA làm lật mã rời rạc. Cần ghi chú về reproducibility.
- **Trạng thái:** G3 = HOLD với xu hướng âm, chờ Qwen3-4B, Llama và các seed khác.

## §E04 Qwen3-4B s0 (24 docs): **G3 PASS trên model này**
| | RTN | CKVC | CKVC−RTN (paired, CI doc) | phần khoảng cách tới FP còn lại |
|---|---|---|---|---|
| K2V2 | +0.0553 | +0.0382 | **−0.0171 [−0.0251, −0.0098]** | 0.69 (giảm 31%) |
| K3V3 | +0.0069 | −0.0002 | **−0.0071 [−0.0105, −0.0034]** | ≈0 (đóng ~100%) |

- V-only K2V2: −0.0004, không có lợi. Vậy lợi ích đến từ phần **bù nhân quả**, không phải từ việc sửa V.
- **Khác biệt theo model:** Qwen3-4B PASS, Qwen3-1.7B không. Giả thuyết cần kiểm: ở 1.7B lỗi K chiếm ưu thế. Chờ thêm seed của cả hai model và Llama.
- **Vấn đề mở (reproducibility):** onepass_vs_chunked max |ΔNLL| = 1.30 trên GPU (1.7B: 0.47). CPU fp32 trên tiny model khớp tới 4e-7, nên nghi do kernel GPU phụ thuộc shape (TF32/SDPA) làm lật mã rời rạc rồi khuếch đại qua 36 layer. Cần chạy check này bằng fp64 trên GPU cho 1 doc (NEXT_ACTIONS). Không ảnh hưởng số liệu chính, vì số liệu chính dùng one-pass, xác định cho cùng một input.
- **Llama s0+s1 (24 docs), near:**
  - K2V2: ck_prefix 0.894 [0.877, 0.911], tức −10.6% so với RTN (dưới ngưỡng 15%) và −7.4% so với V-only.
  - K2V3: **0.834** (−16.6%; so với V-only −15.7%).
  - K3V3 (s0): 0.946.
- **G1 Llama:** chỉ đạt ở K2V3, là cặp bit chưa đăng ký trước. Hai cặp đã đăng ký K2V2/K3V3 đều trượt. Kết luận hiện tại: **G1 family 2 = FAIL sát ngưỡng**, chờ s2. Nếu dùng K2V3 thì phải ghi deviation.
- Key-side trên Llama yếu (near 0.95–0.98, far > 1.1). CKVC thắng rõ.

## §E04 Qwen3-1.7B s1 (có thêm K2V3) — mẫu hình theo cặp bit
CKVC−RTN, ΔNLL nats/token, CI theo doc; gộp s0+s1 cho K2V2/K3V3.

| Cặp bit | CKVC − RTN | Phần khoảng cách tới FP còn lại | Kết quả |
|---|---|---|---|
| K2V2 | +0.0004 [−0.004, +0.006] | | null |
| **K2V3** | **−0.0165 [−0.021, −0.013]** | 0.767 (giảm 23%) | G3 PASS; V-only chỉ −0.002 |
| K3V3 | −0.0007 [−0.002, +0.001] | | null |

- **Mẫu hình:** CKVC có lợi end-to-end khi **khoá thô (K2) và giá trị đủ mịn (V3)**. Lỗi khoá lớn tạo ra R lớn để bù, và lưới V3 đủ mịn để biểu diễn phần bù. Ở V2, bước ±1 quá thô. Ở K3, R nhỏ.
- **Qwen3-4B lệch khỏi mẫu này:** K2V2 vẫn có lợi ở đó.
- **Hệ quả cho claim:** CKVC là **phương pháp cho cấu hình bất đối xứng K-thấp/V-cao**. Đây là cấu hình KIVI-style phổ biến, vì K nhạy hơn nhưng V cần nhiều bit hơn. Cần kiểm trên Llama và Qwen3-4B K2V3 (seed 1/2 đã có K2V3).
- **E04 Qwen3-1.7B, 3 seed (72 docs; K2V3 gồm 48 docs của s1+s2):**
  - K2V3: CKVC−RTN = **−0.0143 [−0.0172, −0.0117]**, khoảng cách tới FP giảm 20%; V-only +0.0002. → **G3 PASS ở K2V3.**
  - K2V2: +0.0010 [−0.0025, +0.0049], null.
  - K3V3: −0.0003, null.
  - Mẫu hình MI-175-3 đứng vững qua 3 seed.
- **Llama 3 seed (36 docs), near:**
  - K2V2: 0.889 (−11%).
  - K2V3: **0.831 (−17%; so với V-only −16%)**.
  - K3V3: 0.929 (−7%).
  - → **G1 family 2 FAIL ở các cặp bit đã đăng ký**, chỉ PASS ở K2V3 (deviation).
- **E04 Qwen3-4B s2** (24 docs), CKVC−RTN:
  - **K2V3: −0.0211 [−0.0268, −0.0160]**, khoảng cách tới FP giảm **61%**; V-only −0.003.
  - K2V2: −0.0087 [−0.015, −0.003], giảm 20%.
  - K3V3: −0.0020, CI chứa 0.
  - MI-175-3 được xác nhận trên model thứ 2: K2V3 là cấu hình tốt nhất.
- **W1 Qwen3-1.7B s0+s2** (24 docs), near:
  - K2V2 ck_prefix **0.662**; K2V3 **0.586** (−41%); K3V3 0.793. Key-side: 0.76 / 0.78 / 0.96. V-only ≈ 0.95–0.99.
  - Far, K2V3: 0.852.
  - Key-side làm hại ở far (1.11–1.29).
- **E04 Qwen3-4B, gộp 3 seed (72 docs; K2V3 gồm 48 docs của s1+s2):** CKVC−RTN.
  - K2V2: **−0.0123 [−0.017, −0.008]**, khoảng cách tới FP còn 0.77.
  - **K2V3: −0.0175 [−0.021, −0.014]**, khoảng cách còn **0.55**.
  - K3V3: **−0.0055 [−0.008, −0.003]**, khoảng cách còn **0.19**.
  - **G3 PASS chắc chắn trên Qwen3-4B ở cả 3 cặp bit.**

## §E04 Llama-3.2-3B-I s0 (24 docs): **âm tính**
CKVC−RTN:

| Cặp bit | CKVC − RTN | Phần khoảng cách tới FP còn lại | Ghi chú |
|---|---|---|---|
| K2V2 | **+0.0185 [+0.007, +0.031]** | 1.10 | **CKVC làm hại**, CI loại 0 |
| K2V3 | −0.0067 [−0.016, +0.001] | 0.96 | null |
| K3V3 | +0.0036 [−0.001, +0.008] | | null |

- V-only cũng hơi hại.
- **Trái ngược với MSE:** E02 cho ck_prefix near 0.89 / 0.83 trên Llama, và "không bao giờ hại MSE". Vậy end-to-end trên Llama có hiệu ứng mà MSE attention-output từng tile không bắt được.
- **Giả thuyết cần kiểm:**
  1. Lỗi được tối ưu theo MSE nhưng NLL nhạy với hướng lỗi khác (W_O / head weighting). sse_wo có trong records, cần so sánh.
  2. Llama có 128k vocab và RoPE scaling; proxy là query của chính tile nên lệch so với query tương lai.
  3. Llama-Instruct với văn bản C4.
- **Kết luận tạm:** G3 Llama FAIL (s0). Chờ s1/s2. Nếu giống → **claim end-to-end chỉ đứng trên Qwen; E07 (family transfer) KILL**. Paper phải nêu thẳng là phụ thuộc family.

## §Giải thích Llama âm: query **xa** quyết định NLL end-to-end (MI-175-4)
Tỉ lệ ck_prefix/RTN trên tập far (sse, gộp 3 seed):

| Cặp bit | Llama | Qwen3-4B | Qwen3-1.7B |
|---|---|---|---|
| K2V2 | **1.052** | 0.947 | 0.921 |
| K2V3 | 1.001 | 0.896 | 0.854 |
| K3V3 | **1.052** | 1.001 | 1.017 |

- **sse_wo** (lỗi đã nhân W_O) cho cùng mẫu này.
- **Dấu của ΔNLL end-to-end khớp dấu của (far − 1):**
  - Llama K2V2 hại / K2V3 null / K3V3 hơi hại.
  - Qwen K2V3 lợi nhất.
  - Qwen K3V3 lợi nhỏ (4B) hoặc null (1.7B).
- **Lý do:** mỗi tile được đọc bởi *mọi* query sau nó, nên phần lớn lượt đọc là query xa. Near chỉ có 64–256 query.
- **Đính chính:** nhận định "CKVC không bao giờ làm hại" ở §G2 chỉ đúng cho **ck_gfit**. **ck_prefix (phương pháp dùng trong E04) làm hại query xa trên Llama (+5%).**
- **Hệ quả (REFINE):**
  - Proxy phải đại diện cho cả query xa. ck_mix / ck_dict trên Llama far là 0.989 / 0.983, không hại.
  - Đề xuất: E04 thêm phương pháp **ckvc_mix** (proxy = prefix + dictionary) và kiểm trên Llama + Qwen.
  - Tiêu chí chọn phương pháp nên là MSE trên far, không phải near.

## §G3 Llama (s0+s1, 48 docs): **FAIL**
- **K2V2:** ckvc_prefix − RTN = **+0.0247 [+0.0147, +0.0353]**, gap_ratio 1.14. vonly is also harmful (+0.0097).
- **K2V3:** −0.0049 [−0.0097, +0.0007], null.
- **K3V3:** +0.0029 [+0.0004, +0.0054], harmful.

This matches MI-175-4 (far ratio > 1). Waiting for s2 to close it out. The end-to-end claim is **limited to Qwen3**.

## §E08 8K (Qwen3-4B, Qwen3-1.7B, 2 seeds): MI-175-4 holds at long context
Ratio vs RTN on the far set:

| Model | Pair | ck_prefix | ck_mix |
|---|---|---|---|
| 1.7B | K2V2 | **1.038** | 0.952 |
| 1.7B | K2V3 | 0.965 | 0.948 |
| 4B | K2V2 | **1.026** | 0.987 |
| 4B | K2V3 | 0.983 | 0.982 |

- On near/oev, ck_prefix is still best (0.62–0.73).
- **Prediction:**
  - With ck_prefix, end-to-end K2V2 at 8K will be harmful even on Qwen.
  - ck_mix is the proxy that is safe on far queries.
- **Next step:** E04-mix (ckvc_mix) on Llama + Qwen, 9 jobs.
- **16K (Qwen3-1.7B s0, s1 confirms):** ck_prefix far ratio is 1.095 at K2V2 and 1.008 at K2V3. ck_mix far ratio is 0.983 / 0.978.
  - ck_prefix's far-query harm **grows with context length**: 2K ≈ 0.92, 8K 1.04, 16K 1.10.
  - ck_mix stays below 1, but its gain shrinks toward 1.
  - Implication: a long-context claim needs a far-aware proxy. The gain will be small (2–5% MSE).

## §E04-mix (ckvc_mix, 3 seeds × 24 docs per model): **MI-175-4 prediction confirmed**
ΔNLL_closed vs RTN [95% CI], with gap reduction to BF16:

| Model | K2V2 | K2V3 | K3V3 |
|---|---|---|---|
| Llama-3.2-3B-Instruct | **−0.0087 [−0.013, −0.005]** (5%) | −0.0097 [−0.012, −0.007] (7%) | −0.0004 (n.s.) |
| Qwen3-4B | −0.0157 (30%) | −0.0164 (42%) | −0.0038 (56%) |
| Qwen3-1.7B | −0.0110 (12%) | −0.0153 (20%) | −0.0017 (15%) |

- **On Llama, the K2V2 harm is gone:** ck_prefix was +0.0238; ckvc_mix is −0.0087.
- **The method is locked to ckvc_mix.** It never hurts: 9/9 cells improve, 8/9 with CI excluding 0.
- **G3 (NLL part):**
  - Qwen3 PASS: ΔNLL ≤ −0.01 or gap reduction ≥ 20%.
  - Llama is beneficial but **below threshold** (−0.009 / −0.010, gap 5–7%).
  - So the 2-families condition is **narrowly not met → HOLD** per the plan. The task part (E05: RULER/NIAH/QA) has not run yet.

## E05 tasks (NIAH / GSM8K / wikitext), ckvc_mix vs RTN — interim

### Qwen3-1.7B, seed 1 (wall 2.0 h)
| Task | bf16 | K2V2 rtn → ckvc_mix (diff, 95% CI) | K2V3 rtn → ckvc_mix |
|---|---|---|---|
| NIAH acc, n=18 | 0.83 | 1.00 → 0.94 (−0.056 [−0.17, 0]) | 1.00 → 0.94 (−0.056) |
| GSM8K acc, n=40 | 0.525 | 0.45 → 0.40 (−0.05 [−0.18, +0.08]) | 0.475 → 0.40 (−0.075 [−0.20, +0.05]) |
| wiki dNLL, n=8 | — | +0.088 → +0.079 (−0.009 [−0.018, +0.003]) | +0.068 → +0.059 (−0.009 [−0.013, −0.005]) |

- NLL gain replicates the E04 direction. The task accuracies point the other way, but every CI covers 0 (one NIAH item, 2–3 GSM8K questions).
- NIAH is at ceiling: RTN 18/18 is above bf16 15/18, so NIAH can't separate the methods at this length.
- **No G3 decision yet.** Waiting for the remaining 5 runs (pooled n: NIAH 108, GSM8K 240 per bitpair).

### Llama, seeds 0+1
| Task | bf16 | K2V2 rtn → ckvc_mix (diff, 95% CI) | K2V3 rtn → ckvc_mix |
|---|---|---|---|
| NIAH acc, n=36 | 0.92 | 0.944 → 0.889 (−0.056 [−0.17, +0.06]) | 0.972 → 0.944 (−0.028 [−0.14, +0.06]) |
| GSM8K acc, n=80 | 0.65 | 0.363 → **0.463** (+0.100 [−0.01, +0.20]) | 0.475 → 0.513 (+0.038 [−0.05, +0.13]) |
| wiki dNLL, n=16 | — | +0.153 → +0.141 (**−0.012** [−0.023, −0.001]) | +0.129 → +0.111 (**−0.018** [−0.026, −0.011]) |

- On Llama, where E04 NLL was HOLD, ckvc_mix now clearly lowers wikitext NLL at both bitpairs (CI excludes 0).
- GSM8K at K2V2 gains +10 pp, recovering 35% of the bf16→RTN gap; the CI just touches 0.
- NIAH is still ceiling-bound and noisy.
- Waiting on Qwen3-4B (2 seeds) and Qwen3-1.7B s0.

### Qwen3-1.7B, seeds 0+1 pooled
| Task | bf16 | K2V2 rtn → ckvc_mix (diff, 95% CI) | K2V3 rtn → ckvc_mix |
|---|---|---|---|
| NIAH acc, n=36 | 0.89 | 0.972 → 0.861 (**−0.111 [−0.22, −0.03]**) | 0.972 → 0.917 (−0.056 [−0.14, 0]) |
| GSM8K acc, n=80 | 0.575 | 0.525 → 0.500 (−0.025 [−0.11, +0.06]) | 0.55 → 0.50 (−0.05 [−0.15, +0.05]) |
| wiki dNLL, n=16 | — | −0.0089 [−0.016, −0.001] | −0.0104 [−0.013, −0.008] |

- **NEGATIVE (MI-175-5 candidate):** NIAH K2V2 disagreements go 4–0 against ckvc_mix (3 at depth 0.9, 1 at 0.1). The ckvc output is a fluent paraphrase ("a secret code that is used to…") instead of the digits.
- **Hypothesis:** the compensation targets the average readout (prefix + dictionary + key probes). It moves V codes in a way that blurs rare, sharp retrieval readouts.
- The NLL gain still holds (CI excludes 0).
- **Risk for G3:** the task-level claim must be "NLL and reasoning no worse; retrieval gets worse on Qwen3-1.7B". Waiting on Qwen3-4B.

### Qwen3-4B, seeds 0+1
| Task | bf16 | K2V2 rtn → ckvc_mix (diff, 95% CI) | K2V3 rtn → ckvc_mix |
|---|---|---|---|
| NIAH acc, n=36 | 0.97 | 0.944 → 0.917 (−0.028 [−0.08, 0]) | 0.889 → 0.889 (0) |
| GSM8K acc, n=80 | 0.775 | 0.625 → **0.738** (+0.113 [+0.01, +0.21]) | 0.738 → 0.713 (−0.025 [−0.13, +0.06]) |
| wiki dNLL, n=16 | — | **−0.011** [−0.020, −0.002] | **−0.018** [−0.026, −0.009] |

### E05 pooled over 3 models × 2 seeds (paired items)
| | K2V2 | K2V3 |
|---|---|---|
| NIAH, n=108 | **−6.5 pp [−12.0, −0.9]** | −2.8 pp [−8.3, +1.9] |
| GSM8K, n=240 | **+6.3 pp [+0.4, +12.1]** | −1.3 pp [−6.7, +4.2] |
| wiki dNLL | −0.009 to −0.012, CI < 0 on all 3 models | −0.010 to −0.018, CI < 0 on all 3 models |

### Against the G3 gate
- **NLL:** ΔNLL ≤ −0.01 on Llama and Qwen3-4B → meets the NLL condition on 2 families.
- **Task non-inferiority (1 pp, CI):**
  - K2V2: NIAH drops clearly (CI upper bound −0.9 pp). The plan says "if PPL is good but tasks drop clearly: kill/defer."
  - K2V3: NIAH and GSM8K CIs both cross −1 pp → not shown non-inferior (n too small).
- GSM8K K2V2 gains +6 pp. That suggests the compensation helps diffuse readouts (reasoning, LM) and hurts sharp ones (exact retrieval). This matches MI-175-5.

## E05g-dev — retrieval guard (D-175-19), seed 100, K2V2, NIAH 36 items + wiki 6 windows per model
| method | Qwen3-1.7B NIAH | Qwen3-1.7B wiki NLL | Qwen3-1.7B frozen | Llama NIAH | Llama wiki NLL | Llama frozen |
|---|---|---|---|---|---|---|
| bf16 | 35 | 2.1589 | – | 36 | 2.4476 | – |
| rtn | 34 | 2.2438 | – | 36 | 2.6096 | – |
| ckvc_mix | 32 | **2.2546 (+0.011 vs rtn)** | – | 35 | **2.6114 (+0.002)** | – |
| mixg τ=0.02 | 32 | 2.2439 | 94% | 36 | 2.6126 | 99.6% |
| mixg τ=0.05 | 33 | 2.2434 | 83% | 35 | 2.6108 | 99% |
| mixg τ=0.1 | 31 | 2.2405 | 71% | 36 | 2.6100 | 96% |
| mixg τ=0.2 | 31 | 2.2402 | 57% | 35 | 2.6077 | 92% |
| mixg τ=0.4 | 33 | 2.2456 | 43% | 35 | 2.6110 | 83% |

- **No τ passes the pre-fixed rule.** On this fresh seed, ckvc_mix has *no* wiki NLL gain over RTN on either model: it is worse by +0.011 and +0.002. "Keep ≥ 50% of the gain" is therefore undefined.
- NIAH differences are 1–3 items out of 36, which is noise.
- **New negative evidence:** the E05 wiki gain (−0.009, seeds 0/1, 8 windows, item-bootstrap CI < 0) **flips sign on seed 100**. The item bootstrap over 8 windows understated the seed-to-seed variance. The wiki NLL claim at K2V2 is **not robust**.
- **The guard is a near-no-op.** It freezes 43–99.6% of tokens, so most V codes stay RTN.
