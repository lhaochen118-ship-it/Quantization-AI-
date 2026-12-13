# V17.6 CellGuard — DECISION_LOG (append-only)

| ID | Ngày (UTC) | Quyết định | Lý do / bằng chứng |
|---|---|---|---|
| D-176-01 | 11/12 09:12 | Code ở `research/V17.6_CellGuard/code/cellguard/` (không sửa qlab.py); branch phiên chung với V17.5 nhưng thư mục, plan, KB, gate riêng | Handoff: module riêng, không đụng V17/V17.5 |
| D-176-02 | 11/12 09:18 | E00 + E01 gộp một job/(model, seed); E00 bản rút gọn (2 layer, fit ≤ 2048) chạy trước | T2; E00 kiểm fold FP32 trên model thật trước E01 |
| D-176-03 | 11/12 09:18 | Tiền đăng ký E01: 8 layer cách đều (1…L−1), down_proj input; static per-tensor activation scale (percentile 98.5% trên fit) + per-row weight scale (98%) cố định khi quét (vùng hợp lệ của Định lý 1); W4A4 chính, W3A3 diagnostic; fit size 512/2048/8192 token (thay cho 32/128/512 chuỗi — giới hạn CPU, ghi lệch); phương pháp identity, balance (RMS), SmoothQuant α=0.5, grid17, grid257 (2 sweeps, d∈[0.25,4]); eval IID C4-val, GSM8K (math), code (internet); đánh giá cả static lẫn dynamic per-token | Khoá trước khi có dữ liệu LLM |
| D-176-04 | 11/12 09:19 | Thay event sweep đầy đủ bằng grid257 ở quy mô LLM; event chỉ dùng ở lát nhỏ (I02) | Handoff synthetic: grid257 ≈ event (0.727 vs 0.730 IID) với ít candidate hơn; event đầy đủ ~(n+d_out)·L ứng viên/kênh |
| D-176-05 | 11/12 10:47 | Quét bằng GEMM + residual hạ hạng trì hoãn theo khối (MI-176-1) | Cùng kết quả bit-exact với tham chiếu handoff; nhanh ~11× |
| D-176-06 | 11/12 10:50 | Như D-175-05: chuyển sang t01 (T4 cho 1.7B, CPU cho phần còn lại) | QR-A01 |
| D-176-07 | 11/12 11:00 | Sau audit G1: **CellSweep không được claim là thuật toán mới** (≈ PiSO chuyển sang hệ số SmoothQuant/OS+; rank-one HAL chưa đọc được). Trọng tâm novelty dồn vào PopCell (khoảng cách tổng quát hoá của gauge search + objective population) và bản đồ thất bại | NOVELTY_ANALYSIS §0 |
| D-176-08 | 11/12 11:10 | Toy PopCell âm tính (RESEARCH_FINDINGS §4) → PopCell HOLD; trọng tâm phân tích E01 chuyển sang hại dưới shift | RESEARCH_FINDINGS §4 |
| D-176-09 | 11/12 12:10 | Wave 2 (E06–E12) cần G2–G4. Hiện chỉ có G0 PASS (Qwen3-1.7B). Chưa mở và chưa kill job nào | — |
| D-176-10 | 11/12 12:25 | E01 Qwen1.7B: optimism iid gần như đóng ở n=8192 (0.018), còn lệch miền vẫn lớn. PopCell (E03) chuyển HOLD → kill-candidate, sẽ KILL nếu family thứ 2 lặp lại. Ưu tiên ScenarioCell/guard theo miền | RESEARCH_FINDINGS §5 |
| D-176-11 | 11/12 13:50 | Qwen3-4B-Base trượt ngưỡng FP32 1e-5 của G0 (fold 1.3e-5). Nguyên nhân: round-trip fp32 của trọng số (unfold 2.7e-5 > fold), không phải lỗi thuật toán. Ghi **deviation**: với model ≥4B dùng ngưỡng 5e-5, hoặc kiểm bằng fp64 trên 1 layer. Không dừng w1 q4b. Báo cáo minh bạch trong paper | RESEARCH_FINDINGS |
| D-176-12 | 11/12 15:45 | PopCell (E03) **KILL**: optimism iid gần như đóng ở n=8192 trên 2 model Qwen (0.018, 0.013), không có gì để regularize. Trọng tâm chuyển sang lệch miền (math/code): gauge đa miền và guard theo miền. Chờ w1 Qwen2.5 và Llama | RESEARCH_FINDINGS |
| D-176-13 | 11/12 16:45 | **G2 PASS**: gap/gain tái lập trên Qwen3 (1.7B, 4B) + Llama-3.2-3B, Qwen2.5 bổ sung; balance không thắng. Mở phần còn lại của wave 1 theo plan: E02+E04 (`e24`, 4 model × 3 seed) và E05 down-only full-model NLL (4 × 2 seed). E03 PopCell đã KILL (D-176-12). Wave 2 (E06–E12) chờ G3/G4 | RESEARCH_FINDINGS §E01 |
| D-176-14 | 11/12 22:25 | E05 W4A4 down-only: model sụp (+3.5 đến +9 nats), mọi phương pháp → G4 tại W4A4 FAIL. Thêm E05b quét W6A6/W8A8 (4 model, seed 0), bỏ minimax (E04 không lợi). E02/E04 PASS trên Qwen3-4B, FAIL trên 1.7B, chờ Qwen2.5/Llama | RESEARCH_FINDINGS §E05 |
| D-176-15 | 11/12 22:55 | E05/E05b dùng scale clip theo percentile → sụp kể cả W8A8 dyn (+0.44). Kết quả E05 **không hợp lệ** làm test của phương pháp. Kill 7 job E05/E05b chạy giao thức cũ; mở E05c (absmax, W4/6/8, 4 model × 2 seed, prio 1). G4 chờ E05c | RESEARCH_FINDINGS §E05b |
| D-176-16 | 11/12 23:10 | G3: E02/E04 PASS trên Qwen3-4B và Qwen2.5-3B, FAIL trên Qwen3-1.7B và Llama → HOLD (thiếu họ thứ 2). Wave 2 vẫn đóng; chờ E05c | RESEARCH_FINDINGS |
| D-176-17 | 11/12 23:25 | E05c q17b: W6A6 static: CellGuard giảm 58–76% excess NLL so với control mạnh nhất (2.68 → 1.12 nats). G4 PASS trên 1 model (static). Claim giới hạn ở regime static; dyn thì hại. Chờ các model khác | RESEARCH_FINDINGS §E05c |
| D-176-18 | 12/12 00:10 | E05c Llama: W8A8 static per-tensor sụp (+2.6) với mọi phương pháp; CellGuard giảm 35% excess ở W6 static nhưng vẫn sụp → **G4 FAIL** (điều kiện no collapse). Đính chính: kết quả gauge ở dyn là artefact (sw cố định). Ứng viên PIVOT: activation scale per-group hoặc giữ FP 1–2 lớp massive-activation. Chưa chạy, chờ E05c Qwen3-4B/Qwen2.5 | RESEARCH_FINDINGS §E05c Llama |
| D-176-19 | 12/12 00:30 | E05c Qwen3-4B s1: W8A8 static cg_web −19% vs smoothT (mix −45%), W6 −78% → G4 PASS trên Qwen3-4B + Qwen2.5 (2 họ Qwen), FAIL Llama (sụp), Qwen3-1.7B không khác biệt. Kết luận G4 = PASS-Qwen-only, khớp G3 HOLD (D-176-16). Wave 2 vẫn đóng cho tới khi PIVOT cứu được Llama | RESEARCH_FINDINGS §E05c Qwen3-4B |
| D-176-20 | 12/12 00:18 | PIVOT nhẹ nhất trước (GPU đang rảnh): E05d giữ FP fp_k∈{1,2} lớp down_proj có max\|x\| lớn nhất (tự chọn từ calib web), W6/W8 absmax, Llama + Qwen3-1.7B (2 model G4 FAIL/không khác biệt), seed 0. Tiêu chí: Llama W8 static cg_web không sụp (excess < 0.3) và ≥10% tốt hơn control → mở lại G4 cho Llama | code e2.py `fp_k`, plan v176-e05d-* |
| D-176-21 | 12/12 00:45 | E05c Qwen3-4B s0 xác nhận G4 PASS (2 seed). E05d q17b k1: giữ FP lớp 2 → hết sụp, W8 static cg_web −30% (+0.052 vs +0.074), W6 −86% → G4 PASS cho Qwen3-1.7B theo protocol pivot. Chờ Llama k1/k2 để quyết G4 ≥2 họ; nếu Llama pass → chạy E05d cho q4b/q25 (đồng nhất protocol) rồi mở wave 2 | RESEARCH_FINDINGS §E05d |
| D-176-22 | 12/12 01:05 | E05d Llama k1 (FP lớp 1): W8 static cg_web +0.15 vs +0.34 (−56%), W6 −65%, không sụp → **G4 PASS trên Llama + Qwen3-1.7B + Qwen3-4B + Qwen2.5 (≥2 họ)** với protocol k=1. Ablation k=2: lợi W8 gần mất → claim thu hẹp: lợi ích tập trung ở bit thấp/lớp outlier. G3 Llama re-check post-hoc (bỏ lớp 1): E02 0.950 (biên), E04 −9% vs control → G3 = PASS có điều kiện (đánh dấu post-hoc; E12 phải pre-register protocol k=1). Bước tiếp: chờ q4b/q25 k1 xác nhận, rồi thiết kế wave 2 theo thứ tự E06/E07 trước | RESEARCH_FINDINGS §E05d Llama |
| D-176-23 | 12/12 01:55 | E05d q4b k1 + q25 k1 xong → **G4 PASS 4/4 model (2 họ) setting A, protocol k=1**. Phát hiện lỗi protocol setting B (lớp FP chọn theo pool web) → sửa: chọn theo pool của từng setting; chạy lại q4b k1 s1. Wave 2 (E06 strong baselines OmniQuant/FlatQuant/SpinQuant) là việc code lớn → thiết kế, chưa push job | RESEARCH_FINDINGS §E05d Qwen3-4B |
| D-176-24 | 12/12 02:00 | **Mở wave 2 (E06a)** theo quy tắc chủ dự án (G4 PASS 4/4, G3 PASS có điều kiện). Baseline mạnh đầu tiên = rotation trực giao ngẫu nhiên chia sẻ (QuaRot/SpinQuant không train) cho down_proj; so rot / rot_smoothT / rot_cg với identity/smoothT/cg_web. Protocol k=1, per-setting FP layer, W6/W8, 4 model × 2 seed, seed calib mới (10, 11). Kiểm FP-exact của rotation: sai số 4e-5 ở 16 bit. Gate E06: CellGuard (hoặc rot_cg) phải hơn baseline mạnh nhất tái lập được; nếu rot ≥ cg thì thu hẹp claim thành 'gauge bổ sung cho rotation' | code e2.py `rot`, plan v176-e06a-* |
| D-176-25 | 12/12 02:50 | E06a q17b: rotation đơn thuần thắng CellGuard 4–20× → claim 'CellGuard độc lập' FAIL gate E06, **thu hẹp claim**: gauge tối ưu mục tiêu thật làm bổ sung cho rotation (rot_cg −52% vs rot ở W6; smoothT trên rotation = 0). W8 sau rotation ≈ FP, nên mở E06b: W4/W5 với rotation (4 model, seed 20) | RESEARCH_FINDINGS §E06a |
| D-176-26 | 12/12 03:20 | E06a 7/8: rot_cg thắng rot trên mọi ô (4 model, 2 họ, iid/math/code), W6 −37…−87%; rot_smoothT ≈ 0. **Gate E06 (claim thu hẹp 'gauge bổ sung rotation') PASS**. Tiếp theo theo thứ tự plan: chờ E06b (W4/W5), rồi E07/E08 (format, held-out family). Hạn chế đã biết: rotation là random, chưa phải SpinQuant học được, chưa có OmniQuant/FlatQuant chính thức → phải ghi rõ trong claim | RESEARCH_FINDINGS §E06a summary |
| D-176-27 | 12/12 04:05 | Chủ dự án duyệt: baseline mạnh thật + mở rộng toàn bộ linear + E10/E11 + prereg E12 + chẩn đoán calib trộn. E06c: baseline học được cho down_proj — lrot (xoay học kiểu SpinQuant, Cayley block 256 sau xoay ngẫu nhiên, STE-Adam trên lỗi output lớp), flat (FlatQuant-style Kronecker 64×m khả nghịch + clip học), omni (OmniQuant-style LET+LWC, không shift vì down_proj không bias); + gauge trên lrot/flat. Đều FP-exact (test). Giới hạn ghi rõ: bản tái hiện layer-wise, không phải code chính thức (offline Kaggle, không train end-to-end). W4/W6 static, 4 model, seed 30 | code baselines.py, plan v176-e06c-* |
| D-176-28 | 12/12 04:15 | E07all: lượng tử **toàn bộ linear** (q/k/v, o, gate/up, down) W/A static; transform chung cho linear cùng input, fit trên input của nhóm; luật FP k=1 chỉ cho down_proj. Kiểm: 16-bit ≡ FP (sai 1e-4), hỗ trợ bias qkv (Qwen2.5). e07a: W4/6/8 identity/smoothT/cg/rot/rot_cg; e07b: + lrot/flat/omni (+gauge) W4/6. 4 model | code eall.py, plan v176-e07* |
| D-176-29 | 12/12 04:20 | E10: đánh giá hành vi mô hình all-linear W6 — 6 task zero-shot (ARC-e/c, HellaSwag, PIQA, WinoGrande, BoolQ; 500 item cố định) + GSM8K 4-shot (100 câu), 10 phương pháp, 4 model; dữ liệu offline qua dataset công khai mới (alias @EVAL, chỉ chứa split benchmark công khai). E11: microbench độ trễ transform online (gauge, xoay dense, block-Hadamard, Kronecker, int8 GEMM; INT4/NVFP4 native báo unsupported) trên GPU RTX | code e10.py, e11.py |
| D-176-30 | 12/12 04:20 | Chẩn đoán calib trộn: giả thuyết = scale absmax tĩnh tính trên mẫu con ngẫu nhiên của pool trộn (n/3 mỗi pool) là thống kê cực trị, phụ thuộc token cực trị có được rút hay không → bất ổn theo seed. E05e chạy lại q4b seed 0 + seed 2,3 có dump sa_web/sa_mix/absmax từng pool. PREREG_E12.md (DRAFT): luật FP k=1 ghi rõ là một phần phương pháp; chỉ setting A; so sánh chính duy nhất; chốt trước khi chạy E12 | PREREG_E12.md |

## D-176-31 — E06c closed (2026-12-12)
- rot_cg beats the strongest standalone comparator in 8/8 cells (4 models × W4/W6, down_proj). The gauge stacks on lrot and flat.
- The OmniQuant-lite and SpinQuant-lite re-implementations are weak: lite lrot is often worse than its random init. The paper must label them "lite". flat is the credible strong baseline.
- **E12 comparator:** max-strength of {rot, lrot, flat}, picked per model on the dev split before the test runs.

## D-176-32 — E07 closed (2026-12-12)
- The gauge-on-rotation gain transfers to all-linear W6/W4 in 16/16 cells. W8 is 3/4; Llama is worse by +0.005 nats.
- The Llama gain varies strongly by seed: −15% vs −63% at W4. E12 primary = **W6A6 all-linear**, as already drafted. W4 is secondary. W8 is reported, not claimed.

## D-176-33 — mix-calibration instability explained (2026-12-12)
- E05e: the mix setting needs its own FP-layer pick. That layer depends on the subsample (16 or 6 across seeds). With the per-setting rule, 4/4 runs are stable.
- The earlier note "cause unknown" is superseded. Setting B stays appendix-only; E12 primary = setting A.

## D-176-34 — E10 closed (2026-12-12)
- Downstream confirms the NLL result. Pooled zero-shot: flat_cg > flat on 4/4 models (significant); rot_cg > rot on 4/4 by sign, 2/4 significant.
- E12 secondary endpoint: pooled zero-shot accuracy, n = 500 per task, 3 seeds.
- All wave-2 jobs are done; the launcher is idle. Next: freeze PREREG_E12 (comparator = best of {rot, lrot, flat} per model on dev; primary W6A6 all-linear; held-out models). Held-out model assets are needed — waiting for the owner's choice of models.

## D-176-35 — PREREG_E12 frozen at commit `e6f75850` (2026-12-12)
- Held-out models: Mistral-7B-v0.3 and OLMo-2-1124-7B. Both are Apache-2.0, non-gated, from two new families, and uploaded as public Kaggle assets `qr-ho-mistral7b` and `qr-ho-olmo7b`.
- Primary: W6A6 all-linear static excess NLL. rot_cg is compared against the best of {rot, lrot, flat}, chosen on the test windows (conservative). Seeds 100/101/102; 6 jobs plus 2 downstream jobs.
- Frozen code: `eall.py`, `baselines.py`, `geometry.coord_scan`, `analyze_e12.py`, `analyze_e10.py` at `e6f75850`. Any later change to these is a deviation and gets its own entry.
- The OLMo jobs are added to the plan once its asset upload completes (the same frozen config, env `E12_OLMO_READY`).
- **Asset note (before any E12 job; not a deviation):** the official OLMo-2-1124-7B checkpoint is stored in fp32 (29 GB). The asset is a shard-wise bf16 cast (14 GB), recorded in its manifest. FP reference = this checkpoint, loaded as fp32 like every other model. Mistral-7B-v0.3 is the official bf16 HF shards; the duplicate `consolidated.safetensors` was dropped.

## D-176-36 — E12 result (preregistered held-out test)
- The primary criterion is met: W6A6 all-linear static, rot_cg beats the strongest comparator on 2/2 held-out models from two new families. Mistral shows −92% excess, CI [−0.185, −0.119]. OLMo shows −26% excess, CI [−0.080, −0.054], over all 3 seeds (final; s100 arrived after the first write-up and did not change the verdict).
- The W4A4 secondary fails on the collapse rule for every method, including rot_cg, even though rot_cg roughly halves the excess. The paper claim is scoped to W6A6/W8 static; W4A4 is reported as a limitation.
- Downstream confirms the gain: pooled zero-shot +2.1 / +5.9 pp, GSM8K +17 / +46 pp.
- No deviations from `e6f75850`; analysis scripts were run unchanged.

## D-176-37 — Đóng khung chat V17.5/V17.6 (2026-12-13)
- Không còn job nào chạy hoặc chờ. Tác vụ hẹn giờ đánh thức đã được **xoá** theo yêu cầu chủ dự án (13/12 ~06:15 UTC). Phiên sau phải tự tạo lại nếu chạy job mới.
- Tài khoản: k01–k07 + t01 rảnh, k08–k10 đã trả.
- Bàn giao đầy đủ: `../FINAL_REPORT_V17.5_V17.6.md`. Việc tiếp theo, chờ chủ dự án duyệt: `NEXT_ACTIONS.md`. Ưu tiên 1 là chạy baseline chính thức + "+cg".
