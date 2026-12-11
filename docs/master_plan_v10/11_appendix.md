# Phụ lục A. Ký hiệu và thuật ngữ

| Ký hiệu / thuật ngữ | Nghĩa |
|---|---|
| $W\in\mathbb R^{m\times n}$, $\Delta$ | Ma trận trọng số (m hàng đầu ra, n cột đầu vào); sai số lượng tử $\hat W - W$ |
| $A = \sum_t x_tx_t^\top$ | Hiệp phương sai đầu vào (Hessian GPTQ) |
| $G = \frac1T\sum_t g_tg_t^\top$, $g_t=\partial\ell_t/\partial y_t$ | Hiệp phương sai gradient đầu ra |
| $f_r = G_{rr}$ | Output-Fisher theo hàng |
| $s_{rc}=\sum_t g_{tr}^2x_{tc}^2$ | Fisher thực nghiệm chéo theo phần tử |
| $E_r(b)$ | Sai số đầu ra của hàng r ở b bit, đo bằng backend |
| $\mathcal B$ | Tập mức bit hoặc định dạng cho phép |
| bpw | Bit mỗi trọng số theo sổ byte thật (gồm metadata) |
| $m$, $m'$ | Biên quyết định (top-1 minus top-2) trước và sau lượng tử |
| $c(b), \sigma(b)$ | Hệ số co và thang nhiễu của biên |
| $N^*(b)$ | Độ dài hoặc số distractor an toàn |
| TV | Total variation, tổng biến thiên (giữa hai phân phối, hoặc theo thời gian của một hàng attention) |
| MCC | Margin-Crossing Census (B-01) |
| tier | Phân bổ bit theo đơn vị (hàng/cột) từ tập rời rạc |
| sink | Token nhận attention lớn bất kể nội dung (thường là token đầu) |
| GPTQ act / noact | GPTQ có / không sắp cột theo diag(H) |
| ledger | Sổ byte thật |

# Phụ lục B. Danh mục tài liệu tham khảo

**Quy ước:**

- **[V]**: agent đã đối chiếu tiêu đề và ngày qua arXiv API trong phiên này.
- **[V+]**: đã đọc phần liên quan.
- **[S]**: chỉ thấy qua snippet.
- **[C]**: bài kinh điển, mã arXiv theo hiểu biết, nên đối chiếu lại khi viết bài.
- **[U]**: do tài liệu V10-PROPOSAL dẫn, chưa kiểm độc lập trong phiên này.

| Mã | Tên (rút gọn) | Nhãn |
|---|---|---|
| 2210.17323 | GPTQ | [C] |
| 2306.00978 | AWQ | [C] |
| 2208.11580 | Optimal Brain Compression / OBQ | [C] |
| 2004.10568 | AdaRound | [C] |
| 2102.05426 | BRECQ | [C] |
| 2308.13137 | OmniQuant | [C] |
| 2211.10438 | SmoothQuant | [C] |
| 2307.13304 / 2402.04396 | QuIP / QuIP# | [C] |
| 2401.06118 | AQLM | [C] |
| 2406.11235 | QTIP | [C] |
| 2404.00456 | QuaRot | [C] |
| 2405.16406 | SpinQuant | [C] |
| 2406.01721 | DuQuant | [C] |
| 2410.09426 | FlatQuant | [C] |
| 2410.05265 | PrefixQuant | [C] |
| 2306.03078 | SpQR | [V] |
| 2306.07629 | SqueezeLLM | [V] |
| 2306.02272 | OWQ | [V] |
| 2405.17233 | CLAQ | [V] |
| 2405.14917 | SliM-LLM | [V] |
| 2412.14590 | MixLLM | [V] |
| 1905.03696 / 1911.03852 / 2011.10680 | HAWQ / V2 / V3 | [C] |
| 1503.05671 | K-FAC (Martens & Grosse) | [C] |
| 2410.19103 | TesseraQ | [V+] |
| 2602.02546 | D²Quant | [V] (số liệu [S]) |
| 2608.15567 | SchurQuant | [V] |
| 2505.22988 | YAQA | [V] |
| 2507.18553 | GPTQ as Babai's nearest plane | [V] |
| 2411.17525 | HIGGS (linearity theorem) | [V] |
| 2509.20214 | Q-Palette | [V] |
| 2505.12988 | Optimal Formats for Weight Quantisation | [V] |
| 2506.05664 | BAQ | [V+] |
| 2505.03031 | Radio | [V] |
| 2603.04956 | WaterSIC | [V+] |
| 2609.14706 | WaterKron / FlipFlop Hessian | [V] |
| 2605.13768 / 2601.17187 | High-Rate Quantized MatMul II / I | [V] |
| 2611.01669 | How Much Does Random Rotation Help GPTQ? | [V] |
| 2608.25188 | The Great Inversion | [V+] |
| 2610.30480 | FIGFLEX | [V+] |
| 2611.28607 | BitShare | [V] |
| 2607.14618 | PolyQ | [V] |
| 2508.02343 | MicroMix | [V] |
| 2412.14363 | ResQ | [V] |
| 2611.21974 | Beyond Bitwidth | [V] |
| 2601.11663 | Activation Sensitivity as a Unifying Principle for PTQ | [V] |
| 2505.07004 | GuidedQuant | [V] |
| 2503.01820 | RSQ | [V] |
| 2612.01177 | QWER | [V] |
| 2609.36828 | OnPTQ (multimodal) | [V+] |
| 2503.01901 | PQI / ReQuant | [V] |
| 2611.12634 | Second-order linear response vs quantization mismatch | [V] |
| 2410.17170 | Self-calibration for LM quantization | [V] |
| 2611.40586 | SelfQuant | [V] |
| 2606.25519 | Quantization Inflates Reasoning | [V] |
| 2609.06557 | Hidden in Plain Sight (Adam v̂ saliency) | [V+] |
| 2402.02750 | KIVI | [V] |
| 2401.18079 | KVQuant | [V] |
| 2403.05527 / 2405.14256 / 2406.03482 / 2502.02617 / 2504.19874 | GEAR / ZipCache / QJL / PolarQuant / TurboQuant | [V] |
| 2403.01241 | IntactKV | [C] |
| 2309.17453 | StreamingLLM (attention sinks) | [C] |
| 2402.17762 | Massive Activations | [C] |
| 2503.24358 | SQuat | [V] |
| 2605.03562 | HeadQ (đã rút v3) | [V] |
| 2605.26266 | Quantized Keys Steal Attention | [V] |
| 2606.03458 | KVarN | [V] |
| 2606.24033 | Block-GTQ | [V] |
| 2608.14191 / 2608.04074 | AATC / NOVA-KV ("Spend Bits Where Queries Look") | [V] |
| 2610.15384 | E8 lattice key quantization | [V] |
| 2611.38968 | Joint KV + recurrent-state quantization | [V+] |
| 2612.08134 | Locating Visual Information in Hybrid Linear-Attention VLMs | [V] |
| 2607.23390 | When Can Depth Replace Precision? | [V] |
| 2510.03275 | SDQ-LLM | [V] |
| 2510.26771 | STaMP | [V] |
| 2310.07240 | CacheGen | [V] |
| 2609.22101 | Context Poisoning as Extreme-Value Attention Interference | [V] |
| 2611.04169 | Length Is Cheap, Competition Is Not | [V] |
| 2501.19399 | Scalable-Softmax | [V] |
| 2505.20276 | Does quantization affect long-context tasks? | [V] |
| 2605.18079 | Low-precision softmax transformer expressivity | [V] |
| 2210.02671 | Merrill & Sabharwal (log-precision transformers) | [S] |
| 2605.23081 | ThriftAttention | [V] |
| 2608.28911 | SemKV | [V] |
| 2510.05373 | KVLinC | [V] |
| — | "Length, Not Bit Width" (NeurIPS 2026 workshop poster) | [S] |
| 2504.04823 | Quantization Hurts Reasoning? | [V+] |
| 2606.00206 | Quantized reasoning models think they need to think longer | [V] |
| 2606.15682 | ReQAT | [V] |
| 2608.06564 | Which Decisions Low-Bit Quantization Breaks | [V] |
| 2604.19884 | From Signal Degradation to Computation Collapse | [V] |
| 2609.26621 | Greedy Decoding Is Not Precision-Invariant | [V] |
| 2407.09141 | Accuracy is Not All You Need | [V] |
| 2311.01544 | Divergent Token Metrics | [V] |
| 2502.01754 | Coupled token generation | [V] |
| 2606.05688 / 2506.13329 / 2608.11212 | VSRAQ / EAQuant / Route-flip detection | [V] |
| 2606.06547 / 2611.30587 | FAIR-Calib / DECAL | [V] |
| 2411.14860 | Ex Uno Pluria | [V+] |
| 2511.22483 | Enhancing Trustworthiness with Mixed Precision | [V+] |
| 2510.10964 | Not All Bits Are Equal | [V] |
| 2605.05561 | BitCal-TTS | [V] |
| 2504.10478 | Weight Ensembling Improves Reasoning | [V] |
| 2502.11027 | Sampling diversity in LLM inference | [V] |
| 2609.26708 / 2610.29378 / 2610.15259 | OPD / OnQ / RECAP | [V] |
| 2603.22324 | DAQ | [V+] |
| 2611.32064 | Surgical Fine-Tuning (rounding swallows updates) | [V] |
| 2602.13953 | QuRL | [V] |
| 2511.08567 | The Path Not Taken | [V] |
| 2505.11711 | RL Finetunes Small Subnetworks | [V] |
| 2509.04259 | RL's Razor | [V] |
| 2410.16454 / 2602.13151 | Unlearning failure via quantization / LoRA fix | [V] |
| 2511.07842 / 2506.20251 / 2605.15208 | CAQ / Q-resafe / Quantization undoes alignment | [V] |
| 2602.02581 | QuantLRM | [V] |
| 2609.39223 | QATFactory | [V] |
| 2402.10193 / 2406.08903 / 2312.05215 | BitDelta / Delta-CoMe / DeltaZip | [V] |
| 2310.10537 | Microscaling (MX) formats | [C] |
| 2408.11743 / 2405.04532 / 2310.19102 | Marlin / QServe / Atom | [C] |
| 2510.25602 | INT vs FP fine-grained formats | [V] |
| 2509.23202 | MR-GPTQ for MXFP4/NVFP4 | [V] |
| 2502.02631 | ParetoQ | [V] |
| 2508.18609 | 2-bit "phase transition" | [V] |
| 2610.11245 | ReadKV | [U] |
| 2605.20868 | Runtime-Certified Bounded-Error Quantized Attention | [U] |
| 2604.15356 | Sequential KV Cache Compression via Probabilistic Language Tries | [U] |
| — | ADKV (NeurIPS 2026 listing); MixKVQ (ACL 2026) | [U] |

# Phụ lục D. Nhật ký thay đổi phạm vi (§9 của prompt)

| ID | Thay đổi | Từ | Sang | Lý do (bằng chứng) |
|---|---|---|---|---|
| SC-01 | Nguồn thẩm quyền thực nghiệm | `main` V9.1 (0 GPU-h) | Nhánh `gpu-tier-quant` V10–V14 | Khoảng 280 job GPU có protocol khoá |
| SC-02 | Hướng chính | Chưa có (V9.1); TV-NS là ưu tiên thu thập thông tin ([U]) | Hybrid KRONOS-Tier + lý thuyết hai chế độ | [VSF] tier; [DIS] TV-NS (V10 + D-VNS) |
| SC-03 | Lý thuyết waterfilling | log(AM/GM) liên tục | Knapsack rời rạc có kẹp + luật hoà vốn | T3 ρ = 0,065 [DIS] |
| SC-04 | Trục phân bổ | Chỉ hàng (tier) hoặc nhóm cột (SliM) | Trục theo module | D-KFAC [PRE] |
| SC-05 | Fisher k/v | Đầy đủ | Tuỳ chọn tách sink | D-KTOK [PRE] |
| SC-06 | FORQ | Ứng viên chính ([LG]) | Loại | [DIS] V10 + QWER/2601.11663 |
| SC-07 | Sigma-delta KV | Ứng viên NOVEL ([WV] I-4) | Loại trên K; V chỉ còn một ô E11 | [DIS] V10 + D-VNS |
| SC-08 | KV | MSE / noise shaping | Thước đo TV/KL + luật độ dài | D-KTAIL [PRE] |
| SC-09 | Định vị 2 bit | Claim thắng | Chỉ là chế độ stress | Prior art 2 bit mạnh hơn nhiều (Phần III) |
| SC-10 | Thống kê | Bootstrap + Holm | Thêm MDE và power theo [U] | §VI.1 |

# Phụ lục E. Chi tiết các chẩn đoán CPU của phiên này

Mọi script và output JSON nằm trong `docs/master_plan_v10/diagnostics/` (đã commit). Đều chạy trên CPU (4 luồng) với torch 2.15.0+cpu và transformers 5.27.0, mô hình `Qwen/Qwen3-0.6B-Base` (fp32), dữ liệu WikiText-2 raw (Salesforce/wikitext, parquet).

Nhãn chung: **[PRE]**, vì là một mô hình nhỏ, 1 seed và chưa khoá protocol.

## E.1 D-KFAC: tách được của độ nhạy theo phần tử (`kfac_sep.py`)

- **Dữ liệu:** 8 cửa sổ × 512 token WikiText-2 train, chọn ngẫu nhiên (seed 1).
- **Cách làm:** hook mọi Linear trừ `lm_head`; backward của loss LM.
- **Với mỗi ma trận:**
  - $s_{rc}=\sum_t g_{tr}^2x_{tc}^2$ (chính xác);
  - $f_r$, $a_c$;
  - R² của $\log s = \alpha_r+\beta_c$;
  - R² của dạng K-FAC plug-in $\log(f_ra_c/T)$;
  - phương sai log theo hàng và theo cột;
  - tỉ số thiệt hại $\sum s^{\text{sep}}E/\sum sE$ với $E$ là sai số RTN 3 bit g128 bình phương;
  - Jaccard top-12%.

**Trung vị trên 196 ma trận:**

| Chỉ số | Trung vị | Min | Max |
|---|---|---|---|
| R² log-cộng tính | 0,965 | 0,840 | 0,993 |
| R² K-FAC plug-in | 0,904 | −0,458 | 0,990 |
| Var log hàng | 0,734 | 0,025 | 3,649 |
| Var log cột | 0,885 | 0,305 | 2,745 |
| Tỉ số thiệt hại sep/exact | 1,005 | 0,774 | 27,3 |
| Jaccard top-12% | 0,660 | 0,102 | 0,931 |

**Theo module (trung vị):**

| Module | R² add | R² K-FAC | Var hàng | Var cột | Tỉ số thiệt hại | Jaccard |
|---|---|---|---|---|---|---|
| q_proj | 0,981 | 0,974 | 2,135 | 0,739 | 0,990 | 0,838 |
| k_proj | 0,965 | **0,525** | 0,775 | 0,828 | **3,875** | 0,508 |
| v_proj | 0,968 | **0,215** | 0,643 | 0,839 | **6,986** | 0,328 |
| o_proj | 0,975 | 0,921 | **0,053** | 1,073 | 1,066 | 0,800 |
| gate_proj | 0,946 | 0,934 | 0,995 | 1,104 | 0,987 | 0,660 |
| up_proj | 0,961 | 0,949 | 0,971 | 1,109 | 0,979 | 0,705 |
| down_proj | 0,940 | 0,869 | **0,054** | 0,949 | 0,971 | 0,708 |

**Theo độ sâu** (R² add / var hàng / var cột): o_proj và down_proj có var hàng 0,03–0,09 ở **mọi** lớp 0, 7, 14, 21, 27. Var hàng của q_proj là 1,4–3,0. Var hàng của up_proj tăng theo độ sâu, từ 0,18 lên 3,65. Cấu trúc này ổn định trong mô hình.

## E.2 D-KTOK: vì sao K-FAC plug-in sai ở k/v (`kfac_tok.py`)

Dùng 3 cửa sổ × 512 token. Với mỗi Linear, tính tương quan theo token giữa $\log\|g_t\|^2$ và $\log\|x_t\|^2$, tỉ số plug-in/exact, và phần năng lượng của token 0.

| Module | corr(log g², log x²) | plug-in / exact | phần x² của token 0 | **phần g² của token 0** |
|---|---|---|---|---|
| q_proj | +0,246 | 0,99 | ≈ 0 | 0,0000 |
| k_proj | +0,000 | 3,89 | ≈ 0 | **0,889** |
| v_proj | −0,002 | 3,83 | ≈ 0 | **0,905** |
| o_proj | −0,032 | 1,06 | ≈ 0 | 0,0019 |
| gate_proj | +0,099 | 0,98 | ≈ 0 | 0,0000 |
| up_proj | +0,076 | 0,99 | ≈ 0 | 0,0001 |
| down_proj | +0,005 | 0,97 | ≈ 0 | 0,0016 |

**Diễn giải.** Token đầu của mỗi cửa sổ đóng vai attention sink. Mọi query phụ thuộc $k_0, v_0$, nên khoảng 90% năng lượng gradient đầu ra của k_proj/v_proj nằm ở đó.

Năng lượng input của token 0 (sau RMSNorm) thấp hơn trung bình khoảng 3,9×. Vì vậy tích các biên ước lượng quá mức thiệt hại khoảng 3,9×.

**Cảnh báo.** Cửa sổ WikiText không có BOS. Trong triển khai thật, sink thường là BOS hoặc token hệ thống. E04 và E06 phải kiểm với BOS, ngữ cảnh dài và nhiều sink.

## E.3 D-KTAIL: lượng tử K, đuôi score, vị trí (`ktail.py`)

- **Thiết lập:**
  - 3 cửa sổ × 2048 token WikiText-2 test; H_q ước lượng trên 2 cửa sổ train riêng.
  - Mọi key (post-RoPE) của mọi lớp bị lượng tử; V FP16.
  - KIVI-style per-channel theo block 128 token.
  - Thống kê attention ở các lớp 0, 7, 14, 21, 27.
- **Kết quả:** bảng ở §V.4.2, cùng các chỉ số sau (trung bình 5 lớp).

| Bit | Quantizer | sd score err | p99.9 | max | emax theo vị trí [0,128) → [1024,2048) | TV attention (bin cuối) |
|---|---|---|---|---|---|---|
| 2 | tok | 3,44 | +8,21 | +15,3 | 1,00 → 5,66 | 0,561 |
| 2 | chan | 0,90 | +3,31 | +7,09 | 1,86 → 2,80 | 0,190 |
| 2 | chanclip | 0,83 | +3,00 | +6,19 | 1,73 → 2,60 | 0,183 |
| 2 | chanqm | 0,77 | +2,94 | +6,38 | 1,53 → 2,34 | 0,159 |
| 3 | tok | 2,65 | +6,87 | +13,1 | 1,83 → 5,06 | 0,486 |
| 3 | chan | 0,39 | +1,42 | +2,92 | 0,88 → 1,27 | 0,088 |
| 3 | chanclip | 0,37 | +1,35 | +2,92 | 0,84 → 1,21 | 0,109 |
| 3 | chanqm | 0,33 | +1,27 | +2,74 | 0,68 → 1,01 | 0,069 |

**Đọc kết quả:**

- emax là trung vị theo query của max sai số score dương trên các key nhân quả của nó. Tỉ số giữa hai bin xấp xỉ 1,44–1,53 với các quantizer per-channel. Dự đoán Gauss–cực trị cho số key trung bình 64 → 1536 là $\sqrt{2\ln N}$: 2,88 → 3,83, tức 1,33×. Quan sát dốc hơn một chút, phù hợp với đuôi nặng hơn Gauss nhẹ. Với per-token (outlier), tỉ số là 2,8–5,6×.
- Ở K3, chanclip có sd và p99.9 thấp hơn chan nhưng TV và ΔNLL cao hơn (thành phần thiên lệch tương quan). Xem §II.5.3 và C-01.

## E.4 D-VNS: kiểm tra TV-NS của [U] trên LLM thật (`vns.py`)

- **Thiết lập:** 3 × 2048 token WikiText-2 test. Chỉ V bị lượng tử, K FP16. Grid per-token bất đối xứng.
- **Writer:** $z_t=v_t+\alpha u_{t-1}$, $\hat v_t=Q(z_t)$, $u_t=z_t-\hat v_t$, reset u ở biên block B = 32 (đúng như mô tả trang 13 của [U]).
- **Kết quả:**

| V-bit | Quantizer | α | ΔNLL (trung bình) | ΔNLL theo chuỗi (3 chuỗi) |
|---|---|---|---|---|
| 2 | per-token | 0 | +0,3257 | 0,325 / 0,300 / 0,352 |
| 2 | per-token | 0,5 | +0,3406 | 0,365 / 0,292 / 0,365 |
| 2 | per-token | 1 | +0,7030 | 0,730 / 0,641 / 0,738 |
| 2 | per-channel | 0 | +0,3784 | 0,492 / 0,310 / 0,333 |
| 3 | per-token | 0 | +0,0339 | 0,027 / 0,032 / 0,043 |
| 3 | per-token | 0,5 | +0,0431 | 0,043 / 0,037 / 0,049 |
| 3 | per-token | 1 | +0,0690 | 0,065 / 0,072 / 0,070 |
| 3 | per-channel | 0 | +0,0284 | 0,020 / 0,034 / 0,031 |

NLL FP16 = 2,6133. Với α = 1, cả 3/3 chuỗi đều xấu hơn α = 0 ở cả V2 và V3. n = 3 chuỗi là quá nhỏ để có khoảng tin cậy chặt, nhưng dấu hiệu nhất quán.

- Mean temporal TV của hàng attention (vị trí > 256, mọi lớp và head) là **1,158** (tối đa 2).

**Kết luận** [PRE]: trên LLM thật, feedback α = 1 làm thiệt hại tăng khoảng 2×; α = 0,5 không có lợi. Điều này nhất quán với [VSF] V10 (Qwen3-1.7B, B = 128) và với phản ví dụ "spike" của chính [U].

# Phụ lục F. Mục nhật ký quyết định đề xuất (thêm vào `state/decision_log.md`)

| ID | Ngày | Quyết định đề xuất | Trạng thái |
|---|---|---|---|
| D-004 | 2026-12-10 | Công nhận nhánh `gpu-tier-quant` (V10–V14) là nguồn thẩm quyền thực nghiệm cho hướng tier; chọn Hybrid KRONOS-Tier + lý thuyết hai chế độ làm hướng chính đề xuất; dự phòng H2 (vượt biên), H3 (KV); loại FORQ, sigma-delta K | Chờ người dùng |
| D-004b | 2026-12-10 | Hợp nhất tài liệu V10-PROPOSAL [U]: giữ nguyên văn (Phụ lục G); TV-NS hạ thành một ô trong E11 dựa trên V10 + D-VNS; tiếp nhận power analysis và output contract | Chờ người dùng |

# Phụ lục G. Nguyên văn tài liệu "V10-PROPOSAL" (24 trang)

Các trang tiếp theo là bản PDF gốc do chủ dự án cung cấp, ghép nguyên văn, không chỉnh sửa. Đánh số trang của bản gốc ("x / 24") được giữ nguyên. Cách hợp nhất với kế hoạch này nằm ở Phần X.
