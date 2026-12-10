# Phần III. Tài liệu và prior art

## III.1 Phương pháp tra cứu và giới hạn

- **Nguồn.** Ba nguồn được dùng:
  - 127 paper của [H] (P001–P127, 30 review);
  - khảo sát của [WV] (`docs/01_survey.md`);
  - hai lượt tra cứu mới trong phiên này (10/12/2026). Hai agent chạy 126 truy vấn và gọi công cụ, đối chiếu mã arXiv qua arXiv API (ký hiệu [V] và [V+]).
- **Quy tắc novelty.** Một ý tưởng **không** được coi là mới chỉ vì không tìm thấy bài cùng tên. Mỗi ý tưởng được phân rã thành (cơ chế, đối tượng, chế độ, bằng chứng). Nó chỉ là mới nếu *tổ hợp* đó chưa có, **và** phần mới có hệ quả đo được.
- **Giới hạn.**
  - Một số mã chỉ thấy qua snippet [S], nên còn cần xác minh.
  - Thời điểm hiện tại là 12/2026, nên các bài 2026 có thể chưa qua bình duyệt.
  - Hội nghị đích (NeurIPS 2027) có thể có bài đồng thời: cần chạy lại tra cứu mỗi 2 tuần (`state/watch_queries.md`).

## III.2 Bản đồ theo cụm

### III.2.1 PTQ trọng số: làm tròn và tái tạo

| Bài | Mã | Ý chính | Liên quan |
|---|---|---|---|
| GPTQ | 2210.17323 | Hessian $XX^\top$, Cholesky, bù sai số theo cột | Backbone của tier |
| GPTQ ≡ Babai nearest plane | 2507.18553 [V] | Hình học lattice của GPTQ | Lý thuyết §II.3 |
| AWQ | 2306.00978 | Scale theo kênh input dựa trên activation | Nền trực giao (V13) |
| OBQ/OBC | 2208.11580 | Optimal Brain Quantization | Nguồn gốc |
| AdaRound, BRECQ | 2004.10568, 2102.05426 | Làm tròn học được, tái tạo theo block | Backend mạnh hơn |
| OmniQuant | 2308.13137 | Clipping và biến đổi học được | Baseline |
| TesseraQ | 2410.19103 [V+] | Tái tạo theo block, khởi tạo bằng AWQ. Llama-2-7B W2 g128 **6,82** (GPTQ 36,77) | **Backend mạnh. Mức tuyệt đối ở 2 bit tốt hơn tier+GPTQ rất nhiều** |
| D²Quant | 2602.02546 [V; số liệu S] | Llama-3.1-8B W2 11,54 | Như trên |
| YAQA | 2505.22988 [V] | Làm tròn thích nghi theo KL đầu-cuối, Hessian Kronecker | Đối thủ về "độ cong đúng" |
| SchurQuant | 2608.15567 [V] | Tối ưu rời rạc 2–3 bit | Đối thủ 2026 |

**Hệ quả quan trọng [LIT].** Ở 2 bit, mức PPL tuyệt đối của tier+GPTQ (Llama-3-8B W2g64 73,7) **kém xa** các phương pháp tái tạo hoặc VQ (khoảng 9–14). Bài chính vì vậy **không được** định vị là "SOTA 2 bit". Cách định vị đúng là "lớp phân bổ trực giao với backend làm tròn". Phải chứng minh lớp này cộng thêm được trên một backend mạnh, ít nhất ở 3 bit (E20).

### III.2.2 Biến đổi và rotation

QuaRot 2404.00456, SpinQuant 2405.16406, DuQuant 2406.01721, FlatQuant 2410.09426, QuIP 2307.13304 / QuIP# 2402.04396 (incoherence), SmoothQuant 2211.10438. Ngoài ra có tổng quan "The Great Inversion" 2608.25188 [V+]: mã hoá linh hoạt về phân bổ thì thưởng cho sự *tập trung*, còn GEMM scale-chung thì thưởng cho sự *làm phẳng*. Bài này nêu "đưa mã hoá linh hoạt phân bổ trở lại đường suy luận" là **bài toán mở**.

Liên quan đến dự án:

- Theo [VSF] T4, rotation giữ nguyên phân tán của $f$, nên tier cộng thêm được trên rotation (V13, 5/5).
- Bất thường N12 (rotation + GPTQ kém ở 70B) phải được giải thích trước khi nộp.

### III.2.3 Mixed precision và phân bổ bit: đối thủ trực tiếp của tier

| Bài | Mã | Hạt (granularity) | Tín hiệu độ nhạy | Kernel | So với tier |
|---|---|---|---|---|---|
| HAWQ / V2 / V3 | 1905.03696, 1911.03852, 2011.10680 | Lớp | Hessian (trace) | Có (V3, INT) | Tier: theo hàng, output-Fisher, D–R đo được |
| HIGGS | 2411.17525 [V] | Lớp (quy hoạch động) | Định lý tuyến tính | FLUTE | Hạt thô hơn |
| Q-Palette | 2509.20214 [V] | Lớp, chọn scheme | Tối ưu thông tin cho trọng số Gauss hoá | CUDA | Hạt thô hơn; tối ưu về lý thuyết |
| Optimal Formats | 2505.12988 [V] | Tensor | Fisher/KL | — | Hạt thô hơn |
| OWQ | 2306.02272 | Cột yếu giữ FP16 | Hessian | — | Khác tín hiệu |
| CLAQ | 2405.17233 | Cột | Tỉ lệ outlier | — | Heuristic |
| SliM-LLM | 2405.14917 | Nhóm cột | Salience | Có | **Tier_slim thắng 4/4 [VSF]** |
| SpQR, SqueezeLLM | 2306.03078, 2306.07629 | Phần tử (dense + sparse) | Fisher (SqueezeLLM) | Có | Khác cấu trúc |
| MixLLM | 2412.14590 | **Feature đầu ra**, 4/8 bit | Độ nhạy toàn cục | INT8 tensor core | **Gần nhất về trục hàng** |
| BAQ | 2506.05664 [V+] | Cột, bit nguyên 0–15 | ½log₂(c/λ) (waterfilling) | Không | **Gần nhất về lý thuyết waterfilling + GPTQ**; kết quả yếu |
| Radio | 2505.03031 [V] | Nhóm, kẹp (0, 8) | sens·var | — | Waterfilling theo nhóm, đến khoảng 70B |
| WaterSIC | 2603.04956 [V+] | Cột (bước α_i = c/L_ii) | Cholesky | Không (mã hoá entropy) | Lý thuyết gần tối ưu. **Không phải định dạng cố định**; không tối ưu toàn cục giữa các lớp |
| WaterKron | 2609.14706 [V] | Hàng + cột | Hai phía | Không (entropy) | **Gần với "2-D Kronecker"**, nhưng mã hoá entropy |
| FIGFLEX | 2610.30480 [V+] | (kênh đầu ra × nhóm 128), {1,2,3,4} | Sai số GPTQ chưa bù | Bộ tăng tốc riêng | **Đối thủ phải thắng ở 2 bit** (Llama-2-7B 8,77) |
| BitShare | 2611.28607 [V] | Trong nhóm, 3 bin | Độ nhạy | Bộ giải mã 130 nm | Đối thủ phải thắng |
| PolyQ | 2607.14618 [V] | Kênh, {2,3,4,8,16}, hoán vị thành block đồng nhất | Activation | CPU SIMD | Gần về kỹ thuật tier + hoán vị |
| MicroMix | 2508.02343 [V] | Kênh, MXFP4/6/8 | Ngưỡng activation | **SM120** | Tiền lệ "tier định dạng gốc" |
| ResQ | 2412.14363 [V] | Không gian con PCA INT8/INT4 | PCA | Có | Hai tầng |
| Beyond Bitwidth | 2611.21974 [V] | Module, NVFP4/INT8 | — | B200 + vLLM | **Mọi lưới INT2 thoái hoá khi sinh** |

**[LIT] Kết luận novelty cho tier.** Bản thân "phân bổ bit theo hàng hoặc cột dựa trên độ nhạy" **không mới**.

Phần còn lại có thể bảo vệ được là *tổ hợp* sau:

1. Output-Fisher theo hàng, nhân với **đường D–R đo bằng chính GPTQ** (không dùng mô hình $c4^{-b}$), tối ưu chứng minh được trong ngân sách **sổ byte thật** (mọi phụ phí metadata), toàn cục trên toàn mô hình.
2. Lý thuyết: tier là tối ưu cho K-FAC với G chéo (§II.2).
3. Phân tích Kronecker theo module (§II.2, D-KFAC) và hiệu ứng sink lên k/v.
4. Lý thuyết chế độ rate thấp: kẹp tập bit và luật hoà vốn (§II.8). Theo agent, nhóm Polyanskiy nói rõ rate thấp (< 2 bit) là **mở**.
5. Bằng chứng trực giao với rotation và AWQ đến 70B.
6. Kernel bit-trộn ở decode.

Mục (2)–(4) là phần "khoa học". Mục (1), (5), (6) là phần "kỹ thuật". Mỗi mục đơn lẻ đều có tiền lệ gần, nên bài phải được viết quanh tổ hợp.

### III.2.4 Độ nhạy, Fisher, calibration

| Bài | Mã | Liên quan |
|---|---|---|
| K-FAC | 1503.05671 | Nền tảng của §II.2 |
| Activation Sensitivity as a Unifying Principle | 2601.11663 [V] | $H_D = X^\top D X$ với $D_{tt}=\|\nabla_{y_t}L\|^2$: **phủ phần dẫn xuất của FORQ** |
| GuidedQuant | 2505.07004 [V] | Trọng số theo gradient, nhóm theo kênh đầu ra |
| RSQ | 2503.01820 [V] | Token quan trọng (attention concentration) trong Hessian |
| QWER | 2612.01177 [V] | Hessian GPTQ trọng số theo KL, trên trace do mô hình lượng tử sinh (3 bit, Qwen3-4B-Thinking). AIME25 77,5 → 55,0 |
| OnPTQ | 2609.36828 [V+] | On-policy PTQ cho **MLLM**, rủi ro quyết định–hệ quả. Ghi chú: con số "fork đầu tiên chậm 3,54 token" thuộc **baseline ngây thơ**, không phải của OnPTQ |
| PQI / ReQuant | 2503.01901 [V] | Độ nhạy gradient/Hessian ước lượng thấp hàng bậc độ lớn |
| 2611.12634 | [V] | Phản ứng tuyến tính bậc hai: đúng tương đối, đuôi nặng; MoE phi bậc hai |
| Self-calibration, SelfQuant, "Quantization Inflates Reasoning" | 2410.17170, 2611.40586, 2606.25519 [V] | Calibration bằng trace tự sinh giúp mạnh (Qwen3-4B INT3 28% → 65%, theo snippet) |
| Hidden in Plain Sight | 2609.06557 [V+] | Dùng Adam $\hat v$ làm Fisher chéo để **tỉa**; chưa dùng cho lượng tử |

### III.2.5 KV cache

| Bài | Mã | Ý chính |
|---|---|---|
| KIVI | 2402.02750 [V] | K per-channel, V per-token |
| KVQuant | 2401.18079 [V] | Pre-RoPE, không đều, Fisher |
| GEAR, ZipCache, QJL, PolarQuant, TurboQuant | 2403.05527, 2405.14256, 2406.03482, 2502.02617, 2504.19874 [V] | Các họ cơ bản |
| IntactKV | 2403.01241 | Giữ KV của pivot token (sink) không lượng tử |
| SQuat | 2503.24358 [V] | Sai số K trực giao với không gian con của query: **gần với "lượng tử K theo metric query"** |
| HeadQ (đã rút v3) | 2605.03562 [V] | Hiệu chỉnh trong không gian score |
| Quantized Keys Steal Attention | 2605.26266 [V] | Nhiễu K trung bình 0 sinh bias qua exp(); hiệu chỉnh kỳ vọng |
| KVarN | 2606.03458 [V] | Sai số KV tích luỹ qua các bước decode |
| Block-GTQ | 2606.24033 [V] | Phân bổ rate theo block RoPE, chặn bằng sai số logit. TQ-MSE K3V2 cho AIME = 0 |
| AATC, NOVA-KV | 2608.14191, 2608.04074 [V] | Méo theo attention; giả định nhiễu trắng |
| E8 lattice keys | 2610.15384 [V] | K2V2 giữ 100% NIAH ở 4–16K |
| Joint KV + recurrent state | 2611.38968 [V+] | Error feedback theo thời gian **cho trạng thái hồi quy**, không cho KV |
| Context Poisoning as Extreme-Value Interference | 2609.22101 [V] | Biên phải tăng như $\Omega(\sqrt{\log N})$. Không có lượng tử |
| Length Is Cheap, Competition Is Not | 2611.04169 [V] | Số distractor cạnh tranh, không phải độ dài thô |
| Poster workshop NeurIPS 2026 "Length, Not Bit Width" | [S] | Lượng tử kéo vách đá độ dài vào trong; int8 ≈ int4 |
| Merrill & Sabharwal; 2605.18079 | [S]; [V] | Độ chính xác phải tăng theo log n |

**[LIT] Kết luận KV.**

- Sigma-delta theo trục token cho KV là **chưa có** (agent: NOVEL), nhưng nó đã **thất bại trên K** trong dữ liệu của chính dự án.
- Luật độ dài là **PARTIAL**: phần cực trị không có lượng tử đã có; vách đá thực nghiệm đã có; liên kết "bit → N*(b)" thì **chưa có**.
- "Thước đo đuôi score" và "error feedback tạo đuôi nặng" chưa thấy ai phát biểu.

### III.2.6 Lập luận, sinh dài, test-time scaling

| Bài | Mã | Ý chính |
|---|---|---|
| Quantization Hurts Reasoning? | 2504.04823 [V] | Mô hình lượng tử hưởng lợi ít hơn từ reasoning dài |
| Quantized reasoning models think longer | 2606.00206 [V] | PTQ mạnh làm CoT dài ra; tới 52% lỗi đã có đáp án đúng giữa trace |
| ReQAT | 2606.15682 [V] | Lỗi FP4 tập trung ở token entropy thấp |
| Which Decisions Low-Bit Quantization Breaks | 2608.06564 [V] | $m'\approx c\,m+b$, $c$ giảm theo bit, biên dự đoán vị trí lệch (AUC 0,92 ở 4 bit, theo snippet) |
| Two Failure Modes | 2604.19884 [V] | Suy giảm tín hiệu và sụp tính toán; gate lật dấu |
| Greedy decoding is not precision-invariant | 2609.26621 [V] | Lệch BF16/FP16 do biên top-2 |
| Accuracy is not all you need; Divergent Token Metrics | 2407.09141, 2311.01544 [V] | Đếm "flip" |
| Coupled token generation | 2502.01754 [V] | So mô hình bằng lấy mẫu ghép |
| Ex Uno Pluria | 2411.14860 [V+] | Ensemble bằng làm tròn ngẫu nhiên (phân loại, MMLU) |
| Mixed-precision voting | 2511.22483 [V+] | Bỏ phiếu giữa các bản 3/4/8 bit |
| WiSE-FT for reasoning; Sampling diversity | 2504.10478, 2502.11027 [V] | Đa dạng và pass@k |
| Not All Bits Are Equal | 2510.10964 [V] | Đánh đổi bộ nhớ giữa bit, KV và độ dài |

### III.2.7 Hậu huấn luyện (RL / SFT delta) và lượng tử

DAQ 2603.22324 [V+] (cơ chế "delta nhỏ nằm gần biên làm tròn"; chỉ FP8, SFT), Surgical FT 2611.32064 [V] (93% cập nhật LoRA biến mất khi phát hành FP8/NVFP4), QuRL 2602.13953, Path Not Taken 2511.08567, RL Finetunes Small Subnetworks 2505.11711, RL's Razor 2509.04259, Unlearning failure via quantization 2410.16454, 2602.13151, CAQ 2511.07842, QuantLRM 2602.02581, QATFactory 2609.39223, BitDelta 2402.10193, Delta-CoMe 2406.08903 (tất cả [V]).

**[LIT] Kết luận.** Cơ chế "lượng tử nuốt delta" **đã có**. Khoảng trống còn lại hẹp:

- đo hệ thống tỉ lệ delta RL sống sót so với SFT trên các cặp công khai, ở INT3/4 và NVFP4;
- thước đo hành vi "hồi quy về base";
- GPTQ có số hạng trung thành với delta ở ≤ 4 bit cho lập luận.

### III.2.8 Phần cứng và định dạng

Microscaling (MX) 2310.10537, Marlin 2408.11743, QServe 2405.04532, Atom 2310.19102, FLUTE (đi kèm HIGGS), INT vs FP 2510.25602 [V], MR-GPTQ cho MXFP4/NVFP4 2509.23202 [V].

Về SM120 (theo agent, phần lớn [S]):

- Có `mma.sync` block-scaled cho NVFP4, MXFP4, MXFP6, MXFP8 (PTX 8.7+).
- CUTLASS 3.9 có ví dụ SM120.
- Machete không chạy trên SM120.
- Không có INT2 MMA.

## III.3 Ma trận novelty cho các hướng ứng viên

| Hướng | Thành phần đã có | Thành phần chưa có (đã kiểm) | Phán quyết | Rủi ro scoop trong 6 tháng |
|---|---|---|---|---|
| KRONOS-Tier (tier + lý thuyết Kronecker/chế độ) | Phân bổ theo hàng/cột/nhóm; waterfilling; FIGFLEX; WaterKron | Tối ưu chứng minh được dưới sổ byte cố định cho K-FAC G-chéo; trục theo module; sink; luật hoà vốn do kẹp; kết quả 70B trực giao | **PARTIAL+**, có thể bảo vệ bằng tổ hợp | Cao (lĩnh vực rất đông) |
| Lý thuyết margin-crossing hợp nhất | Token flip, gate flip, route flip, margin shrinkage | Đếm chung; vách đá ∝ 4^b; lật pattern attention dưới lượng tử trọng số; N*(b) | **PARTIAL** (đông) | Cao |
| Đuôi score K + luật độ dài | √log N không lượng tử; vách đá thực nghiệm; Jensen bias | bit → N*(b); error feedback → đuôi nặng → N^{1/α}; đuôi là thước đo | **PARTIAL**, khoảng trống rõ | Trung bình |
| Trần TTS do bias làm tròn + dither | Ensemble làm tròn ngẫu nhiên (phân loại); bỏ phiếu đa độ chính xác | Trần majority/best-of-N do bias tất định; dither theo mẫu | **Phần lớn NOVEL** | Thấp–trung bình |
| RL-delta survival | Cơ chế (DAQ, 2611.32064) | Đo hệ thống RL vs SFT; hồi quy về base; GPTQ trung thành delta | **PARTIAL, nghiêng về đã bị scoop** | Cao |
| Adam-v cho phân bổ | Dùng cho tỉa | Dùng cho lượng tử | PARTIAL; bị chặn vì hiếm checkpoint có optimizer state | Thấp (nhưng khả thi thấp) |
| FORQ | QWER, 2601.11663, RSQ, GuidedQuant | Trọng số 1−‖p‖² dạng đóng | **Gần như đã bị scoop + null** | — |
| Sigma-delta KV | — | — | NOVEL nhưng **[DIS] trên K** | — |
