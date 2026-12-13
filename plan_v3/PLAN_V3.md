# Kế hoạch V3: dither KV không tốn bộ nhớ trên mô hình lai (hybrid linear-attention LLM)

- Ngày soạn: 2026-12-13.
- Kế thừa: V1 (bị loại vì prior-art) và V2 (hướng A thành protocol; hướng B trượt G-B1, nhưng R1 preregistered PASS).
- Mọi kết quả, kinh nghiệm và lỗi của V1/V2 nằm trong [`KNOWLEDGE_BASE.md`](KNOWLEDGE_BASE.md). Đọc file đó trước khi chạy bất kỳ job nào.
- Mô hình ứng viên (đã xác minh trên HF ngày 2026-12-13, kèm hình học attention): [`candidate_models.json`](candidate_models.json).

## 0. Điểm xuất phát (bằng chứng đã có)

| Mô hình | Loại | ρ_eff V 2-bit (RTN) | Đầu >1.5 | V read-out dither/RTN | Khoảng cách PPL (2-bit V) được dither đóng, wiki / c4 |
|---|---|---|---|---|---|
| Llama-3.2-3B | dense | 1.05 | 2.7% | 0.997 | không (dither hơi tệ hơn) |
| Qwen3-1.7B | dense | 1.05 | 2.7% | 0.962 | không (trong nhiễu seed) |
| Qwen3.5-2B | lai (Gated DeltaNet + full attn 1/4) | 1.74 | 16.7% | 0.735 | 32% / 20% |
| Qwen3.5-4B | lai | 2.01 | 25% | 0.652 | 46% / 43% |
| Qwen3.5-9B | lai | chưa đo (quá lớn cho B0 CPU) | | | 43% / 40% |

- Phương pháp đang dùng:
  - Dither subtractive đều U(−½, ½) theo đơn vị bước lượng tử.
  - Seed suy ra từ (seed, layer, side), nên không cần lưu gì thêm.
  - Áp lên V theo token, nhóm g=128 min-max bất đối xứng, layout KIVI.
- **Giới hạn về tính mới (từ novelty screen V2, C1):** bản thân **phương pháp** "dither subtractive gieo seed, không lưu, sinh lại khi đọc" **đã có prior-art**.
  - WitCert 2607.28699 dùng bộ đếm Philox theo (request, layer, KV head, token, channel), chỉ cho INT8.
  - HyperQuant 2606.23406 thử dither KV ở 2.0 bps trên Llama-3.1-8B.
  - Vì vậy đóng góp của V3 **không** được là "đề xuất dither". Đóng góp phải là:
    - (i) định luật tương quan theo token và chỉ báo ρ_eff;
    - (ii) sự phụ thuộc vào kiến trúc (lai / có cổng / head_dim) cùng cơ chế;
    - (iii) bằng chứng trên cache thật;
    - (iv) quy tắc chọn phép biến đổi KV (dither / xoay / centering) theo từng mô hình.
  - ZenMargin 2611.39144 đã nêu "score errors tương quan mạnh" ở phía **K** và sửa bằng centering + Hadamard + residual limb. Phải trích dẫn khi đề xuất centering/xoay cho V ở H3/H5.
- Hai điểm yếu đã biết:
  1. Lượng tử là **mô phỏng**: mọi token đều bị lượng tử, kể cả token hiện tại, và không có cửa sổ residual FP như KIVI thật.
  2. **Có biến gây nhiễu (confound)**. Cấu hình HF tải ngày 2026-12-13 cho thấy:
     - Mọi Qwen3.5 có `head_dim=256` và `attn_output_gate=True` (gated attention).
     - Hai đối chứng dense có `head_dim=128` và không có cổng.
     - Vì vậy hiệu ứng "mô hình lai" chưa tách được khỏi hai yếu tố khác:
       - (a) nhóm 128 chỉ bằng nửa đầu 256;
       - (b) cổng đầu ra có thể làm mất attention sink, khiến attention trải rộng nên lỗi tương quan được cộng dồn nhiều hơn.
- Prior-art (chỉ đọc abstract): trùng ~15%. Đã đọc thêm **mã và kết quả** của 2611.38968 (`hybridquant`, MIT): không có dither V; phép kiểm "lỗi KV độc lập" của họ chỉ chạy ở ô KV4 + S4 (0.8B), ngữ cảnh 512 token, không có K per-channel và không có cửa sổ residual. Chi tiết ở KNOWLEDGE_BASE §10.1.
  - Gần nhất là 2609.39185: Weyl dither cho trạng thái hồi quy của Mamba, không phải V của attention.
  - 2611.38968 giả định lỗi KV độc lập theo token trên Qwen3.5. Dữ liệu B0 của ta mâu thuẫn trực tiếp với giả định này.

## 1. Câu hỏi nghiên cứu và giả thuyết (preregistered)

**Luận điểm mục tiêu (nếu các gate qua):**
- Trong các LLM có attention bị pha loãng hoặc có cổng (tiêu biểu là mô hình lai), lỗi lượng tử V của RTN tương quan mạnh theo token (ρ_eff ≫ 1).
- Dither subtractive sinh lại từ vị trí trả ρ_eff về 1 với **0 byte thêm**, và đóng được 20–45% khoảng cách PPL ở V 2-bit.
- ρ_eff đo trên một tập hiệu chỉnh ngắn dự báo được độ lợi.

| ID | Giả thuyết | Đo gì | Gate (cố định trước khi có kết quả) | Nếu trượt |
|---|---|---|---|---|
| H1 | Độ lợi còn trong cache thật: KIVI có cửa sổ residual FP R ∈ {32, 128}, decode dạng streaming, dither sinh lại khi đọc bằng hash đếm (counter RNG) | PPL wiki/c4 2K, 3 seed, trên Qwen3.5-4B và 9B | **G1**: với R=128, K16V2, dither < RTN − 2σ trên cả 2 dataset, và giữ ≥ 50% độ lợi tương đối so với bản mô phỏng | Dừng hướng. Viết note ngắn (negative result) + tool A |
| H2 | Tính tổng quát qua kiến trúc lai | ρ_eff + PPL trên ≥ 4 mô hình lai không phải Qwen và ≥ 3 dense | **G3**: ≥ 2/4 mô hình lai không phải Qwen có độ lợi > 2σ trên cả 2 dataset, **và** Spearman(ρ_eff, % khoảng cách đóng) ≥ 0.7 trên ≥ 10 mô hình | Đổi khung bài thành "Qwen3.5-family + cơ chế" (chỉ khi H3 giải thích được), ngược lại dừng |
| H3 | Cơ chế: lỗi min-max theo token tương quan vì vector V của các token giống nhau (thành phần chung theo đầu, hạng hiệu dụng thấp), và attention trải rộng (không có sink) nên lỗi cộng dồn | (i) cos sim trung bình giữa các V-token; (ii) năng lượng thành phần trung bình / tổng; (iii) hạng hiệu dụng; (iv) participation ratio và khối lượng sink của attention; (v) can thiệp **centering** (trừ trung bình V theo đầu, lưu FP16) và **xoay Hadamard seeded theo token** | **G2**: centering hạ ρ_eff xuống < 1.2 **và** thu hồi ≥ 70% độ lợi của dither. Đây là gate chẩn đoán, không phải gate loại bỏ | Ghi lại. Cơ chế vẫn mở |
| H3b | Confound hình học: head_dim 256 / nhóm 128 / cổng đầu ra | Ablation nhóm G ∈ {64, 128, head_dim}; nhóm mô hình lai head_dim 128 (Nemotron-H/Nano-v2, Falcon-H1, Ring-mini-linear); dense head_dim 256 nếu có | Độ lợi của mô hình lai head_dim 128 phải > 2σ. Nếu chỉ head_dim 256 mới có độ lợi, luận điểm "lai" bị thay bằng luận điểm "hình học" | Viết lại luận điểm (vẫn đáng công bố nếu ρ_eff dự báo được) |
| H3c | Độ lợi tập trung ở lớp full-attention **cuối** (B1 phần 2: lớp cuối chiếm ~72% ở 4B, > 100% ở 2B, 2 lớp cuối ~90% ở 9B; KNOWLEDGE_BASE §13) | (i) ρ_eff theo lớp; (ii) dither chỉ ở lớp cuối; (iii) đối chứng cùng byte: lớp cuối V 3-bit, các lớp khác V 2-bit | Dither chỉ ở lớp cuối đạt ≥ 70% độ lợi trên ≥ 2/3 mô hình Qwen3.5 (chẩn đoán, không loại) | Cơ chế phân tán; giữ dither mọi lớp |
| H3d | Mô hình lai bền với K 2-bit (K2V16: +2–3% PPL trên Qwen3.5 so với +30–63% trên dense) | K2V16 / K2V2 trên mọi mô hình của W3 | Mô tả, không phải gate. Đưa vào bài nếu lặp lại trên mô hình lai không phải Qwen | — |
| H4 | ρ_eff là chỉ báo dự đoán rẻ | ρ_eff từ 32 câu hỏi × 4K ngữ cảnh | Gộp vào G3 (Spearman ≥ 0.7). Thêm per-layer Spearman ≥ 0.5 trên mô hình lai (ở B1 dense là 0.08–0.15; Qwen3.5-4B là 0.48) | Chỉ báo là cấp mô hình, không phải cấp lớp |
| H5 | So sánh với các lựa chọn khác **ở cùng số byte** | Ma trận (K luôn RTN; mặc định K4, thêm K2 vì H3d): RTN; **nhiễu Gauss i.i.d. cùng RMS (noise-match, đối chứng kiểu 2611.38968, cho biết riêng phần "khử tương quan")**; dither không subtractive; dither subtractive; xoay Hadamard seeded; centering; per-channel V; G=64 (nhiều scale hơn, so theo byte); dither + xoay; dither + centering | Dither (hoặc tổ hợp có dither) nằm trên mặt Pareto byte–PPL ở 2 bit trên ≥ 2 mô hình lai | Nếu xoay hoặc centering thắng rõ: chuyển đóng góp thành "chỉ báo ρ_eff + chọn phép biến đổi" |
| H6 | Độ dài ngữ cảnh | Độ lợi ở 2K / 8K / 16K / 32K (cache thật, R=128) | **G4**: độ lợi ở 16K ≥ độ lợi ở 2K trên ≥ 2/3 mô hình lai | Ghi giới hạn |
| H7 | Downstream | LongBench (tập test, không dùng tập dev đã dùng ở B0) + NIAH đơn giản ở 16K | Dither ≥ RTN trung bình, không task nào tụt > 2 điểm | Ghi giới hạn |
| H8 | Chi phí hệ thống (**ưu tiên thấp**: WitCert đã có dither Philox sinh lại khi đọc; chỉ cần đo để báo cáo, không phải đóng góp) | Độ trễ decode attention: dequant + hash dither trong Triton so với RTN | Overhead ≤ 10% thời gian decode attention ở batch 1 và 16 | Ghi chi phí, đề xuất LUT/Weyl rẻ hơn |

**Quy tắc thống kê:**
- σ là độ lệch chuẩn giữa 3 seed dither, đánh giá trên cùng các cửa sổ (paired). RTN là tất định.
- Mọi gate cần cả wiki và c4.
- Từ W2 trở đi dùng 256 cửa sổ (V2 chỉ dùng 128).
- Báo thêm CI bootstrap trên cửa sổ cho hiệu RTN − dither.

## 2. Thiết kế kỹ thuật

### 2.1 Cache thật (W2)
- Kế thừa `transformers.Cache` (cache động theo layer). Giữ cửa sổ residual FP gồm R token gần nhất.
  - K: khi đủ 128 token, lượng tử per-channel trên khối 128 token (KIVI-K).
  - V: lượng tử per-token, nhóm g, ngay khi token rời cửa sổ residual.
- Dither: `u = hash(seed, layer, kv_head, pos, channel) → [−½, ½)`.
  - Hash số nguyên kiểu splitmix64/PCG viết bằng phép toán int64 của torch, vector hoá được, sinh lại khi đọc.
  - Không dùng `torch.Generator`, vì Generator phụ thuộc shape/thiết bị nên không sinh lại được từng phần.
- Chỉ lưu mã nguyên + scale/zero FP16 (bản mô phỏng V2 giữ scale FP32: cần đo chênh lệch).
- Có hai đường đánh giá:
  - Prefill có mask nhân quả: token chỉ thấy bản lượng tử của các token ngoài cửa sổ R.
  - Decode streaming theo từng token (teacher-forced), dùng để kiểm tra tương đương.
- **Test tương đương (bắt buộc trước khi dùng GPU thật):**
  - R=0 + hash ⇒ khớp với bản mô phỏng V2 (có thay generator bằng hash) đến 1e-6 trên mô hình nhỏ ngẫu nhiên.
  - Prefill-mask ⇒ khớp decode-streaming đến 1e-4 logit trên Qwen3.5-0.8B (CPU).
- Các lớp linear-attention / Mamba không có KV cache. Chỉ các lớp full-attention bị lượng tử; trạng thái hồi quy để BF16 (ghi rõ trong bài).

### 2.2 Chẩn đoán cơ chế (W1)
- Mở rộng `plan_v2/kernels/b0_rho_eff.py` thành `b0v3`. Thêm theo từng (layer, head):
  - cos sim trung bình giữa các V-token;
  - tỉ lệ năng lượng của vector trung bình;
  - hạng hiệu dụng (entropy của phổ trị riêng);
  - participation ratio của attention 1/Σa²;
  - khối lượng attention vào token 0 (sink);
  - ρ_eff dưới các phép biến đổi: centering, xoay Hadamard seeded, G ∈ {64, 128, head_dim}.
- Đường CPU dùng cho mô hình ≤ 4B; GPU cho 7–9B (≤ 0.3 GPU-h mỗi mô hình).

### 2.3 Lưu ý khi tải mô hình lai trên Kaggle RTX (internet tắt)
- Kiến trúc `nemotron_h`, `falcon_h1`, `granitemoehybrid`, `zamba2`, `jamba`, `lfm2`, `olmo_hybrid`, `qwen3_5`: kiểm ở W0 xem transformers 5.27.x có hỗ trợ sẵn không.
- `hymba`, `bailing_moe_linear` (Ring), `kimi_linear` cần `trust_remote_code` và có thể cần `mamba-ssm`/`causal-conv1d`/`flash-linear-attention`.
  - Image không có internet, nên phải dàn wheel đúng torch 2.11 + cu130 + Python 3.13 từ một kernel CPU có internet. Nếu không có wheel thì dùng đường torch thuần (chậm hơn).
  - Mỗi họ mô hình cần một job smoke CPU trước khi chiếm slot RTX.
- Bài học V2 (bắt buộc): `USE_HUB_KERNELS=0` + `use_kernels=False`; cài wheel offline **trước** khi import transformers; không đưa payload > 100 KB vào env.

## 3. Danh sách mô hình (đã xác minh tồn tại 2026-12-13)

| Nhóm | Mô hình | Lý do |
|---|---|---|
| Lai, head_dim 256, có cổng (Qwen3.5) | Qwen3.5-0.8B, 2B*, 4B*, 9B*, 27B (nếu vừa 96 GB BF16), 35B-A3B; các bản Base | Đường liều; * đã có số V2 |
| Lai, head_dim 128 (bẻ confound) | NVIDIA-Nemotron-Nano-9B-v2 (4/56 lớp attn), NVIDIA-Nemotron-3-Nano-4B (4/42), Nemotron-H-8B-Base-8K (4/52), Falcon-H1-7B-Instruct / 0.5B, Ring-mini-linear-2.0 (partial RoPE 0.5) | Lai nhưng hình học giống dense |
| Lai, khác | granite-4.0-h-micro (4/40 attn), Zamba2-2.7B/7B (attn dùng chung), Hymba-1.5B (attn + SSM song song), Olmo-Hybrid-7B (8/32 attn, MHA 30 đầu), AI21-Jamba-Reasoning-3B (1 KV head), LFM2.5-1.2B (6/16 attn, conv), Kimi-Linear-48B-A3B (head_dim 72; chỉ khi còn ngân sách) | Đa dạng tỉ lệ attn/linear, GQA |
| Dense (đối chứng) | Qwen3-1.7B*, Llama-3.2-3B*, Qwen3-4B, Qwen3-4B-Instruct-2507, Llama-3.1-8B-Instruct (đã dàn từ F2) | Đường nền ρ ≈ 1.05 |
| Dense có cổng / head_dim 256 | Cần tìm ở W0 (ví dụ checkpoint gated-attention công khai, Gemma có head_dim 256) | Bẻ confound (b) |

## 4. Các sóng công việc, ngân sách, gate

| Sóng | Việc | Tài nguyên | GPU-h trần | Gate ra |
|---|---|---|---|---|
| W0 (CPU, 0 GPU) | (1) Đọc toàn văn: 2609.39185, 2611.38968, WitCert 2607.28699, HyperQuant 2606.23406, 2611.11780, 2609.30950, 2610.15709, 2604.12374, KIVI, QuaRot/SpinQuant cho KV, các bài "gated attention / attention sink". (2) Bảng hỗ trợ transformers + giấy phép + wheel cho từng mô hình. (3) Tìm dense head_dim 256 / có cổng. (4) Sửa dequantizer autoround-2b (hướng A, CPU) | v1acc2–4 CPU | 0 | **G0**: trùng prior-art < 50% (không có bài nào đã có dither-V trên mô hình lai kèm so sánh dense) |
| W1 | Chẩn đoán cơ chế b0v3 trên ~12 mô hình (CPU ≤ 4B, GPU 7–9B) + ablation G/centering/xoay ở mức read-out | CPU v1acc2–4; GPU v1acc1 | 3 | Dữ liệu cho H3/H3b/H4 (không loại) |
| W2 | Cache thật (2.1) + test tương đương; PPL Qwen3.5-4B/9B R ∈ {0, 32, 128}; LongBench nhỏ | GPU v1acc5 | 6 | **G1** |
| W3 | Tổng quát: ≥ 6 mô hình lai + ≥ 3 dense, K16V2 / K16V3 / K2V2, 3 seed, 256 cửa sổ; độ dài 2K–32K trên 3 mô hình lai | GPU v1acc5 + v1acc6 | 12 | **G3**, **G4** |
| W4 | Ma trận cùng byte (H5) trên 3 mô hình lai + 1 dense | GPU v1acc1 | 4 | Mặt Pareto (H5) |
| W5 (tuỳ chọn) | Kernel Triton dequant + hash dither, đo độ trễ (H8) | GPU v1acc6 | 2 | H8 |
| Dự phòng | lặp lại job lỗi, hàng đợi | | 3 | |
| **Tổng** | | | **30 GPU-h** | |

- Thứ tự song song: W0 ‖ W1 → W2 → (W3 ‖ W4) → W5.
  - Nếu **G1 trượt**, W3–W5 bị huỷ. Chỉ còn tối đa ~9 GPU-h đã dùng.
- Ước lượng thời gian dựa trên V2:
  - B1 3 mô hình mất 0.6 GPU-h; R1 2 mô hình (2B + 9B) mất 0.5 GPU-h; F2 19 checkpoint 8B mất 5.1 GPU-h.
  - Hàng đợi RTX ~1–1.5 h mỗi lần push (quan sát V1/V2), nên gom nhiều mô hình vào một kernel. Từ 2026-12-13 áp dụng ngưỡng huỷ 30/40 phút ở §5.

## 5. Tài khoản (alias; tên thật chỉ có trong secrets của scratchpad)

| Alias | Vai trò V3 |
|---|---|
| v1acc1 | GPU L4/RTX (v1acc1; HMM liệt kê là có L4 — lần probe ra T4 là do hết chỗ L4 tạm thời): W1 (7–9B), W4 |
| v1acc5 | GPU: W2, W3 phần 1. Probe L4x4 2026-12-13: QUEUED > 20 phút nên đã huỷ theo quy tắc (không lùi về T4, nhưng L4 x4 chưa được xác nhận). Đã có asset Qwen3.5 dàn sẵn (`assets_push.py`) |
| v1acc6 | GPU: W3 phần 2, W5. Probe L4x4 chưa đẩy được (lúc đó đang có 2 phiên GPU của việc khác). Đã có dàn checkpoint F2 (Llama-3.1-8B) |
| v1acc2, v1acc3, v1acc4 | CPU: W0 dàn mô hình/wheel, W1 b0v3 ≤ 4B, sửa autoround-2b |
| v3acc1–v3acc5 | GPU (nhận thêm từ pool của chủ 2026-12-13; đều có L4 x4 theo HMM; probe L4 đã đẩy để xác nhận) |

**Quy tắc GPU của chủ dự án (2026-12-13, D-V3-03, thay mọi quy tắc hàng đợi cũ):**
  1. Tài khoản nào có **L4 x4** thì ưu tiên dùng L4 x4 (4 × 24 GB = 96 GB). Code phải tận dụng cả 4 GPU: mỗi GPU một worker chạy (mô hình, cấu hình) độc lập (`plan_v1/ops/kernels/multi_gpu.py: run_pool`), hoặc chia một mô hình lớn qua 4 GPU (`run_sharded`, `device_map="auto"`). QUEUED **> 30 phút** thì huỷ và đẩy lại (chủ dự án sửa 2026-12-13, trước là 20). **3 lần** như vậy vẫn không chạy, hoặc **3 lần đẩy lỗi**, thì đổi sang tài khoản khác.
  2. Tài khoản không có L4 x4 thì dùng **RTX PRO 6000**, cùng quy tắc nhưng ngưỡng chờ **40 phút**.
  3. Trước khi đẩy phải qua `gpu_policy.preflight()` (compile, metadata đúng một grant, internet tắt, `guard(expect=4, name="L4")` hoặc `guard(expect=1, name="RTX PRO 6000")`, L4x4 bắt buộc dùng `run_pool`/`run_sharded`, không hard-code chỉ số GPU, không chuỗi giống token) và một lần smoke CPU (giả lập 4 GPU bằng stub). Lỗi `config` thì dừng và sửa, không đẩy lại mù.
  - Thực thi: `plan_v1/ops/gpu_policy.py` (`submit`, `tick`), test `plan_v1/ops/test_gpu_policy.py` (12/12 pass). Huỷ qua kagglesdk `cancel_kernel_session` (`kag.cancel`), chỉ huỷ phiên đang thấy QUEUED; không bao giờ huỷ RUNNING/UNKNOWN.
  - Năng lực từng tài khoản (L4x4 hay chỉ RTX) lưu ngoài repo ở `$QV1_WORK/account_rules.json`, xác định bằng kernel probe `kernels/probe_l4x4.py`.
- Luật vận hành khác:
  - **2 phiên GPU mỗi tài khoản** (giới hạn Kaggle; theo quyết định D29 của chủ trong repo HMM). `gpu_policy.GPU_SLOTS = 2`; không đẩy trùng cùng một job.
  - Năng lực L4/RTX từng tài khoản lấy từ HMM-Develop (`hmm-core-localization`): tài khoản không có L4 là 3 tài khoản (theo alias trong account_rules.json; hai chỉ T4). Mỗi kernel chỉ mang đúng grant của tầng (A96).
  - Quota RTX ~30 GPU-h/tuần/tài khoản, làm mới 2026-12-19.
  - Gọi API Kaggle cách nhau ≥ 1.5 s.
  - Không huỷ kernel RUNNING/UNKNOWN.
- Output private chỉ tài khoản tạo ra đọc được. Vì vậy asset phải dàn **trên cùng tài khoản** với job GPU dùng nó.
- **Đủ tài khoản; không cần thêm** (đỉnh song song 3 job GPU; 30 GPU-h < 3 × 30).

## 6. Sản phẩm dự kiến

1. Bài báo (tên tạm): "When do KV quantization errors add up? A token-correlation law for hybrid and gated-attention LLMs". Dither là **công cụ đo và khắc phục đã có prior-art** (WitCert, HyperQuant), không phải phương pháp mới. Nội dung gồm:
   - ρ_eff (định nghĩa + chỉ báo);
   - cơ chế;
   - kết quả cache thật;
   - tổng quát hoá;
   - Pareto cùng byte;
   - chi phí hệ thống.
2. Mã: QuantCache dither (HF Cache) + kernel Triton + script ρ_eff.
3. Phụ lục / workshop: protocol byte-exact của hướng A (F1 + F2), sau khi sửa autoround-2b và thêm EXL2/QTIP.

## 7. Rủi ro và cách giảm

| Rủi ro | Cách giảm |
|---|---|
| Cửa sổ residual FP hấp thụ phần lớn độ lợi. **Rủi ro số 1**: bằng chứng nội bộ `experiments/qlab_docs/KV_SD_MECHANISM.md` (nhánh khác, B=128) cho thấy khoảng cách V 2-bit chỉ ~1.4% PPL trên Qwen3-1.7B-Base, so với ~14% trong bản mô phỏng V2 (KNOWLEDGE_BASE §9.4) | G1 đo trực tiếp và được chạy **đầu tiên**. Báo cả % khoảng cách đóng lẫn ΔPPL tuyệt đối. Nếu giữ được 30–50% thì vẫn báo trung thực, kèm biểu đồ theo R. Có thêm cấu hình KV thấp hơn (V 1.5–2 bit, R = 32) nơi khoảng cách còn lớn |
| Độ lợi là do head_dim 256 / cổng, không phải do "lai" | H3b được thiết kế cho việc này. Đổi luận điểm thay vì giấu |
| Kiến trúc remote-code không chạy offline | Smoke CPU trước. Bỏ mô hình đó và ghi lý do. Cần ≥ 4 mô hình lai không phải Qwen, có 8 ứng viên |
| Prior-art toàn văn trùng cao hơn abstract | Chạy G0 trước khi tốn GPU |
| HyperQuant thấy dither có lợi trên Llama-3.1-8B dense (2.0 bps: 10.089 → 9.622), trái với 2 đối chứng dense của ta | Lượng tử của họ khác (2.0 bps, có xoay/projection dùng chung giữa các token, nên lỗi có thể tương quan). Ở W1, đo ρ_eff của Llama-3.1-8B dưới **cả** RTN per-token g128 **lẫn** một quantizer có xoay dùng chung. Dự đoán của định luật: dither có lợi ⇔ ρ_eff > 1 của quantizer đó, bất kể kiến trúc |
| PPL 128 cửa sổ dao động | 256 cửa sổ + CI bootstrap; các kết luận V2 ở 4B/9B đều > 5σ |
| Mô hình lớn (27B, 35B-A3B, Kimi 48B) vượt thời gian | Chỉ chạy nếu còn ngân sách sau G3 |
